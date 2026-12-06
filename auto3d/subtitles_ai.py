# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""📝 AI subtitles with Whisper (faster-whisper, MIT) - free, runs on this PC.

1. The (restored) sound track is listened to by Whisper. Model by GPU memory: large-v3 (10 GB+),
   medium (6 GB+), small (smaller GPUs / CPU). Silence and music are skipped (voice detection), which
   also stops Whisper from inventing text in quiet parts.
2. Optional translation: to English directly by Whisper; to other languages via English with the free
   Helsinki-NLP OPUS-MT translation models (Apache-2.0).
3. Saved as an .srt file next to the video AND embedded as a subtitle track (SRT in MKV, mov_text in MP4).
   Converting the video to 3D afterwards turns them into 3D subtitles automatically.
Packages (faster-whisper, sentencepiece) and models are downloaded on first use."""
import importlib.util
import os
import subprocess
import sys

from .config import FOLDERS

LANGS = {"Auto-detect": None, "English": "en", "Spanish": "es", "French": "fr", "German": "de", "Italian": "it",
         "Portuguese": "pt", "Dutch": "nl", "Russian": "ru", "Polish": "pl", "Swedish": "sv", "Japanese": "ja",
         "Chinese": "zh", "Korean": "ko"}
NO_TRANSLATION = "No translation"
# English -> target (Helsinki-NLP OPUS-MT on Hugging Face)
OPUS = {"Spanish": "Helsinki-NLP/opus-mt-en-es", "French": "Helsinki-NLP/opus-mt-en-fr",
        "German": "Helsinki-NLP/opus-mt-en-de", "Italian": "Helsinki-NLP/opus-mt-en-it",
        "Portuguese": "Helsinki-NLP/opus-mt-tc-big-en-pt", "Dutch": "Helsinki-NLP/opus-mt-en-nl",
        "Russian": "Helsinki-NLP/opus-mt-en-ru", "Swedish": "Helsinki-NLP/opus-mt-en-sv",
        "Chinese": "Helsinki-NLP/opus-mt-en-zh"}
TRANSLATE_TO = [NO_TRANSLATION, "English"] + list(OPUS)
ISO3 = {"en": "eng", "es": "spa", "fr": "fre", "de": "ger", "it": "ita", "pt": "por", "nl": "dut", "ru": "rus",
        "pl": "pol", "sv": "swe", "ja": "jpn", "zh": "chi", "ko": "kor"}
WHISPER_DIR = os.path.join(FOLDERS["models"], "whisper")


# faster-whisper's own dependency list contains the CPU 'onnxruntime' package; installing that would
# overwrite onnxruntime-gpu / -directml (used by the colorizer). So it is installed WITHOUT its
# dependencies, and these are installed separately (the installed ONNX Runtime serves its voice detector).
WHISPER_DEPS = ("ctranslate2>=4.0", "av>=11", "tokenizers>=0.13", "tqdm", "huggingface_hub>=0.13")


def _pip(args, log):
    from .pipenv import constraint_args, pip_env
    r = subprocess.run([sys.executable, "-m", "pip", "install", *args, *constraint_args(),
                        "--disable-pip-version-check"], env=pip_env(),
                       capture_output=True, text=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if r.returncode != 0:
        raise RuntimeError("Could not install " + " ".join(args) + ": " + (r.stderr or r.stdout)[-300:])


def ensure_packages(log=print, translate=False):
    if importlib.util.find_spec("faster_whisper") is None:
        log("📝 Installing faster-whisper (first use, one time)…")
        _pip(list(WHISPER_DEPS), log)
        _pip(["faster-whisper", "--no-deps"], log)
        if importlib.util.find_spec("onnxruntime") is None:        # only when no ONNX Runtime at all
            _pip(["onnxruntime"], log)
    if translate and importlib.util.find_spec("sentencepiece") is None:
        log("📝 Installing sentencepiece for translation (first use)…")
        _pip(["sentencepiece"], log)
    importlib.invalidate_caches()


def _cuda_dlls():
    """CTranslate2 (Whisper) needs cuBLAS / cuDNN: on Windows use the copies that come with PyTorch."""
    if os.name != "nt":
        return
    try:
        import torch
        lib = os.path.join(os.path.dirname(torch.__file__), "lib")
        if os.path.isdir(lib):
            os.add_dll_directory(lib)
            os.environ["PATH"] = lib + os.pathsep + os.environ.get("PATH", "")
    except Exception:
        pass


ALL_SIZES = ("large-v3", "medium", "small")


def have_model(name):
    """Is this Whisper size already in models/whisper?"""
    import glob
    return bool(glob.glob(os.path.join(WHISPER_DIR, f"*faster-whisper-{name}*")))


def available(name):
    """The wanted size, or - when it is not on this PC but another one is (e.g. an offline install made on
    a PC with another graphics card) - the biggest one that is here and no bigger than the wanted one."""
    if have_model(name) or name not in ALL_SIZES:
        return name
    order = list(ALL_SIZES)
    for n in order[order.index(name):] + order[:order.index(name)][::-1]:
        if have_model(n):
            return n
    return name


def pick_model(vram_gb, cuda):
    if not cuda:
        return "small", "cpu", "int8"
    if vram_gb >= 10:
        return "large-v3", "cuda", "float16"
    if vram_gb >= 6:
        return "medium", "cuda", "float16"
    return "small", "cuda", "int8_float16"


def srt_time(t):
    ms = int(round(max(0.0, t) * 1000))
    return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"


def wrap(text, width=42):
    """At most two lines of ~42 characters (subtitle standard)."""
    words, lines, cur = text.split(), [], ""
    for w in words:
        if len(cur) + len(w) + 1 > width and cur:
            lines.append(cur)
            cur = w
        else:
            cur = (cur + " " + w).strip()
    lines.append(cur)
    if len(lines) > 2:
        half = len(words) // 2
        lines = [" ".join(words[:half]), " ".join(words[half:])]
    return "\n".join(lines)


def write_srt(segments, path):
    with open(path, "w", encoding="utf-8") as f:
        n = 0
        for a, b, text in segments:
            text = text.strip()
            if not text:
                continue
            n += 1
            f.write(f"{n}\n{srt_time(a)} --> {srt_time(b)}\n{wrap(text)}\n\n")
    return n


def split_long(segments, max_s=6.0):
    """Whisper segments can be long; split them so each subtitle stays readable."""
    out = []
    for a, b, text in segments:
        words = text.split()
        if b - a <= max_s or len(words) < 8:
            out.append((a, b, text))
            continue
        k = int((b - a) // max_s) + 1
        per = -(-len(words) // k)
        for i in range(k):
            w = words[i * per:(i + 1) * per]
            if w:
                out.append((a + (b - a) * i / k, a + (b - a) * (i + 1) / k, " ".join(w)))
    return out


def transcribe(audio_path, language=None, to_english=False, vram_gb=8.0, cuda=True, duration=None,
               log=print, progress=None, stop=None):
    """-> (segments [(start, end, text)], detected language code)."""
    ensure_packages(log)
    _cuda_dlls()
    from faster_whisper import WhisperModel
    name, device, ctype = pick_model(vram_gb, cuda)
    name = available(name)
    log(f"📝 Whisper {name} on {device.upper()} ({'translating to English' if to_english else 'transcribing'})…")
    try:
        model = WhisperModel(name, device=device, compute_type=ctype, download_root=WHISPER_DIR)
    except Exception as e:      # noqa  (e.g. CUDA libraries missing for CTranslate2) -> CPU
        log(f"  Whisper on GPU not possible ({type(e).__name__}) - using the CPU (slower)")
        name, device, ctype = pick_model(0, False)
        name = available(name)
        model = WhisperModel(name, device=device, compute_type=ctype, download_root=WHISPER_DIR)
    segs, info = model.transcribe(audio_path, language=language, task="translate" if to_english else "transcribe",
                                  beam_size=5, vad_filter=True, vad_parameters=dict(min_silence_duration_ms=500),
                                  condition_on_previous_text=False)
    out = []
    total = duration or getattr(info, "duration", None) or 1.0
    for s in segs:
        if stop is not None and stop.is_set():
            raise RuntimeError("stopped")
        out.append((float(s.start), float(s.end), s.text.strip()))
        if progress:
            progress(min(1.0, float(s.end) / total))
    lang = "en" if to_english else getattr(info, "language", language or "en")
    log(f"  {len(out)} lines, language: {lang}")
    return split_long(out), lang


def translate(segments, target, log=print):
    """English segments -> target language with OPUS-MT."""
    ensure_packages(log, translate=True)
    from transformers import MarianMTModel, MarianTokenizer
    repo = OPUS[target]
    log(f"📝 Translating to {target} ({repo.split('/')[-1]})…")
    tok = MarianTokenizer.from_pretrained(repo)
    net = MarianMTModel.from_pretrained(repo)
    try:
        import torch
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        net = net.to(dev).eval()
    except Exception:
        dev = "cpu"
    out, B = [], 16
    for i in range(0, len(segments), B):
        part = segments[i:i + B]
        enc = tok([t for _, _, t in part], return_tensors="pt", padding=True, truncation=True, max_length=256)
        enc = {k: v.to(dev) for k, v in enc.items()}
        gen = net.generate(**enc, max_new_tokens=256, num_beams=4)
        for (a, b, _), t in zip(part, tok.batch_decode(gen, skip_special_tokens=True)):
            out.append((a, b, t))
    return out


def make_subtitles(audio_path, out_srt, language="Auto-detect", translate_to=NO_TRANSLATION, vram_gb=8.0,
                   cuda=True, duration=None, log=print, progress=None, stop=None):
    """Full job -> (srt path, language name, ISO-639-2 code)."""
    lang = LANGS.get(language)
    to_en = translate_to != NO_TRANSLATION and lang != "en"
    segs, code = transcribe(audio_path, lang, to_english=to_en, vram_gb=vram_gb, cuda=cuda, duration=duration,
                            log=log, progress=progress, stop=stop)
    name = next((k for k, v in LANGS.items() if v == code), code)
    if translate_to not in (NO_TRANSLATION, "English"):
        segs = translate(segs, translate_to, log)
        name, code = translate_to, LANGS[translate_to]
    n = write_srt(segs, out_srt)
    log(f"📝 Subtitles: {n} lines ({name}) → {out_srt}")
    return out_srt, name, ISO3.get(code, "und")
