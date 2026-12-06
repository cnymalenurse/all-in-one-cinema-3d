# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""🔊 Audio: restore old soundtracks and upmix to 5.1 / 7.1 surround.

Restore (all free FFmpeg filters, strengths chosen automatically from an analysis of the track):
  * mains hum (50 or 60 Hz and its harmonics) - detected with an FFT, removed with notch filters
  * rumble below 30 Hz, clicks & crackle (adeclick), clipped peaks (adeclip)
  * hiss / tape noise (afftdn, strength from the measured noise floor)
  * dialogue clarity (dialoguenhance) and cinema loudness levelling (EBU R128)
Upmix:
  * Classic: FFmpeg's 'surround' upmixer (stereo) or a centred dialogue + ambience layout (mono)
  * AI: Demucs (free, MIT) separates the voices from music & effects; voices go to the centre
    speaker, music & effects are spread around you, the low end feeds the subwoofer.
The video is copied untouched. The new track becomes the default; the original stays as an
extra track, so nothing is ever lost."""
import os
import subprocess
import sys
import threading
import time
from dataclasses import asdict, dataclass

import numpy as np

from . import ffmpeg_io as fio
from .config import FOLDERS

UPMIX = {"Keep channels": None, "5.1 surround": "5.1", "7.1 surround": "7.1"}
METHODS = {"AI separation (Demucs) - best": "ai", "Classic (FFmpeg surround)": "classic"}
CODECS = {"E-AC3 (Dolby Digital Plus)": "eac3", "AC3 (Dolby Digital)": "ac3", "FLAC (lossless)": "flac",
          "AAC": "aac"}


class Cancelled(Exception):
    pass


@dataclass
class AudioSettings:
    automatic_settings: bool = False
    auto: bool = True
    hum: str = "auto"            # auto | off | 50 | 60
    hiss: float = 0.5            # 0..1
    clicks: float = 0.5          # 0..1 (0 = off)
    declip: bool = True
    dialogue: float = 0.3        # 0..1 dialogue clarity
    loudness: bool = True        # cinema loudness levelling
    upmix: str = "5.1 surround"
    method: str = "ai"
    codec: str = "eac3"
    keep_original: bool = True
    output_format: str = "mp4"
    target_size_gb: float = 0.0  # unused (video is copied)
    then_3d: bool = False
    # 📝 AI subtitles (subtitles_ai.py)
    subs: bool = False
    subs_lang: str = "Auto-detect"
    subs_translate: str = "No translation"

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        return cls(**{k: v for k, v in (d or {}).items() if k in cls.__dataclass_fields__})


# ---------------------------------------------------------------- analysis
def read_pcm(path, start, seconds, rate=16000):
    r = subprocess.run([fio.ffmpeg_bin(), "-v", "error", "-ss", f"{start:.2f}", "-i", path, "-t", f"{seconds:.2f}",
                        "-map", "0:a:0", "-ac", "1", "-ar", str(rate), "-f", "f32le", "-"],
                       capture_output=True, creationflags=fio.CREATE_NO_WINDOW)
    return np.frombuffer(r.stdout, np.float32)


def analyse(path, duration, clips=10, seconds=6.0):
    """Measure hum frequency, noise floor and click density on sample spots of the track."""
    rate = 16000
    hum50 = hum60 = 0.0
    floors, clicks, peaks = [], [], []
    starts = [max(0.0, duration * (0.05 + 0.9 * i / max(clips - 1, 1)) - seconds / 2) for i in range(clips)]
    # ffmpeg seeks are independent processes, so decode the sample spots in parallel
    from concurrent.futures import ThreadPoolExecutor
    unique_starts = list(dict.fromkeys(f"{start:.2f}" for start in starts))
    with ThreadPoolExecutor(max_workers=min(4, max(1, len(unique_starts)))) as ex:
        samples = list(ex.map(lambda st: read_pcm(path, float(st), seconds, rate), unique_starts))
    by_start = dict(zip(unique_starts, samples))
    pcms = [by_start[f"{start:.2f}"] for start in starts]
    for x in pcms:
        if x.size < rate:
            continue
        window = np.hanning(x.size)
        spec = np.abs(np.fft.rfft(x * window))
        f = np.fft.rfftfreq(x.size, 1 / rate)
        min_peak = max(0.001, 0.01 * float(np.sqrt(np.mean(x.astype(np.float64) ** 2))))

        def band(c, w=1.5):
            m = (f > c - w) & (f < c + w)
            ref = (f > c - 12) & (f < c + 12) & ~m
            if not m.any() or not ref.any():
                return 0.0
            peak = float(spec[m].max())
            if 2.0 * peak / window.sum() < min_peak:
                return 0.0
            return float(peak / (np.median(spec[ref]) + 1e-9))
        hum50 = max(hum50, band(50) + band(100))
        hum60 = max(hum60, band(60) + band(120))
        frame = rate // 50                                    # 20 ms frames
        n = x.size // frame
        e = np.sqrt((x[:n * frame].reshape(n, frame) ** 2).mean(1) + 1e-12)
        floors.append(float(np.percentile(e, 10)))           # quietest moments = noise floor
        d = np.abs(np.diff(x))
        thr = 8 * np.median(d) + 1e-6
        clicks.append(float((d > thr).sum()) / (x.size / rate))   # sharp spikes per second
        peaks.append(float(np.mean(np.abs(x) > 0.985)))
    floor_db = 20 * np.log10(np.median(floors) + 1e-9) if floors else -90.0
    hum = None
    if max(hum50, hum60) > 12:                               # a clear spike at the mains frequency
        hum = 50 if hum50 > hum60 else 60
    return dict(hum=hum, floor_db=float(floor_db), clicks=float(np.median(clicks)) if clicks else 0.0,
                clipped=float(np.mean(peaks)) if peaks else 0.0, hum_score=(hum50, hum60))


def auto_settings(s, a):
    """Turn the analysis into filter strengths."""
    s.hum = str(a["hum"]) if a["hum"] else "off"
    # noise floor: -75 dB = clean digital, -45 dB = very hissy tape/optical track
    s.hiss = float(np.clip((a["floor_db"] + 72) / 28, 0, 1))
    s.clicks = float(np.clip(a["clicks"] / 40.0, 0, 1))
    s.declip = a["clipped"] > 0.0005
    return s


# ---------------------------------------------------------------- filter chain
def restore_chain(s):
    parts = ["highpass=f=28:p=2"]                            # rumble
    if s.hum in ("50", "60"):
        f0 = int(s.hum)
        parts += [f"bandreject=f={f0 * k}:width_type=q:w=12" for k in (1, 2, 3, 4)]
    if s.clicks > 0.02:
        parts.append(f"adeclick=t={2 + 6 * (1 - s.clicks):.1f}")
    if s.declip:
        parts.append("adeclip")
    if s.hiss > 0.02:
        parts.append(f"afftdn=nr={6 + 18 * s.hiss:.1f}:nf=-{int(70 - 25 * s.hiss)}:tn=1")
    return parts


def _layout_out(s, ch_in):
    return UPMIX.get(s.upmix, s.upmix) or None


def encode_args(codec, channels):
    if codec == "eac3" and channels <= 6:
        return ["-c:a", "eac3", "-b:a", "768k" if channels >= 6 else "384k"]
    if codec == "ac3" and channels <= 6:
        return ["-c:a", "ac3", "-b:a", "640k"]
    if codec == "aac":
        return ["-c:a", "aac", "-b:a", f"{min(96 * channels, 768)}k"]
    return ["-c:a", "flac", "-compression_level", "5"]


# ---------------------------------------------------------------- engine
class AudioEngine:
    def __init__(self, settings: AudioSettings, log=print, progress=None, stop_event=None):
        self.s = settings
        self.log = log
        self.progress = progress or (lambda **k: None)
        self.stop = stop_event or threading.Event()

    def _run(self, cmd, duration, stage):
        p = subprocess.Popen(cmd + ["-progress", "pipe:1", "-nostats"], stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE, text=True, creationflags=fio.CREATE_NO_WINDOW)
        err = []
        err_thread = threading.Thread(target=lambda: err.extend(p.stderr.readlines()), daemon=True)
        err_thread.start()
        try:
            t0 = time.time()
            for line in p.stdout:
                if self.stop.is_set():
                    raise Cancelled()
                if line.startswith("out_time_us="):
                    try:
                        t = int(line.split("=")[1]) / 1e6
                    except ValueError:
                        continue
                    frac = min(t / max(duration, 1e-3), 1.0)
                    el = time.time() - t0
                    self.progress(stage=stage, fraction=frac, eta=el / max(frac, 1e-3) - el)
            p.wait()
        finally:
            if p.poll() is None:
                p.kill()
            p.wait()
            err_thread.join()
            p.stdout.close()
            p.stderr.close()
        if p.returncode != 0:
            raise RuntimeError(f"{stage} failed: " + "".join(err)[-400:])

    def convert(self, input_path, output_path):
        from .automatic_settings import prepare
        self.s = prepare(self.s, "audio", input_path, self.log, self.progress, self.stop)
        s = self.s
        info = fio.probe(input_path)
        if not info.has_audio:
            raise RuntimeError("This video has no sound track.")
        work = os.path.join(FOLDERS["temp"], "audio_" + "".join(
            c if c.isalnum() else "_" for c in os.path.splitext(os.path.basename(output_path))[0])[:60])
        os.makedirs(work, exist_ok=True)
        ch_in = audio_channels(input_path)
        if s.auto:
            a = analyse(input_path, info.duration)
            auto_settings(s, a)
            self.log(f"Audio analysis: noise floor {a['floor_db']:.0f} dB, "
                     f"hum {str(a['hum']) + ' Hz' if a['hum'] else 'none'}, "
                     f"clicks {a['clicks']:.0f}/s -> hiss {s.hiss:.0%}, clicks {s.clicks:.0%}"
                     + (", de-clip on" if s.declip else ""))
        out_layout = _layout_out(s, ch_in)
        clean = os.path.join(work, "clean.flac")
        self.log("Restoring the sound track...")
        chain = restore_chain(s)
        if s.dialogue > 0.02 and ch_in == 2:
            chain.append(f"dialoguenhance=original={1 - 0.5 * s.dialogue:.2f}:enhance={0.5 + 1.5 * s.dialogue:.2f}")
        self._run([fio.ffmpeg_bin(), "-v", "error", "-y", "-i", input_path, "-map", "0:a:0", "-vn",
                   "-af", ",".join(chain), "-c:a", "flac", clean], info.duration, "Restoring audio")
        final = clean
        if out_layout:
            final = self._upmix(clean, ch_in, out_layout, work, info.duration)
        if s.loudness:
            lev = os.path.join(work, "level.flac")
            self._run([fio.ffmpeg_bin(), "-v", "error", "-y", "-i", final, "-af",
                       "loudnorm=I=-24:LRA=18:TP=-2", "-ar", "48000", "-c:a", "flac", lev],
                      info.duration, "Levelling loudness")
            final = lev
        channels = audio_channels(final)
        srt = None
        if s.subs:                      # 📝 Whisper listens to the restored (clean) sound
            srt = self._subtitles(clean, output_path, info.duration, work)
        self.progress(stage="Finishing", fraction=1.0)
        self._mux(input_path, final, output_path, channels, srt)
        from .diskspace import remove_job_files
        remove_job_files(work, log=self.log)
        self.log(f"Audio done: {channels_name(channels)} {s.codec.upper()} -> {output_path}")
        return output_path

    # ------------------------------------------------------------ upmix
    def _upmix(self, clean, ch_in, layout, work, duration):
        out = os.path.join(work, f"up_{layout}.flac")
        if self.s.method == "ai":
            try:
                return self._upmix_ai(clean, ch_in, layout, work, duration, out)
            except Cancelled:
                raise
            except Exception as e:      # noqa
                self.log(f"AI separation not available ({type(e).__name__}: {str(e)[:120]}) - "
                         "using the classic upmixer instead.")
        self.log(f"Upmixing to {layout} (classic)...")
        self._run([fio.ffmpeg_bin(), "-v", "error", "-y", "-i", clean, "-filter_complex",
                   classic_graph(ch_in, layout), "-map", "[out]", "-c:a", "flac", out], duration, "Upmixing")
        return out

    def _upmix_ai(self, clean, ch_in, layout, work, duration, out):
        import importlib.util
        if importlib.util.find_spec("demucs") is None:
            raise RuntimeError("Demucs is not installed (run Repair)")
        self.log("AI separation (Demucs): splitting voices from music & effects - this takes a while...")
        self.progress(stage="Separating voices (AI)", fraction=0.0)
        wav = os.path.join(work, "mix.wav")
        fio.run([fio.ffmpeg_bin(), "-v", "error", "-y", "-i", clean, "-ac", "2", "-ar", "44100", wav])
        sep = os.path.join(work, "sep")
        py = sys.executable.replace("pythonw.exe", "python.exe")
        # our own runner: Demucs' model, WAV files read/written without torchaudio (torchaudio 2.9+ needs
        # TorchCodec + FFmpeg DLLs for that, which broke Demucs on Windows)
        dev = "cuda" if getattr(getattr(self, "hw", None), "backend", "cuda") == "cuda" else "cpu"
        cmd = [py, "-m", "auto3d.demucs_run", wav, sep, "--device", dev, "--segment", "7"]
        app_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=app_root,
                             creationflags=fio.CREATE_NO_WINDOW)
        tail = []
        for line in p.stdout:
            tail = (tail + [line])[-20:]
            if self.stop.is_set():
                p.kill()
                raise Cancelled()
            if "%" in line:
                try:
                    pct = float(line.split("%")[0].split()[-1].strip("|")) / 100
                    self.progress(stage="Separating voices (AI)", fraction=pct)
                except (ValueError, IndexError):
                    pass
        p.wait()
        voc = os.path.join(sep, "htdemucs", "vocals.wav")
        rest = os.path.join(sep, "htdemucs", "no_vocals.wav")
        if p.returncode != 0 or not (os.path.exists(voc) and os.path.exists(rest)):
            raise RuntimeError("Demucs failed: " + "".join(tail)[-300:])
        self.log(f"Building {layout}: voices -> centre, music & effects -> around you, bass -> subwoofer")
        self._run([fio.ffmpeg_bin(), "-v", "error", "-y", "-i", voc, "-i", rest, "-filter_complex",
                   ai_graph(layout), "-map", "[out]", "-c:a", "flac", out], duration, "Building surround")
        return out

    def _subtitles(self, clean, output_path, duration, work):
        """📝 -> (srt path, language name, iso code) or None if it could not be made."""
        from .subtitles_ai import make_subtitles
        s = self.s
        try:
            import torch
            cuda = torch.cuda.is_available()
            vram = torch.cuda.get_device_properties(0).total_memory / 1024 ** 3 if cuda else 0
        except Exception:
            cuda, vram = False, 0
        wav = os.path.join(work, "speech.wav")
        self._run([fio.ffmpeg_bin(), "-v", "error", "-y", "-i", clean, "-ac", "1", "-ar", "16000", wav],
                  duration, "Preparing speech")
        srt = os.path.splitext(output_path)[0] + ".srt"
        try:
            return make_subtitles(wav, srt, s.subs_lang, s.subs_translate, vram, cuda, duration, log=self.log,
                                  progress=lambda f: self.progress(stage="Making subtitles", fraction=f),
                                  stop=self.stop)
        except Exception as e:      # noqa
            self.log(f"📝 Subtitles could not be made ({type(e).__name__}: {str(e)[:160]}) - the sound is "
                     "still restored.")
            return None

    def _mux(self, video_path, audio_path, out_path, channels, srt=None):
        s = self.s
        tmp = out_path + ".part" + os.path.splitext(out_path)[1]
        cmd = [fio.ffmpeg_bin(), "-v", "error", "-y", "-i", video_path, "-i", audio_path]
        if srt:
            cmd += ["-i", srt[0]]
        cmd += ["-map", "0:v", "-map", "1:a"]
        if s.keep_original:
            cmd += ["-map", "0:a"]
        mkv = out_path.lower().endswith(".mkv")
        if srt:
            cmd += ["-map", "2:s"]                       # 📝 AI subtitles first (default track)
        cmd += ["-map", "0:s?"]
        if mkv:
            cmd += ["-map", "0:t?"]
        codec = s.codec
        if not out_path.lower().endswith(".mkv") and codec == "flac":
            codec = "aac"                    # MP4 can't hold FLAC everywhere
        enc = encode_args(codec, channels)   # ["-c:a", name, extra...]
        extra = [a + ":0" if a.startswith("-b:a") else a for a in enc[2:]]
        cmd += ["-c", "copy", "-c:a:0", enc[1], *extra]
        cmd += ["-map_metadata", "0", "-map_chapters", "0", "-disposition:v:0", "default",
                "-metadata:s:a:0", f"title=Restored {channels_name(channels)}", "-disposition:a:0", "default"]
        if srt:
            cmd += ["-c:s:0", "srt" if mkv else "mov_text", "-metadata:s:s:0", f"language={srt[2]}",
                    "-metadata:s:s:0", f"title=AI subtitles ({srt[1]})"]
        if not mkv:
            cmd += fio.mp4_subtitle_args(video_path, offset=1 if srt else 0)
        if s.keep_original:
            cmd += ["-metadata:s:a:1", "title=Original", "-disposition:a:1", "0"]
            if not out_path.lower().endswith(".mkv") and original_codec(video_path) not in MP4_SAFE:
                cmd += ["-c:a:1", "aac", "-b:a:1", "320k"]      # MP4 can't carry this format as it is
        cmd += [tmp]
        r = fio.run(cmd)
        if r.returncode != 0:
            raise RuntimeError("Could not write the video with the new sound: " + r.stderr[-400:])
        os.replace(tmp, out_path)


def classic_graph(ch_in, layout):
    if ch_in == 1:     # mono: dialogue in the centre, a soft decorrelated ambience around you
        rear = "BL=0.22*c1|BR=0.22*c1" + ("|SL=0.18*c1|SR=0.18*c1" if layout == "7.1" else "")
        return (f"[0:a]aformat=channel_layouts=mono,asplit=2[d][a];"
                f"[a]aecho=0.8:0.6:23|37:0.35|0.3,highpass=f=200[amb];"
                f"[d][amb]amerge=inputs=2,pan={layout}|FC=c0|FL=0.32*c0+0.25*c1|FR=0.32*c0+0.25*c1|"
                f"LFE=0.5*c0|{rear}[out]")
    return (f"[0:a]aformat=channel_layouts=stereo,surround=chl_out={layout}:chl_in=stereo:"
            f"lfe=1:lfe_low=30:lfe_high=120:level_in=1:level_out=1[out]")


def ai_graph(layout):
    """[0] = voices (stereo), [1] = music & effects (stereo)."""
    surround = (f"[1:a]aformat=channel_layouts=stereo,surround=chl_out={layout}:chl_in=stereo:lfe=1:"
                f"lfe_low=30:lfe_high=120:fc_out=0.15[me];")
    voice = "[0:a]pan=mono|c0=0.5*c0+0.5*c1[v];"
    lay = layout
    # mix: voice into FC (+ a little in FL/FR so it isn't pinned to one speaker)
    if lay == "5.1":
        pan = "pan=5.1|FL=c0+0.12*c6|FR=c1+0.12*c6|FC=c2+c6|LFE=c3|BL=c4|BR=c5"
    else:
        pan = "pan=7.1|FL=c0+0.12*c8|FR=c1+0.12*c8|FC=c2+c8|LFE=c3|BL=c4|BR=c5|SL=c6|SR=c7"
    return surround + voice + f"[me][v]amerge=inputs=2,{pan}[out]"


MP4_SAFE = {"aac", "ac3", "eac3", "mp3", "alac", "opus", "flac"}


def original_codec(path):
    r = fio.run([fio.ffprobe_bin(), "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=codec_name",
                 "-of", "csv=p=0", path])
    return (r.stdout or "").strip().split(",")[0]


def audio_channels(path):
    r = fio.run([fio.ffprobe_bin(), "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=channels",
                 "-of", "csv=p=0", path])
    try:
        return int((r.stdout or "2").strip().split(",")[0] or 2)
    except ValueError:
        return 2


def channels_name(n):
    return {1: "mono", 2: "stereo", 6: "5.1", 8: "7.1"}.get(n, f"{n}ch")


# ---------------------------------------------------------------- preview (spectrogram + listen)
PREVIEW_DIR = os.path.join(FOLDERS["temp"], "audio_preview")


def _spectrum(wav):
    from PIL import Image
    png = wav[:-4] + ".png"
    r = fio.run([fio.ffmpeg_bin(), "-v", "error", "-y", "-i", wav, "-lavfi",
                 "showspectrumpic=s=960x360:legend=0:color=intensity:scale=log:fscale=log", png])
    if r.returncode != 0:
        raise RuntimeError("spectrum failed: " + r.stderr[-200:])
    return np.asarray(Image.open(png).convert("RGB"))


def preview(engine, path, seconds, length=12.0):
    """Returns (before, after) spectrogram images and leaves before.wav / after.wav to listen to."""
    s = engine.s
    info = fio.probe(path)
    os.makedirs(PREVIEW_DIR, exist_ok=True)
    start = max(0.0, min(seconds - length / 2, info.duration - length))
    before = os.path.join(PREVIEW_DIR, "before.wav")
    after = os.path.join(PREVIEW_DIR, "after.wav")
    fio.run([fio.ffmpeg_bin(), "-v", "error", "-y", "-ss", f"{start:.2f}", "-i", path, "-t", f"{length:.2f}",
             "-map", "0:a:0", "-ac", "2", "-ar", "48000", before])
    if s.auto:
        auto_settings(s, analyse(path, info.duration, clips=4, seconds=4.0))
    chain = restore_chain(s)
    if s.dialogue > 0.02:
        chain.append(f"dialoguenhance=original={1 - 0.5 * s.dialogue:.2f}:enhance={0.5 + 1.5 * s.dialogue:.2f}")
    if s.loudness:
        chain.append("loudnorm=I=-24:LRA=18:TP=-2")
    r = fio.run([fio.ffmpeg_bin(), "-v", "error", "-y", "-i", before, "-af", ",".join(chain), "-ar", "48000", after])
    if r.returncode != 0:
        raise RuntimeError("audio preview failed: " + r.stderr[-300:])
    engine.preview_wavs = (before, after)
    return _spectrum(before), _spectrum(after)


AudioEngine.preview = lambda self, path, seconds: preview(self, path, seconds)


def play(wav):
    if sys.platform == "win32" and wav and os.path.exists(wav):
        import winsound
        winsound.PlaySound(wav, winsound.SND_FILENAME | winsound.SND_ASYNC)


def stop_playing():
    if sys.platform == "win32":
        import winsound
        winsound.PlaySound(None, 0)
