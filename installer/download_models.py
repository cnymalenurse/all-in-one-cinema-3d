"""Downloads every AI model All In One Cinema 3D Deluxe uses, during installation, so nothing downloads on first use.

  1. Colorize: DDColor-L, DDColor Artistic, DeOldify Stable, plus DDColor Tiny and DeOldify Artistic (only used
     inside 🤖 Claude Colorizer AI and its ⚡ Fast mode)
  2. Restore / Upscale: Real-ESRGAN, face restoration (GFPGAN + YuNet face finder), RIFE frame interpolation
  3. 3D: every free depth model (the recommended one first) + temporal video depth
  4. Audio: Demucs voice separation, Whisper speech recognition for AI subtitles
  5. Example photos for Claude Colorizer AI: 200 people + 200 everyday objects (Openverse + Wikimedia Commons, free licences,
     colour only), sorted into their folders
  6. RealVisXL V5.0 for the 🎨 Make AI photos button (about 7 GB, NVIDIA only)

Each item on its own: one failing never stops the others, and it downloads on first use instead.
Run again any time (download_models.bat): finished files are skipped, broken ones continue.
Usage: python download_models.py [--only "Depth model name"] [--skip-photos] [--skip-depth] [--skip-aiphotos] [--all-whisper]
       [--report results.json]   (offline installer builder: writes which items worked)
       [--colour-only]   only the Colorize tab's models (+ preparing them)   [--prepare-only]   only preparing
       exit code 3 = a colour model is missing"""
import os
import sys
import time

APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, APP)
os.environ.setdefault("HF_HOME", os.path.join(APP, "models"))
try:
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True, errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

RESULTS = []


def say(m=""):
    print(m, flush=True)


def log(m):
    say("    " + str(m).strip())


COLOUR_TAG = "Colorize"          # items whose title starts with this are needed by the Colorize tab


def item(title, fn, tries=1):
    """Run one download; record ok / failed. Colorize items are tried 3 times (they must be installed:
    the program never downloads colour models while colorizing)."""
    if title.startswith(COLOUR_TAG):
        tries = max(tries, 3)
    say(f"\n▶ {title}")
    t0 = time.time()
    err = None
    for attempt in range(tries):
        try:
            fn()
            say(f"  ok  ({time.time() - t0:.0f} s)")
            RESULTS.append((title, True, ""))
            return True
        except Exception as e:      # noqa
            err = e
            say(f"  failed: {type(e).__name__}: {str(e)[:300]}")
            if attempt + 1 < tries:
                say(f"  trying again ({attempt + 2} of {tries})...")
                time.sleep(3)
    if not title.startswith(COLOUR_TAG):
        say("  (it will download automatically when first used)")
    RESULTS.append((title, False, str(err)[:120]))
    return False


# ------------------------------------------------------------------ 1. colorize
def colour_models():
    from auto3d.colorize import COLOR_MODELS, model_path
    for name, info in COLOR_MODELS.items():
        kind = info.get("kind")
        if kind == "claude" or "path" in info:
            continue                     # Claude = the other models; imported own models
        item(f"Colorize model: {name}", lambda n=name: _need(model_path(n, log=log), n))


def _need(path, name):
    if not path or not os.path.exists(path):
        raise RuntimeError(f"{name} was not saved")
    return path


def face_finder():
    """YuNet face finder - Claude Colorizer AI uses it for realistic skin."""
    from auto3d.facerestore import _yunet_path
    _yunet_path(log)


def seg_model():
    """🧩 scene segmentation (UperNet ConvNeXt-small, MIT) - Claude Colorizer AI knows what things are."""
    from auto3d import seg
    seg.download(log=log)


def person_model():
    """👤 face recognition (SFace, Apache 2.0) - Claude Colorizer AI remembers each person's colours."""
    from auto3d import person_memory
    person_memory.download(log=log)


def studio_paint():
    """🖌 LaMa inpainting (Apache-2.0) - paints revealed background beside objects in each eye."""
    from auto3d import ai_paint
    ai_paint.download(log=log)


def studio_matte():
    """🪶 ViTMatte small (Apache-2.0) - soft hair / smoke / glass edges in 3D."""
    from auto3d import matte
    matte.download(log=log)


def _free_gpu(cz):
    """Forget the loaded colour models (their engines stay saved on disk) and give the memory back."""
    import gc
    for mod, names in ((cz, ("_SESSIONS", "_COPIES")),):
        for n in names:
            d = getattr(mod, n, None)
            if isinstance(d, dict):
                d.clear()
    try:
        from auto3d import color_batch
        color_batch._CACHE.clear()
    except Exception:
        pass
    gc.collect()
    try:
        import torch
        torch.cuda.empty_cache()
    except Exception:
        pass


def prepare_colour():
    """Make every colour model ready for THIS graphics card now, so nothing is built while colorizing:
    the batch-capable copies, each checked against the normal result."""
    from auto3d import colorize as cz, trt
    trt.ENABLED = False          # plain CUDA (TensorRT is not used)
    done = 0
    for name, info in cz.COLOR_MODELS.items():
        if info.get("kind") not in ("ddcolor", "deoldify") or not cz.is_downloaded(name):
            continue
        log(f"preparing {name} for this graphics card...")
        try:
            c = cz.Colorizer(cz.ColorSettings(model=name), log=log)
            done += 1
            del c
        except Exception as e:      # noqa
            log(f"  {name}: prepared on first use instead ({type(e).__name__}: {str(e)[:100]})")
        _free_gpu(cz)              # the next model gets the whole graphics card
    log(f"{done} colour model(s) ready for this graphics card")


def video_colorizer_engines():
    """The three DDColor engines and Review & Fix color inpainting model."""
    import subprocess
    folder = os.path.join(APP, "video_colorizer")
    code = subprocess.call([sys.executable, "-u", os.path.join(folder, "install_models.py")], cwd=folder)
    if code != 0:
        raise RuntimeError("one or more video colorizer or color inpainting models failed to download or verify")


def colour_section(args):
    say("\n=== 1/6 Colorize models (the program never downloads them while colorizing) ===")
    item("Colorize: 3 video engines (about 2 GB) and automatic clothing matching (53 MiB)", video_colorizer_engines)

def colour_missing():
    return [t for t, ok, _ in RESULTS if not ok and t.startswith(COLOUR_TAG)]


# ------------------------------------------------------------------ 3. depth
def depth_models(only=None):
    from huggingface_hub import HfApi, snapshot_download
    from auto3d.config import MODEL_BALANCED, MODEL_INFO
    from auto3d.hfget import clear_stale_locks
    clear_stale_locks(os.environ["HF_HOME"])

    def patterns(repo):
        pats = ["*.json", "*.txt", "*.model"]
        try:
            files = HfApi().list_repo_files(repo)
            pats.append("*.safetensors" if any(f.endswith(".safetensors") for f in files) else "*.bin")
        except Exception:
            pats += ["*.safetensors", "*.bin"]
        return pats

    def one(name):
        repo = MODEL_INFO[name]["repo"]
        err = None
        for attempt in range(3):
            try:
                snapshot_download(repo, allow_patterns=MODEL_INFO[name].get("files") or patterns(repo),
                                  etag_timeout=30)
                return
            except Exception as e:      # noqa
                err = e
                log(f"attempt {attempt + 1} failed: {e}")
                time.sleep(5)
        raise err

    if only:
        return item(f"Depth model: {only}", lambda: one(only))
    try:
        from auto3d import hardware
        rec = hardware.detect().model
    except Exception:
        rec = MODEL_BALANCED
    names = [rec] + [n for n in MODEL_INFO if n != rec]
    total = sum(MODEL_INFO[n]["size_gb"] for n in names)
    say(f"\n{len(names)} free depth models, about {total:.0f} GB (recommended for this PC first: {rec})")
    ok = True
    for n in names:
        r = item(f"Depth model: {n} (~{MODEL_INFO[n]['size_gb']} GB)", lambda n=n: one(n))
        ok = ok and (r or n != rec)
    return ok


# ------------------------------------------------------------------ 4. audio
def whisper():
    from auto3d import subtitles_ai as sa
    sa.ensure_packages(log=log)
    try:
        from auto3d import hardware
        hw = hardware.detect()
        vram, cuda = float(hw.vram_gb or 0), hw.backend == "cuda"
    except Exception:
        vram, cuda = 8.0, True
    from faster_whisper.utils import download_model
    if "--all-whisper" in sys.argv:          # offline installer: every size, for any graphics card
        for name in sa.ALL_SIZES:
            log(f"Whisper '{name}'")
            download_model(name, cache_dir=sa.WHISPER_DIR)
        return
    name = sa.pick_model(vram, cuda)[0]
    log(f"Whisper '{name}' (the size the program picks for this graphics card)")
    download_model(name, cache_dir=sa.WHISPER_DIR)
    if name != "small":                      # CPU fallback size too
        download_model("small", cache_dir=sa.WHISPER_DIR)


def demucs():
    import importlib.util
    if importlib.util.find_spec("demucs") is None:
        raise RuntimeError("Demucs is not installed (optional) - skipped")
    from auto3d.demucs_run import MODEL, load_demucs, use_app_hub
    get_model, _, _ = load_demucs()          # works without a usable torchaudio too
    use_app_hub()                            # models/demucs - where the program looks (and offline installs carry it)
    get_model(MODEL)


# ------------------------------------------------------------------ 5. example photos
def example_photos():
    from auto3d.example_download import WANT, download_all
    from auto3d.example_sort import FaceCheck, sort_examples
    from auto3d.claude_color import OBJECTS_DIR, PEOPLE_DIR, IMG_EXT
    count = lambda d: len([f for f in os.listdir(d) if f.lower().endswith(IMG_EXT)]) if os.path.isdir(d) else 0
    if count(PEOPLE_DIR) >= 150 and count(OBJECTS_DIR) >= 150:      # the photos that come with the program
        log(f"{count(PEOPLE_DIR)} people and {count(OBJECTS_DIR)} object photos are included with the program - "
            "nothing to download")
        return
    face = FaceCheck(log)
    count = lambda d: len([f for f in os.listdir(d) if f.lower().endswith(IMG_EXT)]) if os.path.isdir(d) else 0
    last = {}

    def prog(kind, n, total):
        if n - last.get(kind, 0) >= 10 or n == total:
            last[kind] = n
            log(f"{kind}: {n} / {total}")
    for _ in range(3):                      # download, sort, top up what the sorter moved out
        download_all(WANT, log=log, progress=prog, face=face)
        sort_examples(log=log, face=face)
        if count(PEOPLE_DIR) >= 150 and count(OBJECTS_DIR) >= 150:      # the photos that come with the program
            break
    log(f"{count(PEOPLE_DIR)} people and {count(OBJECTS_DIR)} object photos ready")


# ------------------------------------------------------------------ 6. AI photo maker
def ai_photos_model():
    from auto3d import ai_examples as a
    try:
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("needs an NVIDIA graphics card - skipped")
    except ImportError:
        pass
    a.ensure_packages(log=log)
    a.download(log=log)


def main():
    args = sys.argv[1:]
    if "--only" in args:
        sys.exit(0 if depth_models(args[args.index("--only") + 1]) else 1)
    say("Downloading all AI models now, so nothing has to download later. Every file continues where it "
        "stopped if the connection drops; run download_models.bat again at any time to finish.")
    if "--colour-only" in args or "--prepare-only" in args:    # (program / offline installer)
        colour_section(args)
        bad = colour_missing()
        say("\nAll colour models are installed." if not bad else "\nNOT installed: " + "; ".join(bad))
        sys.exit(3 if bad else 0)
    colour_section(args)
    say("\n=== 2/6 Restore / Upscale models ===")
    from auto3d.restore import download_all as esrgan
    from auto3d.facerestore import download_all as faces
    from auto3d.rife import download as rife
    item("Real-ESRGAN restore / upscale models", lambda: esrgan(log=log))
    item("Face restoration (GFPGAN v1.4 + YuNet face finder)", lambda: faces(log=log))
    item("RIFE AI frame interpolation", lambda: rife(log=log))
    say("\n=== 3/6 3D depth models ===")
    ok_depth = True
    if "--skip-depth" not in args:
        ok_depth = depth_models()
        from auto3d.video_depth import download as vd
        item("Temporal video depth", lambda: vd(log=log))
    item("🎬 Studio 3D: scene segmentation (people / sky / ground, about 330 MB)", seg_model)
    item("🎬 Studio 3D: 🖌 AI painting of revealed areas (LaMa, about 200 MB)", studio_paint)
    item("🎬 Studio 3D: 🪶 soft-edge matting for hair / smoke (ViTMatte, about 100 MB)", studio_matte)
    say("\n=== 4/6 Audio models ===")
    item("Demucs voice separation (Audio tab, 5.1 upmix)", demucs)
    item("Whisper speech recognition (AI subtitles)", whisper)
    if "--report" in args:                   # for the offline installer builder
        import json
        with open(args[args.index("--report") + 1], "w", encoding="utf-8") as f:
            json.dump([{"item": t, "ok": ok, "error": e} for t, ok, e in RESULTS], f, ensure_ascii=False, indent=1)
    bad = [t for t, ok, _ in RESULTS if not ok]
    say(f"\nSummary: {len(RESULTS) - len(bad)} of {len(RESULTS)} downloaded.")
    for t in bad:
        say(f"  not downloaded yet: {t}")
    if bad:
        say("Run download_models.bat again later to finish these (or they download on first use).")
    if colour_missing():
        say("\n⚠ COLOUR MODELS MISSING: " + "; ".join(colour_missing()) +
            "\n  Check the internet connection, then run download_models.bat again.")
        sys.exit(3)
    sys.exit(0 if ok_depth else 1)


if __name__ == "__main__":
    main()
