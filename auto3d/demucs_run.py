# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""Demucs voice separation without torchaudio's file reading/writing.

Since torchaudio 2.9, torchaudio.load/save need TorchCodec plus separate FFmpeg DLLs on Windows - that is
what made Demucs fail to install or run. This runner reads and writes the WAV files itself (Python's wave
module + numpy) and only uses Demucs' model code. If torchaudio is missing or broken, a harmless stand-in is
used, because the model code never calls it.

    python -m auto3d.demucs_run mix.wav out_dir [--device cuda|cpu] [--segment 7]
    python -m auto3d.demucs_run --check            (installer: can Demucs be imported?)

Writes out_dir/htdemucs/vocals.wav and out_dir/htdemucs/no_vocals.wav (24-bit). Progress: "NN%" lines."""
import importlib.abc
import importlib.machinery
import os
import sys
import types
import wave

import numpy as np

MODEL = "htdemucs"


def use_app_hub():
    """Demucs weights live in the program's own models folder (models/demucs/checkpoints), so an offline
    installer can carry them. Weights an older version saved in the user's torch cache are copied over once."""
    import glob
    import shutil
    import torch
    try:
        from .config import FOLDERS
        models = FOLDERS["models"]
    except Exception:
        models = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")
    hub = os.path.join(models, "demucs")
    ck = os.path.join(hub, "checkpoints")
    os.makedirs(ck, exist_ok=True)
    old = os.path.join(os.path.expanduser("~"), ".cache", "torch", "hub", "checkpoints")
    for f in glob.glob(os.path.join(old, "*.th")):          # Demucs checkpoints end in .th
        dest = os.path.join(ck, os.path.basename(f))
        if not os.path.exists(dest):
            try:
                shutil.copy2(f, dest)
            except OSError:
                pass
    torch.hub.set_dir(hub)
    return hub


# ------------------------------------------------------------------ torchaudio stand-in
class _Stub(types.ModuleType):
    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)

        def unavailable(*a, **k):
            raise RuntimeError(f"torchaudio.{name} is not available (not needed for voice separation)")
        return unavailable


class _StubFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, fullname, path, target=None):
        if fullname == "torchaudio" or fullname.startswith("torchaudio."):
            return importlib.machinery.ModuleSpec(fullname, self, is_package=True)
        return None

    def create_module(self, spec):
        m = _Stub(spec.name)
        m.__path__ = []
        m.__version__ = "0.0-standin"
        return m

    def exec_module(self, module):
        pass


def _torchaudio_ok():
    try:
        import torchaudio  # noqa: F401
        return True
    except Exception:
        for k in [k for k in sys.modules if k == "torchaudio" or k.startswith("torchaudio.")]:
            del sys.modules[k]
        sys.meta_path.insert(0, _StubFinder())
        return False


def load_demucs():
    real = _torchaudio_ok()
    from demucs.apply import apply_model
    from demucs.pretrained import get_model
    return get_model, apply_model, real


# ------------------------------------------------------------------ WAV in / out (no torchaudio)
def read_wav(path):
    """-> float32 (channels, samples) in -1..1, sample rate."""
    with wave.open(path, "rb") as w:
        ch, sw, sr, n = w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()
        raw = w.readframes(n)
    if sw == 2:
        a = np.frombuffer(raw, "<i2").astype(np.float32) / 32768.0
    elif sw == 3:
        b = np.frombuffer(raw, np.uint8).reshape(-1, 3).astype(np.int32)
        a = ((b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)) << 8 >> 8).astype(np.float32) / 8388608.0
    elif sw == 4:
        a = np.frombuffer(raw, "<i4").astype(np.float32) / 2147483648.0
    elif sw == 1:
        a = (np.frombuffer(raw, np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        raise ValueError(f"unsupported WAV sample width {sw}")
    return a.reshape(-1, ch).T.copy(), sr


def write_wav(path, x, sr):
    """x: float (channels, samples) -> 24-bit PCM WAV."""
    x = np.clip(np.asarray(x, np.float64), -1.0, 1.0 - 1.0 / 8388608.0)
    i = np.round(x.T * 8388608.0).astype(np.int32).reshape(-1)
    b = np.empty((i.size, 3), np.uint8)
    b[:, 0], b[:, 1], b[:, 2] = i & 255, (i >> 8) & 255, (i >> 16) & 255
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with wave.open(path, "wb") as w:
        w.setnchannels(x.shape[0])
        w.setsampwidth(3)
        w.setframerate(sr)
        w.writeframes(b.tobytes())


# ------------------------------------------------------------------ separation
def separate(src, out_dir, device="cuda", segment=7.0, log=print):
    import torch
    get_model, apply_model, _ = load_demucs()
    use_app_hub()
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
    model = get_model(MODEL)
    model.eval()
    mix, sr = read_wav(src)
    if sr != model.samplerate:
        raise RuntimeError(f"the WAV must be {model.samplerate} Hz (it is {sr} Hz)")
    if mix.shape[0] == 1:
        mix = np.repeat(mix, 2, 0)
    mix = mix[:model.audio_channels]
    wav = torch.from_numpy(mix)
    ref = wav.mean(0)
    mean, std = ref.mean(), ref.std() + 1e-8
    wav = (wav - mean) / std
    kw = dict(device=device, shifts=1, split=True, overlap=0.25, progress=True, segment=segment)
    def run(half):
        # fp16 autocast on the GPU roughly doubles the speed; the result is checked and redone in fp32 if bad
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=half):
            try:
                return apply_model(model, wav[None], **kw)[0].float()
            except TypeError:             # very old Demucs: no "segment" argument
                kw.pop("segment", None)
                return apply_model(model, wav[None], **kw)[0].float()

    out = None
    if device == "cuda":
        try:
            out = run(True)
            if not bool(torch.isfinite(out).all()):
                log("fp16 gave an invalid result - running again in full precision")
                out = None
        except Exception as exc:          # noqa
            log(f"fp16 failed ({str(exc)[:80]}) - running again in full precision")
            out = None
        if out is None:
            torch.cuda.empty_cache()
    if out is None:
        out = run(False)
    out = (out * std + mean).cpu().numpy()
    names = list(model.sources)
    v = names.index("vocals")
    rest = sum(out[i] for i in range(len(names)) if i != v)
    d = os.path.join(out_dir, MODEL)
    write_wav(os.path.join(d, "vocals.wav"), out[v], sr)
    write_wav(os.path.join(d, "no_vocals.wav"), rest, sr)
    log("100%")
    return os.path.join(d, "vocals.wav"), os.path.join(d, "no_vocals.wav")


def main(argv):
    if "--check" in argv:
        _, _, real = load_demucs()
        print("Demucs OK" + ("" if real else " (torchaudio stand-in - file I/O is done by this program)"))
        return 0
    if "--download" in argv:
        get_model, _, _ = load_demucs()
        use_app_hub()
        get_model(MODEL)
        print(f"Demucs model {MODEL} ready")
        return 0
    args, opts, i = [], {}, 0
    while i < len(argv):
        if argv[i].startswith("--") and i + 1 < len(argv):
            opts[argv[i]] = argv[i + 1]
            i += 2
        else:
            args.append(argv[i])
            i += 1
    separate(args[0], args[1], device=opts.get("--device", "cuda"), segment=float(opts.get("--segment", 7)))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
