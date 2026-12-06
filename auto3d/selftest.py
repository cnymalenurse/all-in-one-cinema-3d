# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""🩺 Self-test: runs every tool and AI model on short generated clips and reports what works.

Each check is marked
    PASS      works with full acceleration
    FALLBACK  works, but a slower / safer path was used (the reason is shown)
    FAIL      does not work (the error is shown)
with speed numbers, so problems can be fixed from facts instead of guesses.
A text report is saved in the logs folder (Logs\\selftest-<date>.txt) to send for support.

GUI: header button "🩺 Self-test".   Command line:  python -m auto3d --selftest"""
import os
import platform
import shutil
import tempfile
import threading
import time
import traceback

from .config import APP_NAME, APP_VERSION, FOLDERS

PASS, FALLBACK, FAIL, SKIP = "PASS", "FALLBACK", "FAIL", "SKIP"
# log phrases that mean "it worked, but not the fast way"
FALLBACK_HINTS = ("could not start", "one frame per call", "not available", "instead", "falling back",
                  "fallback", "using fp32", "on cpu", "much slower", "not supported")
SECONDS = 4


class Result:
    def __init__(self, name, status, detail="", seconds=0.0, fps=None):
        self.name, self.status, self.detail, self.seconds, self.fps = name, status, detail, seconds, fps

    def line(self):
        sp = f"  {self.fps:.1f} fps" if self.fps else ""
        return f"[{self.status:8}] {self.name:<38}{sp}  {self.detail}".rstrip()


# ---------------------------------------------------------------- sample clips
def make_samples(work, log=print):
    """Colour clip with motion + audio, and a black & white version of it."""
    from . import ffmpeg_io as fio
    ff = fio.ffmpeg_bin()
    color = os.path.join(work, "sample_color.mkv")
    gray = os.path.join(work, "sample_bw.mkv")
    src = (f"testsrc2=size=1280x720:rate=24000/1001:duration={SECONDS},"
           "drawbox=x='mod(t*240,1100)':y=300:w=160:h=160:color=yellow@0.9:t=fill")
    r = fio.run([ff, "-v", "error", "-y", "-f", "lavfi", "-i", src, "-f", "lavfi", "-i",
                 f"sine=frequency=440:duration={SECONDS}", "-c:v", "libx264", "-preset", "veryfast",
                 "-crf", "16", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", color])
    if r.returncode != 0:
        raise RuntimeError("could not create the sample clip: " + r.stderr[-300:])
    r = fio.run([ff, "-v", "error", "-y", "-i", color, "-vf", "hue=s=0", "-c:v", "libx264", "-preset",
                 "veryfast", "-crf", "16", "-c:a", "copy", gray])
    if r.returncode != 0:
        raise RuntimeError("could not create the black & white clip: " + r.stderr[-300:])
    return color, gray


# ---------------------------------------------------------------- runner
class SelfTest:
    def __init__(self, log=print, on_result=None, stop=None, full=True):
        self.log = log
        self.on_result = on_result or (lambda r: None)
        self.stop = stop or threading.Event()
        self.full = full
        self.results = []
        self.lines = []

    def _capture(self, msg):
        self.lines.append(str(msg))
        self.log(msg)

    def _check(self, name, fn):
        if self.stop.is_set():
            return
        self.lines = []
        t0 = time.time()
        try:
            detail, fps = fn()
            hint = next((ln for ln in self.lines if any(h in ln.lower() for h in FALLBACK_HINTS)), None)
            res = Result(name, FALLBACK if hint else PASS, (hint.strip() if hint else detail) or "",
                         time.time() - t0, fps)
        except _Skip as e:
            res = Result(name, SKIP, str(e), time.time() - t0)
        except Exception as e:      # noqa
            self.log(traceback.format_exc())
            res = Result(name, FAIL, f"{type(e).__name__}: {e}"[:300], time.time() - t0)
        self.results.append(res)
        self.on_result(res)

    def run(self):
        work = tempfile.mkdtemp(prefix="selftest_", dir=FOLDERS["temp"] if os.path.isdir(FOLDERS["temp"]) else None)
        try:
            self._check("System & graphics card", self.t_system)
            self._check("FFmpeg & video encoders", self.t_encoders)
            self._check("Sample clips", lambda: self._samples(work))
            if not getattr(self, "color", None):
                return self.report()
            self._check("3D - Depth Anything V2 (Full SBS)", lambda: self.t_3d(work, None))
            if self.full:
                from .config import MODEL_VDA
                self._check("3D - Video Depth Anything (temporal)", lambda: self.t_3d(work, MODEL_VDA, "half_ou"))
                self._check("3D - 3-model blend", lambda: self.t_3d(work, "blend"))
            self._check("Colorize (DDColor, batched)", lambda: self.t_color(work))
            self._check("Restore (Real-ESRGAN AI)", lambda: self.t_restore(work))
            self._check("Stabilization", lambda: self.t_stab(work))
            self._check("Upscale 1080p + RIFE 48 fps", lambda: self.t_upscale(work))
            self._check("Audio restore + 5.1 upmix", lambda: self.t_audio(work))
            self._check("CUDA - every AI engine on the graphics card", self.t_cuda)
        finally:
            shutil.rmtree(work, ignore_errors=True)
        return self.report()

    def _samples(self, work):
        self.color, self.gray = make_samples(work, self._capture)
        return "1280x720 23.976 fps, 4 s, with audio", None

    # ------------------------------------------------------------ checks
    def t_system(self):
        from . import hardware
        import torch
        p = hardware.detect("auto")
        self.prof = p
        if p.backend == "cpu":
            self._capture("no GPU acceleration - running on CPU (much slower)")
        return f"{p.describe()} | torch {torch.__version__} | {platform.platform()}", None

    def t_encoders(self):
        from . import ffmpeg_io as fio
        names = ["av1_nvenc", "hevc_nvenc", "h264_nvenc", "av1_amf", "hevc_amf", "h264_amf",
                 "av1_qsv", "hevc_qsv", "libsvtav1", "libx265", "libx264"]
        ok = [e for e in names if fio.encoder_works(e)]
        if not ok:
            raise RuntimeError("no working video encoder")
        if not any(e.endswith(("nvenc", "amf", "qsv")) for e in ok):
            self._capture("no hardware encoder - using CPU encoding (much slower)")
        return "working: " + ", ".join(ok), None

    def _fps(self, path, seconds):
        from . import ffmpeg_io as fio
        info = fio.probe(path)
        return info, info.frames / max(seconds, 1e-3)

    def t_3d(self, work, model, fmt="full_sbs"):
        from .config import CUSTOM_PREFIX, FORMATS, JobSettings, auto_blend, layout_size
        from .pipeline import Converter
        from . import ffmpeg_io as fio
        s = JobSettings(output_format=fmt, container="mkv", target_size_gb=3.0, speed="Balanced",
                        segment_seconds=60)
        if model == "blend":
            s.model = CUSTOM_PREFIX + "Self-test blend"
            s.blend = auto_blend(getattr(getattr(self, "prof", None), "vram_gb", 8))
        elif model:
            s.model = model
        out = os.path.join(work, f"3d_{fmt}_{abs(hash(str(model))) % 999}.mkv")
        t0 = time.time()
        Converter(s, log=self._capture, stop_event=self.stop).convert(self.color, out)
        info, fps = self._fps(out, time.time() - t0)
        src = fio.probe(self.color)
        w, h = layout_size(fmt, src.width, src.height)
        if (info.width, info.height) != (w, h):
            raise RuntimeError(f"wrong output size {info.width}x{info.height}, expected {w}x{h}")
        return f"{FORMATS[fmt][1]} {w}x{h}, {info.frames} frames", fps

    def t_color(self, work):
        import numpy as np
        from .vc_colorizer import ColorSettings, Colorizer
        from . import ffmpeg_io as fio
        out = os.path.join(work, "color.mkv")
        t0 = time.time()
        Colorizer(ColorSettings(), log=self._capture, stop_event=self.stop).convert(self.gray, out)
        info, fps = self._fps(out, time.time() - t0)
        f = fio.read_frame_at(info, SECONDS / 2)
        sat = float((f.max(2).astype(np.float32) - f.min(2)).mean()) if f is not None else 0
        if sat < 4:
            raise RuntimeError("output still looks black & white")
        mode = next((ln for ln in self.lines if "batched mode ON" in ln), "")
        return (mode.split("Colorizer: ")[-1] if mode else "colour added") + f" (saturation {sat:.0f})", fps

    def t_restore(self, work):
        from .restore import Restorer, RestoreSettings
        out = os.path.join(work, "restore.mkv")
        t0 = time.time()
        Restorer(RestoreSettings(auto=True, stabilize=False), log=self._capture,
                 stop_event=self.stop).convert(self.color, out)
        info, fps = self._fps(out, time.time() - t0)
        return f"{info.width}x{info.height}, {info.frames} frames", fps

    def t_stab(self, work):
        """Shake the sample on purpose, stabilise it, and check the shake really went down."""
        from .stabilize import measure_shake, stabilize_file
        from . import ffmpeg_io as fio
        shaky = os.path.join(work, "shaky.mkv")
        r = fio.run([fio.ffmpeg_bin(), "-v", "error", "-y", "-i", self.color, "-vf",
                     "crop=1200:680:'40+22*sin(n*1.7)':'20+14*cos(n*2.3)',scale=1280:720",
                     "-c:v", "libx264", "-preset", "veryfast", "-crf", "16", "-an", shaky])
        if r.returncode != 0:
            raise RuntimeError("could not make the shaky test clip")
        info = fio.probe(shaky)
        before = measure_shake(info, self._capture, clips=3, length=40)
        enc = fio.pick_encoder("auto", 1280, getattr(getattr(self, "prof", None), "encoders", ()))
        t0 = time.time()
        out = stabilize_file(info, os.path.join(work, "stab"), enc, log=self._capture, stop=self.stop,
                             force=True)
        if not out:
            raise RuntimeError("stabiliser did nothing")
        after = measure_shake(fio.probe(out), self._capture, clips=3, length=40)
        if after > before * 0.6:
            raise RuntimeError(f"shake only went from {before:.3f}% to {after:.3f}%")
        _, fps = self._fps(out, time.time() - t0)
        return f"shake {before:.3f}% -> {after:.3f}% of frame width", fps

    def t_upscale(self, work):
        from .restore import Restorer, RestoreSettings
        from . import ffmpeg_io as fio
        out = os.path.join(work, "upscale.mkv")
        src = fio.probe(self.color)
        t0 = time.time()
        Restorer(RestoreSettings(auto=False, deflicker=0, dust=0, scratches=0, ai=True, model="general",
                                 upscale="Full HD 1080p", target_fps="48", fps_method="rife"),
                 log=self._capture, stop_event=self.stop).convert(self.color, out)
        info, fps = self._fps(out, time.time() - t0)
        want = int(round(src.duration * 48))
        if info.height != 1080:
            raise RuntimeError(f"height {info.height}, expected 1080")
        if abs(info.frames - want) > 1:
            raise RuntimeError(f"{info.frames} frames at 48 fps, expected {want} (audio would drift)")
        if not any("RIFE AI" in ln or "RIFE AI interpolation ready" in ln for ln in self.lines):
            self._capture("RIFE not used - FFmpeg interpolation instead")
        return f"{info.width}x{info.height} @ 48 fps, {info.frames} frames (exact)", fps

    def t_audio(self, work):
        import importlib.util
        from .audio import AudioEngine, AudioSettings, audio_channels
        out = os.path.join(work, "audio.mkv")
        method = "ai" if importlib.util.find_spec("demucs") else "classic"
        if method == "classic":
            self._capture("Demucs not installed - classic upmix used instead (run Repair)")
        t0 = time.time()
        AudioEngine(AudioSettings(method=method), log=self._capture, stop_event=self.stop).convert(self.color, out)
        ch = audio_channels(out)
        if ch != 6:
            raise RuntimeError(f"expected 5.1 (6 channels), got {ch}")
        return f"5.1 surround made with {'AI separation' if method == 'ai' else 'classic upmix'} " \
               f"in {time.time() - t0:.0f} s", None

    def t_cuda(self):
        from .hardware import detect
        if detect().vendor != "nvidia":
            raise _Skip("no NVIDIA card - CUDA not used")
        from .cuda_check import colour_models_on_cuda, report
        bad = [f"{n.split(' (')[0]}: {d}" for n, ok, d in report() if not ok]
        bad += [f"{n}: {d}" for n, ok, d in colour_models_on_cuda() if not ok]
        if bad:
            raise RuntimeError("NOT on CUDA - " + " | ".join(bad))
        return "PyTorch, ONNX Runtime (all colour models) and Whisper run on CUDA", None

    # ------------------------------------------------------------ report
    def report(self):
        os.makedirs(FOLDERS["logs"], exist_ok=True)
        path = os.path.join(FOLDERS["logs"], time.strftime("selftest-%Y%m%d-%H%M%S.txt"))
        counts = {k: sum(r.status == k for r in self.results) for k in (PASS, FALLBACK, FAIL, SKIP)}
        head = [f"{APP_NAME} {APP_VERSION} self-test - {time.strftime('%Y-%m-%d %H:%M')}",
                f"Result: {counts[PASS]} pass, {counts[FALLBACK]} fallback, {counts[FAIL]} fail, "
                f"{counts[SKIP]} skipped", ""]
        text = "\n".join(head + [r.line() for r in self.results]) + "\n"
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
        self.report_path, self.report_text = path, text
        return path


class _Skip(Exception):
    pass


def main():
    t = SelfTest(log=lambda m: None, on_result=lambda r: print(r.line(), flush=True))
    p = t.run()
    print("\nReport saved:", p)
    return 0 if not any(r.status == FAIL for r in t.results) else 1
