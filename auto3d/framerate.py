# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""Frame-rate conversion (Upscale tab). Every other tool keeps the original frame rate.

The conversion runs as its own FFmpeg pass into a high-quality temporary file before the
upscaling/cleaning, so the rest of the pipeline (segments, resume, audio sync) is unchanged.
The running time is identical, so the original audio stays in sync."""
import os
import time
from fractions import Fraction

from . import ffmpeg_io as fio
from .stabilize import StabilizeCancelled, _run_progress, hq_args

FPS_CHOICES = {
    "Keep original (recommended)": "",
    "23.976 (film, NTSC)": "24000/1001",
    "24 (cinema)": "24",
    "25 (PAL)": "25",
    "29.97 (NTSC video)": "30000/1001",
    "30 (web, phones, games)": "30",
    "48 (HFR cinema)": "48",
    "50 (PAL smooth)": "50",
    "59.94 (NTSC smooth)": "60000/1001",
    "60 (smooth)": "60",
    "120 (very smooth)": "120",
    "Slow motion 2x (RIFE AI)": "slow2",
    "Slow motion 4x (RIFE AI)": "slow4",
}
METHODS = {
    "AI smooth motion (RIFE) - best, GPU": "rife",
    "Smooth motion (interpolate new frames)": "interpolate",
    "Blend neighbouring frames": "blend",
    "Drop / duplicate frames (fastest)": "drop",
}


def parse_fps(text):
    """'59.94', '60000/1001', '25' -> Fraction (None if invalid)."""
    text = (text or "").strip().replace(",", ".")
    if not text:
        return None
    try:
        f = Fraction(text) if "/" in text else Fraction(text).limit_denominator(1001)
    except (ValueError, ZeroDivisionError):
        return None
    # snap common NTSC rates to their exact values
    for exact in (Fraction(24000, 1001), Fraction(30000, 1001), Fraction(60000, 1001), Fraction(120000, 1001)):
        if abs(float(f) - float(exact)) < 0.01:
            return exact
    return f if 1 <= f <= 240 else None


def fps_filter(src_fps, dst_fps, method):
    d = f"{dst_fps.numerator}/{dst_fps.denominator}"
    if method == "rife":
        method = "interpolate"          # FFmpeg fallback / lowering the rate
    if method == "interpolate" and dst_fps > src_fps and fio.has_filter("minterpolate"):
        return f"minterpolate=fps={d}:mi_mode=mci:mc_mode=aobmc:me_mode=bidir:vsbmc=1"
    if method in ("interpolate", "blend") and fio.has_filter("framerate"):
        return f"framerate=fps={d}"
    return f"fps={d}"


def slow_factor(target):
    return int(target[4:]) if isinstance(target, str) and target.startswith("slow") else 0


def convert_fps(info, work_dir, encoder, target, method, log=print, progress=None, stop=None):
    """Returns path of a temp video at the new frame rate (or None if unchanged).
    'slow2' / 'slow4': RIFE makes 2x / 4x as many frames and they are played at the ORIGINAL rate,
    so the video runs 2x / 4x slower (Topaz 'Chronos'-style slow motion)."""
    k = slow_factor(target)
    if k:
        os.makedirs(work_dir, exist_ok=True)
        out = os.path.join(work_dir, f"slowmo_{k}x.mkv")
        if os.path.exists(out + ".done") and os.path.exists(out):
            return out
        from . import rife
        log(f"Slow motion {k}x: RIFE creates {k - 1} new frame(s) between every pair...")
        rife.convert(info, info.fps * k, out, encoder, log=log, progress=progress, stop=stop, play_fps=info.fps)
        open(out + ".done", "w").close()
        return out
    dst = parse_fps(target)
    if dst is None or dst == info.fps:
        return None
    os.makedirs(work_dir, exist_ok=True)
    out = os.path.join(work_dir, f"fps_{dst.numerator}_{dst.denominator}.mkv")
    if os.path.exists(out + ".done") and os.path.exists(out):
        log("Frame-rate conversion already done - reusing it.")
        return out
    if method == "rife" and dst > info.fps:
        try:
            from . import rife
            log(f"Frame rate: {float(info.fps):.3f} → {float(dst):.3f} fps using RIFE AI interpolation")
            rife.convert(info, dst, out, encoder, log=log, progress=progress, stop=stop)
            open(out + ".done", "w").close()
            return out
        except StabilizeCancelled:
            raise
        except Exception as e:
            log(f"RIFE not available ({type(e).__name__}: {e}) - using FFmpeg motion interpolation instead.")
    vf = fps_filter(info.fps, dst, method)
    log(f"Frame rate: {float(info.fps):.3f} → {float(dst):.3f} fps using {vf.split('=')[0]}")
    total = max(1, int(round(info.duration * float(dst))))
    chunks = parallel_chunks(info, vf)
    if chunks > 1:
        log(f"Frame rate: '{vf.split('=')[0]}' uses one CPU core - running {chunks} parts in parallel")
        _parallel_convert(info, dst, vf, encoder, out, work_dir, chunks, total, progress, stop)
    else:
        cmd = [fio.ffmpeg_bin(), "-v", "error", "-y", "-i", info.path, "-map", "0:v:0", "-an", "-sn",
               "-vf", vf + ",tpad=stop_mode=clone:stop_duration=1,setsar=1", "-frames:v", str(total),
               *hq_args(encoder), "-pix_fmt", "yuv420p", out]      # exact frame count -> audio stays in sync
        _run_progress(cmd, total, progress, stop, "Changing frame rate")
    open(out + ".done", "w").close()
    return out


def parallel_chunks(info, vf, min_chunk_s=20.0):
    """FFmpeg's minterpolate has no multi-threading of its own (FFmpeg's thread options don't apply
    to it), so the video is split into parts that run on all CPU cores but one at the same time."""
    if not vf.startswith("minterpolate"):
        return 1
    cores = os.cpu_count() or 2
    return int(max(1, min(max(cores - 1, 1), 12, info.duration // min_chunk_s)))


def _parallel_convert(info, dst, vf, encoder, out, work_dir, n, total, progress, stop):
    """Convert n time-chunks at once. Every chunk gets an EXACT frame count (end padded by cloning
    the last frame if the filter falls short), so the joined video has precisely the right number
    of frames and stays in sync with the audio."""
    import threading
    from concurrent.futures import ThreadPoolExecutor
    fps = float(dst)
    bounds = [info.duration * i / n for i in range(n + 1)]
    starts = [int(round(b * fps)) for b in bounds]          # output frame index where each chunk begins
    parts, done = [], [0] * n
    lock = threading.Lock()
    started = time.monotonic()

    def report(i):
        def cb(**k):
            if "frame" in k and progress:
                with lock:
                    done[i] = k["frame"]
                    f = sum(done)
                    average = f / max(time.monotonic() - started, 1e-3)
                    progress(stage="Changing frame rate", fraction=min(f / max(total, 1), 1.0),
                             fps=average, frame=f, total=total,
                             eta=max(total - f, 0) / max(average, 1e-3))
        return cb

    def one(i):
        frames = starts[i + 1] - starts[i]
        part = os.path.join(work_dir, f"fps_part_{i:02d}.mp4")
        t0, dur = bounds[i], bounds[i + 1] - bounds[i] + 2.0 / float(info.fps)
        cmd = [fio.ffmpeg_bin(), "-v", "error", "-y", "-ss", f"{t0:.6f}", "-i", info.path, "-t", f"{dur:.6f}",
               "-map", "0:v:0", "-an", "-sn", "-vf", vf + ",tpad=stop_mode=clone:stop_duration=1,setsar=1",
               "-frames:v", str(frames), *hq_args(encoder), "-pix_fmt", "yuv420p",
               "-video_track_timescale", str(fio.timescale(f"{dst.numerator}/{dst.denominator}")),
               "-r", f"{dst.numerator}/{dst.denominator}", part]
        _run_progress(cmd, frames, report(i), stop, "Changing frame rate")
        return part

    with ThreadPoolExecutor(max_workers=n) as ex:
        parts = list(ex.map(one, range(n)))
    lst = os.path.join(work_dir, "fps_parts.txt")
    with open(lst, "w", encoding="utf-8") as f:
        for p in parts:
            f.write("file '" + p.replace("\\", "/").replace("'", "'\\''") + "'\n")
    r = fio.run([fio.ffmpeg_bin(), "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", lst,
                 "-c", "copy", out])
    for p in parts:
        try:
            os.remove(p)
        except OSError:
            pass
    if r.returncode != 0:
        raise RuntimeError(f"Joining frame-rate parts failed: {r.stderr.strip()[-400:]}")
