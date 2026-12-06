# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""Automatic video stabilization (designed for All In One Cinema 3D Deluxe).

Algorithm
  1. Measure  - sample short clips across the film, scale to 256 px grey, and estimate the global
                camera shift between consecutive frames with phase correlation (FFT).
  2. Separate - the camera path is the running sum of those shifts. A moving average of the path
                is the *intended* motion (pans, tilts); what is left over is *shake* (jitter).
  3. Decide   - jitter is measured as % of the frame width. Steady films are left untouched so
                they are not zoomed in for nothing.
  4. Tune     - detection sensitivity and smoothing window (in seconds -> frames, so it adapts to
                the frame rate) grow with the measured jitter.
  5. Apply    - FFmpeg vid.stab two-pass (vidstabdetect + vidstabtransform, optimal static zoom so
                there are no black borders and the aspect ratio is kept, light unsharp to restore
                crispness). If vid.stab is missing, FFmpeg's single-pass 'deshake' is used.
     The stabilised video is written to a high-quality temporary file that the other restoration
     steps then read, so frame-accurate segment resume keeps working.
"""
import os
import re
import subprocess
import time

import numpy as np

from . import ffmpeg_io as fio

ANALYSIS_W = 256


def phase_shift(a, b):
    """Global translation (dx, dy) that moves frame a onto frame b (float32 grey arrays)."""
    win = np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1])).astype(np.float32)
    fa = np.fft.rfft2((a - a.mean()) * win)
    fb = np.fft.rfft2((b - b.mean()) * win)
    r = fb * np.conj(fa)
    r /= np.abs(r) + 1e-6
    c = np.fft.irfft2(r, s=a.shape)
    y, x = np.unravel_index(np.argmax(c), c.shape)
    # sub-pixel refinement (parabola through neighbours)
    def refine(cm, cp, c0):
        d = cm - 2 * c0 + cp
        return 0.0 if abs(d) < 1e-9 else 0.5 * (cm - cp) / d
    h, w = c.shape
    dy = refine(c[(y - 1) % h, x], c[(y + 1) % h, x], c[y, x])
    dx = refine(c[y, (x - 1) % w], c[y, (x + 1) % w], c[y, x])
    y, x = y + dy, x + dx
    if y > h / 2:
        y -= h
    if x > w / 2:
        x -= w
    return float(x), float(y)


def jitter_of_clip(frames):
    """frames: list of grey float32 arrays. Returns (jitter % of width, cut detected)."""
    shifts = []
    for a, b in zip(frames[:-1], frames[1:]):
        if abs(float(a.mean()) - float(b.mean())) > 0.12:   # scene cut / flash -> unreliable
            return None
        shifts.append(phase_shift(a, b))
    if len(shifts) < 8:
        return None
    s = np.array(shifts)
    path = np.cumsum(s, axis=0)
    k = 9
    # odd (point) reflection keeps straight-line motion straight, so smooth pans are not "shake"
    pad = np.pad(path, ((k // 2, k // 2), (0, 0)), mode="reflect", reflect_type="odd")
    smooth = np.stack([np.convolve(pad[:, i], np.ones(k) / k, mode="valid") for i in range(2)], 1)
    jitter = np.sqrt(((path - smooth) ** 2).sum(1).mean())
    return float(jitter / frames[0].shape[1] * 100.0)


def to_small_gray(frame_u8):
    h, w = frame_u8.shape[:2]
    sh = max(16, int(round(h * ANALYSIS_W / w)))
    # area-average downscale with numpy (no extra dependencies)
    ys = (np.arange(sh + 1) * h / sh).astype(int)
    xs = (np.arange(ANALYSIS_W + 1) * w / ANALYSIS_W).astype(int)
    g = frame_u8.astype(np.float32).mean(axis=2) / 255.0
    g = np.add.reduceat(np.add.reduceat(g, ys[:-1], axis=0), xs[:-1], axis=1)
    g /= np.outer(np.diff(ys), np.diff(xs))
    return g.astype(np.float32)


def measure_shake(info, log=print, clips=10, length=40):
    """Median jitter (% of frame width) over sample clips of the film."""
    vals = []
    starts = [max(0, int(info.duration * (0.06 + 0.88 * i / max(clips - 1, 1)) * float(info.fps)))
              for i in range(clips)]
    for fr in fio.read_clips(info, starts, length, workers=4):   # clips are read in parallel
        if fr is None or len(fr) < 10:
            continue
        j = jitter_of_clip([to_small_gray(f) for f in fr])
        if j is not None:
            vals.append(j)
    if not vals:
        return 0.0
    return float(np.median(vals))


def plan(jitter, fps):
    """Turn measured jitter into stabilisation settings (or None when the film is steady)."""
    if jitter < 0.10:
        return None
    level = float(np.clip((jitter - 0.10) / 0.5, 0, 1))      # 0 = slight, 1 = very shaky
    smooth_s = 0.6 + 1.4 * level                              # 0.6 s .. 2.0 s of smoothing
    return dict(
        shakiness=int(round(4 + 6 * level)),                  # vidstabdetect 4..10
        accuracy=15,
        smoothing=max(5, int(round(smooth_s * fps / 2))),     # vid.stab uses +-N frames
        level=level,
    )


def _run_progress(cmd, total, progress, stop, stage):
    """Run FFmpeg, report frame progress, honour stop."""
    p = subprocess.Popen(cmd + ["-progress", "pipe:1", "-nostats"], stdout=subprocess.PIPE,
                         stderr=subprocess.PIPE, text=True, creationflags=fio.CREATE_NO_WINDOW)
    t0 = time.time()
    for line in p.stdout:
        if stop is not None and stop.is_set():
            p.kill()
            p.wait()
            raise StabilizeCancelled()
        m = re.match(r"frame=(\d+)", line.strip())
        if m and progress:
            f = int(m.group(1))
            fps = f / max(time.time() - t0, 1e-3)
            progress(stage=stage, fraction=min(f / max(total, 1), 1.0), fps=fps,
                     eta=(total - f) / max(fps, 1e-3), frame=f, total=total)
    err = p.stderr.read()
    if p.wait() != 0:
        raise RuntimeError(f"FFmpeg stabilisation failed: {err.strip()[-600:]}")


class StabilizeCancelled(Exception):
    pass


def hq_args(encoder):
    """Near-lossless settings for temporary files."""
    if encoder.endswith("_nvenc"):
        return ["-c:v", encoder, "-preset", "p5", "-rc", "vbr", "-cq", "16", "-b:v", "0"]
    if encoder.endswith("_amf"):
        return ["-c:v", encoder, "-quality", "quality", "-rc", "cqp", "-qp_i", "16", "-qp_p", "18"]
    if encoder.endswith("_qsv"):
        return ["-c:v", encoder, "-global_quality", "16"]
    return ["-c:v", "libx264", "-preset", "fast", "-crf", "14"]


def stabilize_file(info, work_dir, encoder, log=print, progress=None, stop=None, force=False):
    """Analyse and (if needed) stabilise. Returns path of the stabilised video or None if steady."""
    os.makedirs(work_dir, exist_ok=True)
    out = os.path.join(work_dir, "stabilized.mkv")
    if os.path.exists(out + ".done") and os.path.exists(out):
        log("Stabilisation already done - reusing it.")
        return out
    log("Stabiliser: measuring camera shake...")
    jitter = measure_shake(info, log)
    cfg = plan(jitter, float(info.fps))
    log(f"Stabiliser: shake = {jitter:.3f}% of frame width "
        + ("-> steady, no stabilisation needed." if cfg is None and not force else ""))
    if cfg is None:
        if not force:
            return None
        cfg = plan(0.2, float(info.fps))
    ff = fio.ffmpeg_bin()
    q = hq_args(encoder)
    base = [ff, "-v", "error", "-y", "-i", info.path, "-map", "0:v:0", "-an", "-sn"]
    total = max(info.frames, 1)
    if fio.has_filter("vidstabdetect") and fio.has_filter("vidstabtransform"):
        trf = os.path.join(work_dir, "transforms.trf")
        trf_ff = trf.replace("\\", "/").replace(":", "\\\\:")   # FFmpeg filter-path escaping (Windows)
        log(f"Stabiliser: vid.stab pass 1/2 (shakiness {cfg['shakiness']}, smoothing ±{cfg['smoothing']} frames)")
        _run_progress(base + ["-vf", f"vidstabdetect=shakiness={cfg['shakiness']}:accuracy={cfg['accuracy']}"
                                     f":result='{trf_ff}'", "-f", "null", "-"],
                      total, progress, stop, "Stabilising: analysing motion")
        log("Stabiliser: pass 2/2 - smoothing the camera path")
        vf = (f"vidstabtransform=input='{trf_ff}':smoothing={cfg['smoothing']}:optzoom=1:zoomspeed=0.2"
              f":interpol=bicubic,unsharp=5:5:0.6:3:3:0.3")
    else:
        log("Stabiliser: vid.stab not in this FFmpeg build - using 'deshake'")
        vf = f"deshake=rx={16 + int(48 * cfg['level'])}:ry={16 + int(48 * cfg['level'])}:edge=mirror"
    vf += ",setsar=1"
    _run_progress(base + ["-vf", vf, "-fps_mode", "passthrough", *q, "-pix_fmt", "yuv420p", out],
                  total, progress, stop, "Stabilising: smoothing camera")
    open(out + ".done", "w").close()
    log("Stabiliser: done.")
    return out
