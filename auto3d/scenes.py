# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""Per-scene depth control: find the scenes of a movie and let the user override the 3D per scene.

scan(path) uses FFmpeg's scene-change detector on a tiny copy of the picture (fast), merges
very short shots, and returns [(start_s, end_s)]. The editor stores overrides as
[[start_s, end_s, factor]] - factor multiplies the automatic depth (0 = flat 2D)."""
import re
import subprocess

from . import ffmpeg_io as fio

LEVELS = {"Flat 2D": 0.0, "Less": 0.6, "Auto": 1.0, "More": 1.4, "Max": 1.8}
MIN_SCENE_S = 2.0


def scan(path, threshold=0.32, progress=None, stop=None):
    info = fio.probe(path)
    cmd = [fio.ffmpeg_bin(), "-hide_banner", "-nostats", "-loglevel", "info"]
    if fio.HWDEC:
        cmd += ["-hwaccel", "auto"]
    cmd += ["-i", path, "-map", "0:v:0", "-an", "-sn",
            "-vf", f"scale=160:-2,select='gt(scene,{threshold})',showinfo", "-f", "null", "-"]
    p = subprocess.Popen(cmd, stderr=subprocess.PIPE, stdout=subprocess.DEVNULL, text=True,
                         errors="replace", creationflags=fio.CREATE_NO_WINDOW)
    cuts = []
    pat = re.compile(r"pts_time:([0-9.]+)")
    try:
        for line in p.stderr:
            if stop is not None and stop.is_set():
                p.kill()
                return None
            if "Parsed_showinfo" in line:
                m = pat.search(line)
                if m:
                    t = float(m.group(1))
                    cuts.append(t)
                    if progress:
                        progress(min(t / max(info.duration, 1e-3), 1.0))
    finally:
        p.wait()
    return merge(cuts, info.duration)


def merge(cuts, duration, min_len=MIN_SCENE_S):
    """Cut times -> [(start, end)] with shots shorter than min_len joined to the previous one."""
    bounds = [0.0]
    for t in sorted(cuts):
        if t - bounds[-1] >= min_len and duration - t >= min_len * 0.5:
            bounds.append(t)
    bounds.append(duration)
    return [(round(a, 3), round(b, 3)) for a, b in zip(bounds[:-1], bounds[1:]) if b > a]


def factor_at(overrides, t):
    """Depth multiplier for time t (seconds) from [[start, end, factor], ...]."""
    for a, b, f in overrides or ():
        if a <= t < b:
            return float(f)
    return 1.0


def fmt_time(t):
    t = int(t)
    return f"{t // 3600}:{t % 3600 // 60:02d}:{t % 60:02d}"
