# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""🛠 Repair broken video files (like HitPaw's video repair): rips from damaged discs, interrupted downloads,
files that won't open, stutter, jump or lose sound part-way through.

Two passes, the gentlest first:
  1. Re-wrap (seconds, no quality loss): read past damaged packets, rebuild missing timestamps and write a fresh
     container. Fixes most "won't open / won't seek / wrong length" files.
  2. Rebuild (re-encode): when the picture itself has broken frames, every frame is decoded with error
     concealment (damaged blocks are filled from the frames around them) and encoded again at high quality,
     with the sound re-timed to stay in sync.
The result is checked by decoding it completely; the original file is never changed."""
import os
import re
import subprocess

from . import ffmpeg_io as fio

TAG = " (Repaired)"
READ_PAST = ["-err_detect", "ignore_err", "-fflags", "+genpts+discardcorrupt+igndts"]


def _run(cmd, progress=None, duration=0.0, stop=None):
    p = subprocess.Popen(cmd, stderr=subprocess.PIPE, stdout=subprocess.DEVNULL, text=True, errors="replace",
                         creationflags=getattr(fio, "CREATE_NO_WINDOW", 0))
    err = []
    pat = re.compile(r"time=(\d+):(\d+):(\d+(?:\.\d+)?)")
    for line in p.stderr:
        if stop is not None and stop.is_set():
            p.kill()
            raise RuntimeError("Stopped.")
        m = pat.search(line)
        if m and progress and duration:
            t = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3))
            progress(min(t / duration, 1.0))
        elif line.strip() and "time=" not in line:
            err.append(line.rstrip())
    p.wait()
    return p.returncode, err


def check(path, stop=None):
    """Decode the whole file. -> (number of decoding errors, duration in s or 0 when it can't be read)."""
    try:
        info = fio.probe(path)
        dur = float(info.duration or 0)
    except Exception:
        return 999, 0.0
    rc, err = _run([fio.ffmpeg_bin(), "-hide_banner", "-nostats", "-v", "error", "-i", path, "-map", "0:v:0?",
                    "-map", "0:a?", "-f", "null", "-"], stop=stop)
    return (len(err) + (1 if rc else 0)), dur


def _quality_args(info):
    """High quality, fast: NVIDIA's encoder when there is one, else x264."""
    try:
        from . import hardware
        enc = fio.pick_encoder("auto", info.width, hardware.detect("auto").encoders)
        rate = max(8e6, min(80e6, 0.25 * info.width * info.height * float(info.fps)))
        return list(fio.encoder_args(enc, rate))
    except Exception:
        return ["-c:v", "libx264", "-preset", "medium", "-crf", "16"]


def repair(path, out_dir="", log=print, progress=None, stop=None):
    """-> path of the repaired copy. Raises RuntimeError when nothing could be saved."""
    ff = fio.ffmpeg_bin()
    base = os.path.splitext(os.path.basename(path))[0]
    folder = out_dir or os.path.dirname(os.path.abspath(path))
    os.makedirs(folder, exist_ok=True)
    errs, dur = check(path, stop)
    log(f"🛠 {os.path.basename(path)}: " + ("could not be read normally" if not dur else
                                         f"{errs} decoding problem(s) found" if errs else "no problems found"))
    if dur and not errs:
        log("🛠 The file decodes without errors - a clean re-wrap is made anyway (fixes seeking / length).")
    # pass 1: re-wrap, no quality loss
    out1 = os.path.join(folder, base + TAG + ".mkv")
    log("🛠 Pass 1: re-wrapping into a fresh container (no quality loss)...")
    rc, err = _run([ff, "-hide_banner", "-nostats", "-v", "error", "-y", *READ_PAST, "-i", path,
                    "-map", "0:v?", "-map", "0:a?", "-map", "0:s?", "-c", "copy", "-avoid_negative_ts", "make_zero",
                    "-max_interleave_delta", "0", out1],
                   progress=lambda f: progress and progress(stage="Repair: re-wrapping", fraction=f * 0.3),
                   duration=dur, stop=stop)
    if rc == 0 and os.path.exists(out1):
        e1, d1 = check(out1, stop)
        if d1 and e1 == 0 and (not dur or d1 >= dur * 0.97):
            log(f"✓ Repaired by re-wrapping: {out1}")
            return out1
        log(f"🛠 The re-wrapped copy still has {e1} problem(s) - rebuilding the picture (pass 2)...")
    else:
        log("🛠 Re-wrapping was not possible - rebuilding the picture (pass 2)...")
    try:
        os.remove(out1)
    except OSError:
        pass
    # pass 2: decode with error concealment, encode again, sound re-timed
    try:
        info = fio.probe(path)
        q = _quality_args(info)
    except Exception:
        info, q = None, ["-c:v", "libx264", "-preset", "medium", "-crf", "16"]
    out2 = os.path.join(folder, base + TAG + ".mp4")
    cmd = [ff, "-hide_banner", "-nostats", "-v", "error", "-y", *READ_PAST, "-ec", "deblock+guess_mvs",
           "-i", path, "-map", "0:v:0", "-map", "0:a?", *q, "-pix_fmt", "yuv420p",
           "-c:a", "aac", "-b:a", "320k", "-af", "aresample=async=1000:first_pts=0",
           "-fps_mode", "cfr", "-movflags", "+faststart", out2]
    if info is not None:
        cmd[cmd.index("-fps_mode"):cmd.index("-fps_mode")] = ["-r", info.fps_str]
    rc, err = _run(cmd, progress=lambda f: progress and progress(stage="Repair: rebuilding", fraction=0.3 + f * 0.7),
                   duration=dur, stop=stop)
    if rc != 0 or not os.path.exists(out2) or os.path.getsize(out2) < 1000:
        raise RuntimeError("The file is too damaged to repair: " + ("; ".join(err[-3:]) or "no picture found"))
    e2, d2 = check(out2, stop)
    log(f"✓ Repaired by rebuilding the picture: {out2}" + (f" ({e2} small problem(s) left)" if e2 else ""))
    return out2
