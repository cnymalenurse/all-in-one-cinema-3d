# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""Quick test mode: process only ~30 seconds from the middle of a movie.

Lets you check the 3D depth, colours, restoration or upscale settings in a minute or two
instead of waiting hours for the whole film. The clip is cut at high quality into the temp
folder, run through the normal engine, and the result is saved with "(TEST)" in its name."""
import os
import subprocess

from .config import FOLDERS

TEST_SECONDS = 30
TAG = " (TEST)"
TRIM_TAG = " (Trimmed)"


def parse_time(text):
    """'1:02:03', '62:03', '95', '1h2m3s' -> seconds (float). '' -> None. Raises ValueError if unreadable."""
    t = str(text or "").strip().lower().replace(",", ".")
    if not t:
        return None
    if any(c in t for c in "hms"):
        import re
        m = re.fullmatch(r"(?:(\d+(?:\.\d+)?)h)?\s*(?:(\d+(?:\.\d+)?)m)?\s*(?:(\d+(?:\.\d+)?)s)?", t.replace(" ", ""))
        if not m or not any(m.groups()):
            raise ValueError(text)
        h, mi, s = (float(x) if x else 0.0 for x in m.groups())
        return h * 3600 + mi * 60 + s
    parts = [float(p) for p in t.split(":")]
    if len(parts) > 3 or any(p < 0 for p in parts):
        raise ValueError(text)
    v = 0.0
    for p in parts:
        v = v * 60 + p
    return v


def fmt(seconds):
    s = int(round(seconds))
    return f"{s // 3600}:{s // 60 % 60:02d}:{s % 60:02d}" if s >= 3600 else f"{s // 60}:{s % 60:02d}"


def make_trim(path, start, end, log=print):
    """✂ Only start..end of the video (near-lossless copy in the temp folder) -> path of the trimmed clip."""
    from . import ffmpeg_io as fio
    info = fio.probe(path)
    a = max(0.0, float(start or 0.0))
    b = min(info.duration, float(end)) if end else info.duration
    if b - a < 0.5:
        raise RuntimeError("The trim is shorter than half a second - check the start and end times.")
    os.makedirs(FOLDERS["temp"], exist_ok=True)
    base = os.path.splitext(os.path.basename(path))[0]
    out = os.path.join(FOLDERS["temp"], f"{base}{TRIM_TAG}.mkv")
    log(f"✂ Trim: only {fmt(a)} - {fmt(b)} of {os.path.basename(path)} is processed...")
    return _cut(path, a, b - a, out, info)


def make_clip(path, seconds=TEST_SECONDS, log=print):
    """Cut `seconds` from the middle of `path` (near-lossless) -> path of the test clip."""
    from . import ffmpeg_io as fio
    info = fio.probe(path)
    seconds = min(seconds, max(1.0, info.duration))
    start = max(0.0, info.duration / 2 - seconds / 2)
    os.makedirs(FOLDERS["temp"], exist_ok=True)
    base = os.path.splitext(os.path.basename(path))[0]
    out = os.path.join(FOLDERS["temp"], f"{base}{TAG}.mkv")
    log(f"🧪 Quick test: cutting {seconds:.0f} s from the middle ({start / 60:.1f} min in)...")
    return _cut(path, start, seconds, out, info)


def _cut(path, start, seconds, out, info):
    from . import ffmpeg_io as fio
    ff = fio.ffmpeg_bin()
    cmd = [ff, "-hide_banner", "-loglevel", "error", "-y", "-ss", f"{start:.3f}", "-i", path,
           "-t", f"{seconds:.3f}", "-map", "0:v:0", "-map", "0:a?", "-map", "0:s?",
           "-c:v", "libx264", "-preset", "veryfast", "-crf", "10", "-pix_fmt", "yuv420p",
           "-r", info.fps_str, "-c:a", "flac", "-c:s", "copy", out]
    r = subprocess.run(cmd, capture_output=True, text=True,
                       creationflags=0x08000000 if os.name == "nt" else 0)
    if r.returncode != 0:          # some subtitle formats can't be copied - retry without them
        cmd = _drop_sub_map([c for c in cmd if c not in ("-c:s", "copy")])
        r = subprocess.run(cmd, capture_output=True, text=True,
                           creationflags=0x08000000 if os.name == "nt" else 0)
        if r.returncode != 0:
            raise RuntimeError("Could not cut the test clip: " + (r.stderr or "")[-400:])
    return out


def _drop_sub_map(cmd):
    out = []
    i = 0
    while i < len(cmd):
        if cmd[i] == "-map" and i + 1 < len(cmd) and cmd[i + 1].startswith("0:s"):
            i += 2
            continue
        out.append(cmd[i])
        i += 1
    return out


def trim_out(out_path):
    """'Movie (3D FSBS).mkv' -> 'Movie (3D FSBS) (Trimmed).mkv' (a VR player tag stays at the very end)."""
    root, ext = os.path.splitext(out_path)
    if TRIM_TAG in root:
        return out_path
    from .config import VR_TAGS
    for vt in VR_TAGS.values():
        if root.endswith(vt):
            return root[:-len(vt)] + TRIM_TAG + vt + ext
    return root + TRIM_TAG + ext


def test_out(out_path):
    """'Movie (3D FSBS).mkv' -> 'Movie (3D FSBS) (TEST).mkv'."""
    root, ext = os.path.splitext(out_path)
    if TAG in root:
        return out_path
    from .config import VR_TAGS
    for vt in VR_TAGS.values():          # keep a VR player tag at the very end of the name
        if root.endswith(vt):
            return root[:-len(vt)] + TAG + vt + ext
    return root + TAG + ext


def cleanup(clip):
    try:
        name = os.path.basename(clip or "")
        if clip and (name.count(TAG) or name.count(TRIM_TAG)) and os.path.exists(clip):
            os.remove(clip)
    except OSError:
        pass


def clear_stale(out_path):
    """Delete leftover resume folders of an earlier test run, so a new test with new settings
    starts fresh instead of re-using old parts."""
    import shutil
    stem = os.path.splitext(os.path.basename(out_path))[0]
    safe = "".join(c if c.isalnum() or c in " ._-()" else "_" for c in stem).strip()
    try:
        for name in os.listdir(FOLDERS["temp"]):
            p = os.path.join(FOLDERS["temp"], name)
            if os.path.isdir(p) and name.endswith(safe) and TAG.strip() in name:
                shutil.rmtree(p, ignore_errors=True)
    except OSError:
        pass
