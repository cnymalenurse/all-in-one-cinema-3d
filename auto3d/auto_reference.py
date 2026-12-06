# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""Automatic Reference Image profile for every black & white video - free, no login, no API key.

For a black & white video:
  1. pick the clearest frame (sharp, well exposed, not a fade or a dark scene)
  2. colorize ONLY that frame with the chosen engine (reference_engines.py):
     🤖 Claude Colorizer AI (this PC)
  3. save the colorized photo in the profiles folder
  4. learn the colour profile from it: a per-video profile "Reference - <video>" plus colorizer
     option 9 "Reference Image" (always the newest one)
Done once per video; already-made profiles are reused. You can also colorize the frame yourself outside the
program (e.g. ChatGPT in your browser) and import it: 💾 Frame for ChatGPT / 📥 Import on the Colorize tab."""
import json
import os
import tempfile

import numpy as np
from PIL import Image

from . import color_profiles as cp
from . import ffmpeg_io as fio


def profile_name(path):
    stem = os.path.splitext(os.path.basename(path))[0]
    return cp._slug("Reference - " + stem)


def existing(path):
    """Name of this video's reference profile if it was already made (also one made by an earlier version)."""
    stem = os.path.splitext(os.path.basename(path))[0]
    have = cp.list_profiles()
    for n in (profile_name(path), cp._slug("ChatGPT - " + stem)):
        if n in have:
            return n
    return None


def best_frame(path, samples=24):
    """Clearest frame: sharp real edges, low noise, middle brightness, good contrast, no fades."""
    info = fio.probe(path)
    times = [info.duration * (0.1 + 0.8 * i / max(samples - 1, 1)) for i in range(samples)]
    return best_frame_at(path, times, info)[0]


def scene_times(scenes, duration, n=24):
    """Moments to look at: the middle of the longest scenes (not the opening titles / end credits), so the
    chosen frame is a steady, typical shot of the film. Falls back to evenly spread moments."""
    lo, hi = duration * 0.05, duration * 0.95
    long_first = sorted([(b - a, a, b) for a, b in scenes or [] if b - a >= 1.0], reverse=True)
    times = [(a + b) / 2 for _, a, b in long_first if lo <= (a + b) / 2 <= hi][:n]
    if len(times) < n // 2:
        times += [duration * (0.1 + 0.8 * i / max(n - 1, 1)) for i in range(n)][:n - len(times)]
    return sorted(times)


def best_frame_at(path, times, info=None):
    """-> (clearest frame, its time in seconds) among the given moments; (None, None) if none is usable."""
    from .fixall import measures
    info = info or fio.probe(path)
    best, best_s, best_t = None, -1e9, None
    for t, f in zip(times, fio.read_frames_at(info, times, workers=6)):
        if f is None:
            continue
        small = np.asarray(Image.fromarray(f).resize((480, max(2, int(480 * f.shape[0] / f.shape[1])))))
        y = small.mean(2)
        mean, con = float(y.mean()), float(np.percentile(y, 98) - np.percentile(y, 2))
        if mean < 35 or mean > 220 or con < 60:          # dark scene, fade, title card, flash
            continue
        m = measures(small)
        s = m["detail"] - 0.4 * np.log1p(m["noise"]) + con / 255.0 - abs(mean - 120) / 255.0
        if s > best_s:
            best, best_s, best_t = f, s, t
    return best, best_t


def save_profile(path, gray, col, log=print, name_from=None, how=""):
    """Colorized reference frame -> this video's profile + option 9. Returns the profile name."""
    os.makedirs(cp.PROFILE_DIR, exist_ok=True)
    named = name_from or path
    name = profile_name(named)
    png = os.path.join(cp.PROFILE_DIR, name + " - colorized.png")
    Image.fromarray(np.asarray(col, np.uint8)).save(png)                 # the colorized photo itself
    Image.fromarray(np.asarray(gray, np.uint8)).save(os.path.join(cp.PROFILE_DIR, name + " - black and white.png"))
    made = cp.create(name, png, gray)                                     # this video's own profile
    cp.create(cp.REF_PROFILE, png, gray)                                  # option 9 = newest
    for n in (made, cp.REF_PROFILE):
        pj = os.path.join(cp.PROFILE_DIR, n, "profile.json")
        try:
            with open(pj, encoding="utf-8") as f:
                d = json.load(f)
            d["video"], d["engine"] = os.path.abspath(named), how
            with open(pj, "w", encoding="utf-8") as f:
                json.dump(d, f, indent=1)
        except OSError:
            pass
    log(f"✓ Reference profile “{made}” created{(' with ' + how) if how else ''} - colorized photo saved to {png}")
    return made


def auto_profile(path, log=print, force=False, colorize=None, name_from=None, engine=None):
    """Make the reference profile for this video. Returns the profile name (or raises).
    name_from: the original video when `path` is an in-between file (All-in-One), so the profile is shared.
    colorize(gray, log) -> colour frame overrides the engine (tests)."""
    from .reference_engines import colorize_frame, engine_name, short
    named = name_from or path
    if not force and existing(named):
        log(f"Reference profile for {os.path.basename(named)} already exists - reused.")
        return existing(named)
    log("Reference Image: choosing the clearest frame of the video...")
    frame = best_frame(path)
    if frame is None:
        raise RuntimeError("no clear frame found in this video")
    gray = frame.mean(axis=2, keepdims=True).repeat(3, axis=2).astype(np.uint8)
    engine = engine_name(engine)
    if colorize is not None:
        col, used = colorize(gray, log=log), engine
    else:
        log(f"Reference Image: colorizing that one frame with {short(engine)}...")
        col, used = colorize_frame(engine, gray, log=log)
    return save_profile(path, gray, col, log, name_from=named, how=short(used))


def ensure_for_job(settings, input_path, log=print):
    """Called by the colorizer before each video: with ⚡ automatic Reference Image on, a black & white video
    without a profile gets one now (once per video) and uses it. Never stops the job."""
    from .color_profiles import REF_PROFILE
    from .colorspace import DEFAULT_STYLE
    if not getattr(settings, "ref_auto", False) or settings.profile:
        return
    if settings.style not in (REF_PROFILE, DEFAULT_STYLE):
        return                          # you picked another look on purpose
    try:
        named = getattr(settings, "ref_video", "") or input_path
        name = existing(named)
        if not name:
            from .colorize import is_black_and_white
            if not is_black_and_white(input_path):
                return
            log("⚡ Reference Image: making the colour profile for this video first (one frame)...")
            name = auto_profile(input_path, log=log, name_from=named, engine=getattr(settings, "ref_engine", ""))
        settings.profile, settings.style = name, DEFAULT_STYLE
        settings.profile_strength = settings.profile_strength or 0.8
        log(f"⚡ Using reference profile “{name}”.")
    except Exception as e:      # noqa
        log(f"⚡ Reference profile could not be made ({e}) - colorizing without it.")


def export_frame(path, folder, log=print):
    """💾 The clearest frame as a black & white PNG, for colorizing it yourself (e.g. in ChatGPT). -> file"""
    frame = best_frame(path)
    if frame is None:
        raise RuntimeError("no clear frame found in this video")
    gray = frame.mean(axis=2, keepdims=True).repeat(3, axis=2).astype(np.uint8)
    os.makedirs(folder, exist_ok=True)
    stem = os.path.splitext(os.path.basename(path))[0]
    out = os.path.join(folder, cp._slug(stem) + " - frame for colorizing.png")
    Image.fromarray(gray).save(out)
    log(f"💾 Frame saved: {out}")
    return out


def import_colorized(path, colour_file, frame_file=None, log=print):
    """📥 A picture you colorized yourself -> this video's profile + option 9."""
    col = np.asarray(Image.open(colour_file).convert("RGB"))
    if frame_file and os.path.exists(frame_file):
        gray = np.asarray(Image.open(frame_file).convert("RGB"))
    else:
        gray = col.mean(axis=2, keepdims=True).repeat(3, axis=2).astype(np.uint8)
    if gray.shape != col.shape:
        col = np.asarray(Image.fromarray(col).resize((gray.shape[1], gray.shape[0]), Image.LANCZOS))
    return save_profile(path, gray, col, log, how="your own colorized picture")


def enabled(settings_extra):
    return bool(settings_extra.get("ref_auto", settings_extra.get("chatgpt_auto", True)))
