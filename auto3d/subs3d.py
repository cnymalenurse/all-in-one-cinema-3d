# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""3D subtitles: text subtitles placed at the right depth in both eyes.

A normal subtitle track on a side-by-side / over-under file is drawn by the player once, across
the whole double picture, so it is split in half or shows up "inside" objects that pop out.
This module converts every text subtitle track (SRT, ASS/SSA, WebVTT, MP4 text) into a 3D ASS
track: each line is drawn twice - once in each eye's half - with a horizontal offset (parallax)
that puts the text just IN FRONT of the nearest thing in the lower part of the picture during
that line. During conversion the pipeline records how far the bottom of the picture pops out
for every frame; that is what decides each line's depth.

The 3D track becomes the default subtitle track (MKV only - MP4 can't carry styled ASS);
the original tracks are kept as extra choices."""
import json
import os
import re

import numpy as np

from . import ffmpeg_io as fio

TEXT_CODECS = {"subrip", "srt", "ass", "ssa", "webvtt", "mov_text", "text"}
MARGIN = 0.004        # text sits 0.4% of the eye width in front of the nearest object
MIN_POP = 0.002       # never behind the screen plane
MAX_POP = 0.03        # comfort limit for reading


def text_sub_streams(path):
    """[(stream index within subtitles, language, title)] of text subtitle tracks."""
    r = fio.run([fio.ffprobe_bin(), "-v", "error", "-select_streams", "s", "-show_entries",
                 "stream=index,codec_name:stream_tags=language,title", "-of", "json", path])
    try:
        streams = json.loads(r.stdout or "{}").get("streams", [])
    except ValueError:
        return []
    out = []
    for k, st in enumerate(streams):
        if st.get("codec_name") in TEXT_CODECS:
            tags = st.get("tags", {})
            out.append((k, tags.get("language", "und"), tags.get("title", "")))
    return out


def _ts(t):
    h, m, s = t.split(":")
    return int(h) * 3600 + int(m) * 60 + float(s)


def _fmt(t):
    t = max(0.0, t)
    h = int(t // 3600)
    m = int(t % 3600 // 60)
    s = t % 60
    return f"{h}:{m:02d}:{s:05.2f}"


def extract_events(path, sub_k, work):
    """Extract subtitle track -> list of (start_s, end_s, text_in_ASS_markup)."""
    ass = os.path.join(work, f"orig_{sub_k}.ass")
    r = fio.run([fio.ffmpeg_bin(), "-v", "error", "-y", "-i", path, "-map", f"0:s:{sub_k}", "-c:s", "ass", ass])
    if r.returncode != 0:
        raise RuntimeError("could not read subtitle track: " + r.stderr[-200:])
    events, fmt = [], None
    with open(ass, encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.rstrip("\r\n")
            if line.startswith("Format:") and fmt is None and "Start" in line and "Text" in line:
                fmt = [x.strip() for x in line[7:].split(",")]
            elif line.startswith("Dialogue:") and fmt:
                parts = line[9:].split(",", len(fmt) - 1)
                d = dict(zip(fmt, [p.strip() if i < len(fmt) - 1 else p for i, p in enumerate(parts)]))
                try:
                    events.append((_ts(d["Start"]), _ts(d["End"]), d["Text"]))
                except (KeyError, ValueError):
                    continue
    return events


def _clean(text):
    """Drop positioning tags - we place the text ourselves."""
    return re.sub(r"\\(pos|move|an|a|org|clip|iclip)\([^)]*\)|\\an?\d+", "", text).replace("{}", "")


def line_depth(pop, fps, t0, t1):
    """Pop-out (fraction of eye width) for a line shown from t0 to t1."""
    if pop is None or len(pop) == 0:
        return MIN_POP + MARGIN
    a = int(max(0, np.floor(t0 * fps)))
    b = int(min(len(pop), np.ceil(t1 * fps) + 1))
    seg = pop[a:b] if b > a else pop[min(a, len(pop) - 1):min(a, len(pop) - 1) + 1]
    p = float(np.nanmax(seg)) if len(seg) else 0.0
    return float(np.clip(p + MARGIN, MIN_POP, MAX_POP))


def build_ass(events, pop, fps, out_w, out_h, ou=False, half=False, swap=False):
    """3D ASS text. Left eye: left half (SBS) or top half (OU)."""
    eye_w, eye_h = (out_w, out_h // 2) if ou else (out_w // 2, out_h)
    size = max(18, int(round(eye_h * 0.058)))
    sx, sy = (50, 100) if (half and not ou) else (100, 50) if (half and ou) else (100, 100)
    # half formats squeeze each eye; the player stretches it back, so pre-squeeze the text too
    phys_w = eye_w * (2 if (half and not ou) else 1)       # eye width once stretched back
    margin_v = int(eye_h * 0.06)
    head = [
        "[Script Info]", "ScriptType: v4.00+", f"PlayResX: {out_w}", f"PlayResY: {out_h}",
        "ScaledBorderAndShadow: yes", "WrapStyle: 0", "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, "
        "Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, "
        "MarginL, MarginR, MarginV, Encoding",
        f"Style: 3D,Arial,{size},&H00FFFFFF,&H000000FF,&H00000000,&H64000000,0,0,0,0,{sx},{sy},0,0,1,"
        f"{max(1, size // 18)},{max(1, size // 30)},2,10,10,{margin_v},1", "",
        "[Events]", "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text"]
    lines = []
    for t0, t1, text in events:
        p = line_depth(pop, fps, t0, t1)
        d = p * eye_w                       # total parallax in output pixels of one eye
        if swap:
            d = -d
        txt = _clean(text)
        if ou:
            cx = out_w / 2
            pts = [(cx + d / 2, eye_h - margin_v), (cx - d / 2, out_h - margin_v)]
        else:
            pts = [(eye_w / 2 + d / 2, out_h - margin_v), (eye_w + eye_w / 2 - d / 2, out_h - margin_v)]
        for x, y in pts:
            lines.append(f"Dialogue: 0,{_fmt(t0)},{_fmt(t1)},3D,,0,0,0,,{{\\an2\\pos({x:.1f},{y:.1f})}}{txt}")
    return "\n".join(head + lines) + "\n", phys_w


def add_3d_subs(movie, source_path, pop, fps, out_w, out_h, ou, half, swap, work, log=print):
    """Add depth-placed 3D versions of every text subtitle track to `movie` (MKV) in place."""
    tracks = text_sub_streams(source_path)
    if not tracks:
        return 0
    if not movie.lower().endswith(".mkv"):
        log("3D subtitles need MKV (MP4 can't hold them) - original subtitles kept as they are.")
        return 0
    os.makedirs(work, exist_ok=True)
    files = []
    for k, lang, title in tracks:
        try:
            ev = extract_events(source_path, k, work)
        except Exception as e:      # noqa
            log(f"  subtitle track {k + 1} skipped ({e})")
            continue
        if not ev:
            continue
        text, _ = build_ass(ev, pop, fps, out_w, out_h, ou=ou, half=half, swap=swap)
        p = os.path.join(work, f"sub3d_{k}.ass")
        with open(p, "w", encoding="utf-8") as f:
            f.write(text)
        files.append((p, lang, title))
    if not files:
        return 0
    tmp = os.path.splitext(movie)[0] + ".subs.mkv"
    cmd = [fio.ffmpeg_bin(), "-v", "error", "-y", "-i", movie]
    for p, _, _ in files:
        cmd += ["-i", p]
    cmd += ["-map", "0:v", "-map", "0:a?"]
    for i in range(len(files)):
        cmd += ["-map", f"{i + 1}:0"]
    cmd += ["-map", "0:s?", "-map", "0:t?", "-c", "copy", "-map_metadata", "0", "-map_chapters", "0",
            "-disposition:v:0", "default"]
    for i, (_, lang, title) in enumerate(files):
        cmd += [f"-metadata:s:s:{i}", f"language={lang}",
                f"-metadata:s:s:{i}", "title=" + ((title + " - ") if title else "") + "3D (depth-placed)",
                f"-disposition:s:{i}", "default" if i == 0 else "0"]
    n_orig = len(text_sub_streams(movie))
    for j in range(n_orig):
        cmd += [f"-disposition:s:{len(files) + j}", "0"]
    cmd += [tmp]
    r = fio.run(cmd)
    if r.returncode != 0:
        log("3D subtitles could not be added: " + r.stderr[-300:])
        return 0
    os.replace(tmp, movie)
    log(f"Added {len(files)} 3D subtitle track(s), placed in front of the picture (default track).")
    return len(files)
