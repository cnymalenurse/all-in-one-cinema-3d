# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""🔎 Finished-file checker - runs by itself after every job, before you sit down to watch.

Checks each finished video (and compares it with the video it was made from):
  • it opens and has a picture stream,
  • length: same as the original (slow motion 2x / 4x is recognised), within 1 s,
  • sound: every original audio track is still there, and each track is as long as the picture
    (a difference means the sound would drift out of sync),
  • no black stretches (3 s+) or frozen stretches (15 s+) that the original does not have.
Result: ✓ OK, or ⚠ with what was found and where (time code), shown in the finish pop-up and the log."""
import json
import re
import subprocess

from . import ffmpeg_io as fio

BLACK_S, FREEZE_S = 3.0, 15.0


def _probe(path):
    r = subprocess.run([fio.ffprobe_bin(), "-v", "error", "-print_format", "json", "-show_format", "-show_streams",
                        path], capture_output=True, text=True, creationflags=fio.CREATE_NO_WINDOW)
    if r.returncode != 0:
        raise RuntimeError(r.stderr.strip()[-200:] or "ffprobe failed")
    return json.loads(r.stdout)


def _dur(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def _streams(p, kind):
    return [s for s in p.get("streams", []) if s.get("codec_type") == kind
            and not (s.get("disposition") or {}).get("attached_pic")]


def _stream_dur(s, fmt_dur):
    d = _dur(s.get("duration"))
    if d is None:          # MKV keeps durations in tags
        tag = (s.get("tags") or {}).get("DURATION") or (s.get("tags") or {}).get("duration")
        if tag:
            m = re.match(r"(\d+):(\d+):([\d.]+)", tag)
            if m:
                d = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3))
    return d if d is not None else fmt_dur


def _bad_stretches(path, start=None, length=None):
    """-> [(kind, start, end)] black / frozen stretches."""
    cmd = [fio.ffmpeg_bin(), "-hide_banner", "-nostats", "-loglevel", "info"]
    if fio.HWDEC:
        cmd += ["-hwaccel", "auto"]
    if start is not None:
        cmd += ["-ss", f"{max(0.0, start):.2f}", "-t", f"{length:.2f}"]
    cmd += ["-i", path, "-map", "0:v:0", "-an", "-sn", "-vf",
            f"scale=128:-2,blackdetect=d={BLACK_S}:pix_th=0.08,freezedetect=n=-50dB:d={FREEZE_S}", "-f", "null", "-"]
    p = subprocess.run(cmd, capture_output=True, text=True, errors="replace", creationflags=fio.CREATE_NO_WINDOW)
    off = start or 0.0
    out, fz = [], None
    for line in p.stderr.splitlines():
        m = re.search(r"black_start:([\d.]+)\s+black_end:([\d.]+)", line)
        if m:
            out.append(("black", off + float(m.group(1)), off + float(m.group(2))))
        m = re.search(r"freeze_start:\s*([\d.]+)", line)
        if m:
            fz = off + float(m.group(1))
        m = re.search(r"freeze_end:\s*([\d.]+)", line)
        if m and fz is not None:
            out.append(("frozen", fz, off + float(m.group(1))))
            fz = None
    if fz is not None:
        out.append(("frozen", fz, None))
    return out


def tc(t):
    t = max(0, int(t or 0))
    return f"{t // 3600}:{t // 60 % 60:02d}:{t % 60:02d}"


def check(output, source=None, test=False, scan_picture=True):
    """-> (ok, [messages])."""
    msgs, ok = [], True
    try:
        po = _probe(output)
    except Exception as e:      # noqa
        return False, [f"⚠ The file cannot be opened ({e})"]
    vo = _streams(po, "video")
    if not vo:
        return False, ["⚠ No picture in the file"]
    d_out = _dur(po.get("format", {}).get("duration")) or 0.0
    ps = None
    if source:
        try:
            ps = _probe(source)
        except Exception:
            ps = None
    # length
    if ps is not None and not test:
        d_in = _dur(ps.get("format", {}).get("duration")) or 0.0
        if d_in > 0:
            ratio = d_out / d_in
            slow = next((f for f in (1, 2, 4) if abs(d_out - d_in * f) <= max(1.0, d_in * f * 0.002)), None)
            if slow is None:
                ok = False
                msgs.append(f"⚠ Length {tc(d_out)} but the original is {tc(d_in)} ({ratio:.3f}x)")
            elif slow > 1:
                msgs.append(f"✓ Length {tc(d_out)} = {slow}x slow motion of {tc(d_in)}")
            else:
                msgs.append(f"✓ Length matches the original ({tc(d_out)})")
    # sound
    ao = _streams(po, "audio")
    if ps is not None:
        ai = _streams(ps, "audio")
        if ai and not ao:
            ok = False
            msgs.append("⚠ The original has sound but the finished file has none")
        elif len(ao) < len(ai):
            msgs.append(f"⚠ {len(ai)} audio tracks in the original, {len(ao)} in the finished file")
    vd = _stream_dur(vo[0], d_out)
    for i, a in enumerate(ao):
        ad = _stream_dur(a, d_out)
        if vd and ad and abs(ad - vd) > 0.5:
            ok = False
            msgs.append(f"⚠ Audio track {i + 1} is {ad - vd:+.1f} s different from the picture - sound may be "
                        "out of sync near the end")
    if ao and ok:
        msgs.append(f"✓ Sound: {len(ao)} track{'s' if len(ao) != 1 else ''}, in sync with the picture")
    # black / frozen stretches that the original does not have
    if scan_picture:
        bad = _bad_stretches(output)
        new = []
        for kind, a, b in bad:
            if source and not test:
                length = (b or (a + 60)) - a + 2
                ref = _bad_stretches(source, a - 1, length)
                if any(k == kind for k, _, _ in ref):
                    continue            # the original is black / still there too (titles, fades, credits)
            new.append((kind, a, b))
        for kind, a, b in new[:8]:
            ok = False
            msgs.append(f"⚠ {kind.capitalize()} picture from {tc(a)} to {tc(b) if b else 'the end'} "
                        "(not in the original)")
        if not new:
            msgs.append("✓ No black or frozen stretches that are not in the original")
    return ok, msgs


def source_for(app, output):
    """Find which video a finished file was made from (rows of all tabs, overnight queue)."""
    rows = list(getattr(app, "rows", []))
    for p in (getattr(app, "pages", {}) or {}).values():
        rows += list(getattr(p, "rows", []))
    for r in rows:
        if getattr(r, "out_path", None) == output:
            return r.path
    q = getattr(app, "_queue_win", None)
    for j in getattr(q, "jobs", []) if q is not None else []:
        if getattr(j, "output", None) == output:
            return j.path
    return None
