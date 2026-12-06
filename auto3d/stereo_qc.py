# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""🩺 3D quality check of the FINISHED movie - like a studio's stereo QC pass.

Runs by itself after every 3D conversion (and on any 3D file from the 🔎 checker). It looks at SAMPLES moments of
the finished file, splits each frame into the left and right eye and measures, the way stereographers check a
film in Nuke / Resolve:
  • parallax - how far things come OUT of the screen and go INTO it (OpenCV stereo matching between the eyes,
    as % of the picture width); comfortable cinema limits are about 3% out and 3.5% in;
  • window violations - something in front of the screen touching the left / right frame edge (it gets cut by
    the frame and strains the eyes) unless a floating window hides it;
  • vertical misalignment - the two eyes must line up exactly (any vertical shift strains the eyes);
  • eye mismatch - brightness / colour differences between the eyes, and "rivalry": places where one eye shows
    something the other eye's picture does not match (smears, wrong painting);
and gives every moment a comfort score 0-100 plus a summary with plain-English advice.
The report goes to the log and to logs\\<movie> - 3D check.txt; what it finds is also handed to the 📚 learning
memory, so the next movie with this setting starts gentler if this one was too strong."""
import json
import os

import numpy as np

SAMPLES = 40
WORK_W = 640                 # matching width (fast, plenty for parallax)
POP_MAX = 3.0                # % of width: comfortable most-out-of-the-screen
DEEP_MAX = 3.5               # % of width: comfortable most-into-the-screen
EDGE = 0.04                  # frame-edge zone (share of the width) for window violations
EDGE_POP = 0.3               # % of width in front of the screen at the edge that counts as a violation
VERT_MAX = 0.5               # % of height
RIVAL_MAX = 4.0              # % of pixels


def split(frame, ou, full):
    """One SBS / OU frame (H,W,3) uint8 -> (left, right) at the eye's real proportions."""
    import cv2
    h, w = frame.shape[:2]
    if ou:
        L, R = frame[: h // 2], frame[h // 2: 2 * (h // 2)]
        if not full:
            L = cv2.resize(L, (w, h), interpolation=cv2.INTER_LINEAR)
            R = cv2.resize(R, (w, h), interpolation=cv2.INTER_LINEAR)
    else:
        L, R = frame[:, : w // 2], frame[:, w // 2: 2 * (w // 2)]
        if not full:
            L = cv2.resize(L, (w, h), interpolation=cv2.INTER_LINEAR)
            R = cv2.resize(R, (w, h), interpolation=cv2.INTER_LINEAR)
    return L, R


def layout_of(width, height, fmt=None):
    """(over-under, full) from the known format, else guessed from the frame shape."""
    if fmt:
        from .config import FORMATS
        f = FORMATS.get(fmt)
        if f:
            return bool(f[2]), bool(f[3])
    r = width / max(height, 1)
    if r >= 2.9:
        return False, True           # full SBS (e.g. 3840x1080)
    if r <= 1.0:
        return True, True            # full OU (e.g. 1920x2160)
    return False, False              # half SBS (most common half layout)


def measure(L, R):
    """Left / right eye (H,W,3) uint8 -> measurements dict (percentages)."""
    import cv2
    h, w = L.shape[:2]
    s = WORK_W / w if w > WORK_W else 1.0
    if s < 1:
        L = cv2.resize(L, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
        R = cv2.resize(R, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    h, w = L.shape[:2]
    gl = cv2.cvtColor(L, cv2.COLOR_RGB2GRAY)
    gr = cv2.cvtColor(R, cv2.COLOR_RGB2GRAY)
    # vertical misalignment (phase correlation of the whole picture)
    (dx, dy), phase_response = cv2.phaseCorrelate(gl.astype(np.float32), gr.astype(np.float32))
    # parallax: positive = in front of the screen (left-eye x - right-eye x), negative = behind
    rng = int(np.ceil(w * 0.06 / 16.0)) * 16
    sgbm = cv2.StereoSGBM_create(minDisparity=-rng, numDisparities=2 * rng, blockSize=7, P1=8 * 49, P2=32 * 49,
                                 uniquenessRatio=12, speckleWindowSize=60, speckleRange=2,
                                 mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
    disp = sgbm.compute(gl, gr).astype(np.float32) / 16.0
    valid = disp > (-rng - 0.5)
    tex = cv2.Laplacian(gl, cv2.CV_32F)
    valid &= cv2.blur(np.abs(tex), (7, 7)) > 3.0             # only where there is texture to match
    vert = abs(float(dy)) / h * 100 if np.isfinite(dy) and phase_response >= 0.1 else None
    m = dict(valid=float(valid.mean()), vert=vert)
    if valid.sum() < 200:
        m.update(pop=None, deep=None, edge=None, rival=None)
    else:
        dv = disp[valid]
        m["pop"] = max(0.0, float(np.percentile(dv, 99.5))) / w * 100
        m["deep"] = max(0.0, -float(np.percentile(dv, 0.5))) / w * 100
        e = max(2, int(w * EDGE))
        edge_vals = []
        for sl in (slice(0, e), slice(w - e, w)):
            v = valid[:, sl] & (gl[:, sl] > 12)               # (black floating-window ramp = protected)
            if v.sum() > 50:
                edge_vals.append(float(np.percentile(disp[:, sl][v], 98)) / w * 100)
        m["edge"] = max(edge_vals) if edge_vals else 0.0
        # rivalry: the right eye moved by the measured parallax should give the left eye's picture
        xs = np.arange(w, dtype=np.float32)[None].repeat(h, 0) - np.where(valid, disp, 0)
        ys = np.arange(h, dtype=np.float32)[:, None].repeat(w, 1)
        rw = cv2.remap(gr, xs, ys, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        bad = (np.abs(rw.astype(np.int16) - gl.astype(np.int16)) > 30) & valid
        m["rival"] = float(bad.sum() / max(valid.sum(), 1)) * 100
    m["bright"] = abs(float(gl.mean()) - float(gr.mean())) / 255 * 100
    return m


def score(m):
    """Comfort 0-100 for one moment, and the problems found."""
    s, why = 100.0, []
    if m["pop"] is not None and m["pop"] > POP_MAX:
        s -= min(35, (m["pop"] - POP_MAX) * 15)
        why.append("pop")
    if m["deep"] is not None and m["deep"] > DEEP_MAX:
        s -= min(25, (m["deep"] - DEEP_MAX) * 10)
        why.append("deep")
    if m["edge"] is not None and m["edge"] > EDGE_POP:
        s -= min(20, (m["edge"] - EDGE_POP) * 20)
        why.append("edge")
    if m["vert"] is not None and m["vert"] > VERT_MAX:
        s -= min(30, (m["vert"] - VERT_MAX) * 30)
        why.append("vert")
    if m["rival"] is not None and m["rival"] > RIVAL_MAX:
        s -= min(20, (m["rival"] - RIVAL_MAX) * 3)
        why.append("rival")
    if m["bright"] > 3:
        s -= min(10, m["bright"] - 3)
        why.append("bright")
    if any(m[k] is None for k in ("pop", "deep", "edge", "vert", "rival")):
        return None, why
    return max(0.0, s), why


ADVICE = {
    "pop": "things come far out of the screen - Cinema 3D (instead of Pop-Out) or a lower strength is gentler",
    "deep": "the background goes very deep - Normal 3D or a lower strength is easier on big screens",
    "edge": "things in front of the screen touch the frame edge - keep 'Floating window' switched on",
    "vert": "the eyes are shifted vertically - check the player's 3D mode / the file's layout",
    "rival": "the eyes disagree in places (smears or painted areas) - 🎬 Studio 3D with AI painting helps",
    "bright": "the eyes differ in brightness - the source may have a flickering / vignetted picture",
}
NAMES = {"pop": "too much pop-out", "deep": "very deep background", "edge": "frame-edge violations",
         "vert": "vertical misalignment", "rival": "eye mismatch", "bright": "brightness difference"}


def check(path, fmt=None, log=print, samples=SAMPLES, report_dir=None, read=None):
    """Check a finished 3D file -> result dict (also written as a text report). `read(times)` can supply frames
    (tests); otherwise they are read with ffmpeg."""
    from . import ffmpeg_io as fio
    info = fio.probe(path)
    ou, full = layout_of(info.width, info.height, fmt)
    times = [info.duration * (0.03 + 0.94 * i / max(samples - 1, 1)) for i in range(samples)]
    frames = read(times) if read else fio.read_frames_at(info, times, workers=4)
    rows = []
    for t, f in zip(times, frames):
        if f is None:
            continue
        L, R = split(f, ou, full)
        m = measure(L, R)
        sc, why = score(m)
        rows.append(dict(t=round(t, 1), score=round(sc, 1) if sc is not None else None, problems=why,
                         **{k: round(v, 3) if v is not None else None for k, v in m.items()}))
    if not rows:
        log("🩺 3D check: no frames could be read")
        return None
    measured = [r for r in rows if r["score"] is not None]
    overall = float(np.mean([r["score"] for r in measured])) if measured else None
    counts = {}
    for r in rows:
        for p in r["problems"]:
            counts[p] = counts.get(p, 0) + 1
    pop = [r["pop"] for r in rows if r["pop"] is not None]
    deep = [r["deep"] for r in rows if r["deep"] is not None]
    res = dict(file=os.path.basename(path), score=round(overall, 1) if overall is not None else None,
               samples=len(rows), measured=len(measured),
               max_pop=round(max(pop), 2) if pop else None, max_deep=round(max(deep), 2) if deep else None,
               problems=counts, moments=rows)
    if overall is not None:
        grade = "excellent" if overall >= 90 else "good" if overall >= 75 else "fair" if overall >= 60 else "poor"
        lines = [f"🩺 3D check of {res['file']}: comfort {overall:.0f}/100 ({grade}) on {len(measured)} "
                 f"measurable moments - most out of the screen {res['max_pop']:.1f}%, "
                 f"most into it {res['max_deep']:.1f}% of the width"]
    else:
        lines = [f"🩺 3D check of {res['file']}: no moment had enough reliable measurements for a comfort score."]
    if len(measured) != len(rows):
        lines.append(f"   ⚠ {len(rows) - len(measured)} of {len(rows)} moments were unmeasurable; "
                     "they are not counted as safe or used for automatic repair.")
    for p, n in sorted(counts.items(), key=lambda x: -x[1]):
        share = n / len(rows)
        if share >= 0.05:
            worst = [fmt_t(r["t"]) for r in sorted(rows, key=lambda r: r["score"] if r["score"] is not None else -1)
                     if p in r["problems"]][:3]
            lines.append(f"   ⚠ {NAMES[p]} at {n} of {len(rows)} moments (e.g. {', '.join(worst)}): {ADVICE[p]}")
    if measured and not counts:
        lines.append("   ✓ no comfort problems found")
    for ln in lines:
        log(ln)
    res["text"] = "\n".join(lines)
    try:
        from .config import FOLDERS
        d = report_dir or FOLDERS["logs"]
        os.makedirs(d, exist_ok=True)
        base = os.path.splitext(res["file"])[0]
        with open(os.path.join(d, f"{base} - 3D check.txt"), "w", encoding="utf-8") as f:
            f.write(res["text"] + "\n\nMoments (time, comfort, out %, in %, edge %, vertical %, mismatch %):\n")
            for r in rows:
                def fmt(value, digits):
                    return f"{value:5.{digits}f}" if value is not None else "    ?"
                f.write(f"{fmt_t(r['t'])}  {fmt(r['score'], 1)}  {fmt(r['pop'], 2)}  {fmt(r['deep'], 2)}  "
                        f"{fmt(r['edge'], 2)}  {fmt(r['vert'], 2)}  {fmt(r['rival'], 2)}  "
                        f"{' '.join(r['problems'])}\n")
        with open(os.path.join(d, f"{base} - 3D check.json"), "w", encoding="utf-8") as f:
            json.dump({k: v for k, v in res.items() if k != "text"}, f, indent=1)
    except OSError:
        pass
    return res


def fmt_t(t):
    t = int(t)
    return f"{t // 3600}:{t % 3600 // 60:02d}:{t % 60:02d}"
