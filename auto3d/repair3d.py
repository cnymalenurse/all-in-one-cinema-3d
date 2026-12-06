# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""🩺🔧 3D check & repair - before the finished 3D movie is handed over.

After every 3D conversion (switch: "🩺 Check & repair the finished 3D movie" on the 3D tab):
  1. CHECK, densely: one moment every STEP_S seconds of the finished file (not 40 moments) - each split into the
     left / right eye and measured like stereo_qc (pop-out, depth, frame-edge violations, vertical misalignment,
     eye mismatch, brightness difference).
  2. SHOTS: neighbouring problem moments are joined and widened to the shot they are in (cuts found in the file),
     so a repair never starts or stops in the middle of a shot.
  3. REPAIR each shot with the fix for ITS problem:
       • too much pop-out / too deep / frame-edge violation -> the shot is converted again from the 2D original
         with gentler depth (just enough to be comfortable) and the floating window on;
       • eye mismatch (smears, wrong painting)            -> converted again with 🎬 Studio 3D painting + a little
         less depth (less has to be painted);
       • vertical misalignment / brightness difference    -> the second eye is lined up / matched in brightness
         (no new conversion needed).
  4. CHECK AGAIN: the repaired shot is measured at the same moments - it is only used when it is clearly better.
  5. REVIEW: before / after of every repaired shot (keep or reject each). Nobody at the PC (overnight queue): after
     REVIEW_WAIT_S the better versions are kept by themselves.
  6. The movie is rebuilt with the kept repairs (sound, subtitles, chapters and the 3D flag for VR players kept).
If anything goes wrong, the movie stays exactly as it was converted."""
import copy
import os

import numpy as np

STEP_S = 3.0                  # one checked moment every 3 seconds
MAX_SAMPLES = 2400            # (a 2-hour movie)
BAD_SCORE = 75.0              # a moment below this comfort score, with a repairable problem, needs a repair
MIN_GAIN = 3.0                # a repaired shot must score at least this much better
MAX_SHOTS = 40
MAX_SHOT_S = 120.0
MAX_REPAIR_SHARE = 0.30       # at most 30 % of the movie is converted again (the worst shots first)
PAD_S = 1.0                   # without a cut nearby: this much around the problem moments
REVIEW_WAIT_S = 15 * 60
RECONVERT = {"pop", "deep", "edge", "rival"}
POSTFIX = {"vert", "bright"}


# ------------------------------------------------------------------ eyes
def halves(frame, ou):
    """The two eyes as stored in the file (no resizing): (first, second)."""
    h, w = frame.shape[:2]
    return (frame[: h // 2], frame[h // 2: 2 * (h // 2)]) if ou else (frame[:, : w // 2], frame[:, w // 2: 2 * (w // 2)])


def eye_offsets(first, second):
    """(vertical shift of the second eye in its own pixels, brightness gain second -> first)."""
    import cv2
    g1 = cv2.cvtColor(first, cv2.COLOR_RGB2GRAY).astype(np.float32)
    g2 = cv2.cvtColor(second, cv2.COLOR_RGB2GRAY).astype(np.float32)
    (dx, dy), _ = cv2.phaseCorrelate(g1, g2)
    gain = float(g1.mean() + 1.0) / float(g2.mean() + 1.0)
    return float(dy), gain


def postfix(frame, ou, dy=0.0, gain=1.0):
    """Line the second eye up with the first (vertical shift) and match its brightness."""
    import cv2
    out = frame.copy()
    h, w = frame.shape[:2]
    a, b = halves(out, ou)
    sec = b.astype(np.float32)
    if abs(dy) >= 0.25:
        M = np.float32([[1, 0, 0], [0, 1, -dy]])
        sec = cv2.warpAffine(sec, M, (sec.shape[1], sec.shape[0]), flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_REPLICATE)
    if abs(gain - 1.0) >= 0.01:
        sec = sec * gain
    sec = np.clip(sec + 0.5, 0, 255).astype(np.uint8)
    if ou:
        out[h // 2: 2 * (h // 2)] = sec
    else:
        out[:, w // 2: 2 * (w // 2)] = sec
    return out


def measure_frame(frame, ou, full):
    from .stereo_qc import measure, score, split
    L, R = split(frame, ou, full)
    m = measure(L, R)
    sc, why = score(m)
    return m, sc, why


# ------------------------------------------------------------------ 1. dense check
def scan(path, fmt=None, log=print, progress=None, stop=None, read=None, step=None):
    """[(t, score, problems, measurements)] for one moment every `step` seconds."""
    step = step or STEP_S
    from . import ffmpeg_io as fio
    from .stereo_qc import layout_of
    info = fio.probe(path)
    ou, full = layout_of(info.width, info.height, fmt)
    dur = float(info.duration or 0)
    n = int(min(MAX_SAMPLES, max(10, dur // step)))
    times = [dur * (i + 0.5) / n for i in range(n)]
    rows = []
    for k in range(0, n, 48):
        if stop is not None and stop.is_set():
            raise InterruptedError
        ts = times[k:k + 48]
        frames = read(ts) if read else fio.read_frames_at(info, ts, workers=4)
        for t, f in zip(ts, frames):
            if f is None:
                continue
            m, sc, why = measure_frame(f, ou, full)
            rows.append((t, sc, why, m))
        if progress:
            progress(stage="🩺 Checking the finished 3D movie", fraction=min(1.0, (k + 48) / n))
    return rows, (ou, full), info


# ------------------------------------------------------------------ 2. shots
def find_cuts(path, a, b, info=None, frames=None):
    """Shot changes between a and b (seconds) in the finished file (first eye, small)."""
    from . import ffmpeg_io as fio
    from .colour_pins import _is_cut
    import cv2
    info = info or fio.probe(path)
    fps = float(info.fps or 24.0)
    f0, f1 = max(0, int(a * fps)), int(b * fps)
    if frames is None:
        rd = fio.FrameReader(info, f0, max(1, f1 - f0), size=(256, max(2, int(256 * info.height / info.width) // 2 * 2)))
        frames = []
        try:
            while True:
                got = rd.read(64)
                if got is None:
                    break
                frames.extend(got)
        finally:
            rd.close()
    cuts, prev = [], None
    for i, fr in enumerate(frames):
        g = cv2.resize(cv2.cvtColor(np.ascontiguousarray(fr[:, : fr.shape[1] // 2]), cv2.COLOR_RGB2GRAY),
                       (64, 36), interpolation=cv2.INTER_AREA).astype(np.float32)
        if prev is not None and _is_cut(g, prev):
            cuts.append((f0 + i) / fps)
        prev = g
    return cuts


def bad_moment(sc, why):
    return sc is not None and sc < BAD_SCORE and bool(set(why) & (RECONVERT | POSTFIX))


def shots(rows, duration, cuts_near=None, step=None):
    """Problem moments -> shots to repair [dict(a, b, why, samples [(t, score)], score)] (worst first)."""
    step = step or STEP_S
    bad = [(t, sc, why) for t, sc, why, _ in rows if bad_moment(sc, why)]
    groups = []
    for t, sc, why in bad:
        if groups and t - groups[-1][-1][0] <= step * 2.01:
            groups[-1].append((t, sc, why))
        else:
            groups.append([(t, sc, why)])
    if cuts_near is not None:                            # a cut between two problem moments = two shots
        split = []
        for g in groups:
            cs = cuts_near(max(0.0, g[0][0] - 12), min(duration, g[-1][0] + 12))
            cur = [g[0]]
            for x in g[1:]:
                if any(cur[-1][0] < c <= x[0] for c in cs):
                    split.append(cur)
                    cur = [x]
                else:
                    cur.append(x)
            split.append(cur)
        groups = split
    out = []
    for g in groups:
        t0, t1 = g[0][0], g[-1][0]
        a, b = max(0.0, t0 - PAD_S), min(duration, t1 + PAD_S)
        if cuts_near is not None:                        # widen to the shot it is in
            cs = cuts_near(max(0.0, t0 - 12), min(duration, t1 + 12))
            before = [c for c in cs if c <= t0]
            after = [c for c in cs if c > t1]
            a = before[-1] if before else max(0.0, t0 - 12) if cs else a
            b = after[0] if after else min(duration, t1 + 12) if cs else b
        b = min(b, a + MAX_SHOT_S)
        why = set()
        for _, _, w in g:
            why |= set(w) & (RECONVERT | POSTFIX)
        sam = [(t, sc) for t, sc, _ in rows_in(rows, a, b)]
        out.append(dict(a=round(a, 3), b=round(b, 3), why=sorted(why), samples=sam,
                        score=float(np.mean([s for _, s in sam])) if sam else float(np.mean([x[1] for x in g]))))
    merged = []                                          # shots that touch -> one
    for s in sorted(out, key=lambda s: s["a"]):
        if merged and s["a"] < merged[-1]["b"] - 0.05:   # (overlapping; touching shots stay apart)
            m = merged[-1]
            m["b"] = max(m["b"], s["b"])
            m["why"] = sorted(set(m["why"]) | set(s["why"]))
            m["samples"] = [(t, sc) for t, sc, _ in rows_in(rows, m["a"], m["b"])]
            m["score"] = float(np.mean([x for _, x in m["samples"]])) if m["samples"] else m["score"]
        else:
            merged.append(s)
    merged.sort(key=lambda s: s["score"])
    keep, total = [], 0.0
    for s in merged:
        if keep and (len(keep) >= MAX_SHOTS or total + (s["b"] - s["a"]) > MAX_REPAIR_SHARE * max(duration, 1)):
            continue                                     # (the worst shot is always repaired)
        keep.append(s)
        total += s["b"] - s["a"]
    shots.skipped = len(merged) - len(keep)
    return keep


def rows_in(rows, a, b):
    return [(t, sc, why) for t, sc, why, _ in rows if a <= t < b and sc is not None]


# ------------------------------------------------------------------ 3. the fix for each shot
def plan(shot, rows):
    """What to change for this shot: dict(reconvert, factor, floating, studio). With the eyes not lined up (or of a
    different brightness) the depth measurements can't be trusted - the eyes are lined up first (repair())."""
    ms = [m for t, sc, why, m in rows if shot["a"] <= t < shot["b"] and sc is not None]
    why = set(shot["why"])
    if why & POSTFIX:
        return dict(reconvert=False, factor=1.0, floating=False, studio=False)
    return plan_from(why, ms)


def plan_from(why, ms):
    p = dict(reconvert=bool(why & RECONVERT), factor=1.0, floating=False, studio=False)
    if why & {"pop", "deep", "edge"}:
        from .stereo_qc import DEEP_MAX, POP_MAX
        pop = max([m["pop"] for m in ms] or [0.0])
        deep = max([m["deep"] for m in ms] or [0.0])
        f = 1.0
        if pop > POP_MAX:
            f = min(f, POP_MAX / pop)
        if deep > DEEP_MAX:
            f = min(f, DEEP_MAX / deep)
        if "edge" in why:
            f = min(f, 0.85)
            p["floating"] = True
        p["factor"] = float(np.clip(f * 0.95, 0.45, 0.95))
    if "rival" in why:
        p["studio"] = True
        p["factor"] = min(p["factor"], 0.85)
    return p


def postfix_values(frames, ou):
    """The median vertical shift / brightness gain of the second eye over a shot's frames."""
    dys, gains = [], []
    for f in frames:
        if f is None:
            continue
        a, b = halves(f, ou)
        dy, g = eye_offsets(a, b)
        dys.append(dy)
        gains.append(g)
    if not dys:
        return 0.0, 1.0
    dy = float(np.median(dys))
    same_side = np.mean(np.sign(dys) == np.sign(dy)) >= 0.7 if dy else False
    return (dy if same_side and abs(dy) >= 0.5 else 0.0), float(np.clip(np.median(gains), 0.8, 1.25))


def reconvert(source, shot, p, settings, out, log=print, stop=None, make_engine=None, film_duration=None):
    """The shot converted again from the 2D original with the fix. -> path of the new 3D clip"""
    from . import ffmpeg_io as fio
    from .quicktest import _cut
    from .scenes import factor_at
    if make_engine is None:
        from .pipeline import Converter

        def make_engine(s):
            c = Converter(s, log=log, stop_event=stop)
            c._repair_clip = True                           # (no learning / no check of this little clip)
            return c
    src_info = fio.probe(source)
    a, b = shot["a"], shot["b"]
    cut = _cut(source, a, b - a, os.path.splitext(out)[0] + "_2d.mkv", src_info)
    s2 = copy.deepcopy(settings)
    f = p["factor"] * factor_at(getattr(settings, "scene_depth", None), (a + b) / 2)
    s2.scene_depth = [[0.0, (b - a) + 5.0, round(float(f), 3)]]
    if p["floating"]:
        s2.floating_window = True
    if p["studio"]:
        s2.studio3d = s2.occlusion_fill = s2.ai_paint = True
    for k, v in (("qc_3d", False), ("subs_3d", False), ("repair_3d", False), ("keep_temp", False),
                 ("vr_naming", False), ("container", "mkv")):
        if hasattr(s2, k):
            setattr(s2, k, v)
    res = make_engine(s2).convert(cut, out)
    try:
        os.remove(cut)
    except OSError:
        pass
    return res if isinstance(res, str) and os.path.exists(res) else out


# ------------------------------------------------------------------ 5/6. review + rebuild
def rebuild(finished, fixes, fmt=None, log=print, progress=None, stop=None, encoder=None, stereo=None,
            stage="🔧 Putting the repaired shots into the movie"):
    """fixes: [dict(f0, f1, clip or None, dy, gain)] -> the finished movie rebuilt with them (in place).
    stereo=False: a 2D movie (no 3D flag); None: from the layout."""
    from . import ffmpeg_io as fio
    from .config import FOLDERS
    from .stereo_qc import layout_of
    fin = fio.probe(finished)
    ou, _ = layout_of(fin.width, fin.height, fmt)
    tmp = os.path.join(FOLDERS["temp"], "repair3d")
    os.makedirs(tmp, exist_ok=True)
    W, H = fin.width - fin.width % 2, fin.height - fin.height % 2
    if encoder is None:
        try:
            from . import hardware
            encoder = fio.pick_encoder("auto", W, hardware.detect().encoders)
        except Exception:       # noqa
            encoder = fio.pick_encoder("auto", W, ())
    bitrate = max(6_000_000, int(os.path.getsize(finished) * 8 / max(fin.duration, 1) * 1.05))
    tmp_video = os.path.join(tmp, "rebuilt.video.mkv")
    fixes = sorted(fixes, key=lambda x: x["f0"])
    rd = fio.FrameReader(fin, 0, None, size=(W, H))
    wr = fio.AsyncWriter(tmp_video, W, H, fin.fps_str, encoder, bitrate)
    readers = [None] * len(fixes)
    idx, k, changed = 0, 0, 0
    try:
        while True:
            if stop is not None and stop.is_set():
                raise InterruptedError
            batch = rd.read(24)
            if batch is None:
                break
            out = []
            for fr in batch:
                while k < len(fixes) and idx >= fixes[k]["f1"]:
                    if readers[k] is not None:
                        readers[k].close()
                        readers[k] = None
                    k += 1
                frame = fr
                if k < len(fixes) and idx >= fixes[k]["f0"]:
                    fx = fixes[k]
                    if fx.get("clip"):
                        if readers[k] is None and not fx.get("_used"):
                            readers[k] = fio.FrameReader(fio.probe(fx["clip"]), 0, None, size=(W, H))
                        got = readers[k].read(1) if readers[k] is not None else None
                        if got is None:
                            if readers[k] is not None:
                                readers[k].close()
                                readers[k] = None
                            fx["_used"] = True
                        else:
                            frame = got[0]
                    if fx.get("dy") or abs(fx.get("gain", 1.0) - 1.0) >= 0.01:
                        frame = postfix(frame, ou, fx.get("dy", 0.0), fx.get("gain", 1.0))
                    changed += 1
                out.append(frame)
                idx += 1
            wr.write(np.stack(out))
            if progress and fin.frames:
                progress(stage=stage, fraction=min(1.0, idx / fin.frames))
        wr.close()
    except BaseException:
        wr.abort()
        raise
    finally:
        rd.close()
        for r in readers:
            if r is not None:
                r.close()
    ext = os.path.splitext(finished)[1].lower()
    tmp_out = os.path.join(tmp, "rebuilt" + ext)
    cmd = [fio.ffmpeg_bin(), "-v", "error", "-y", "-i", tmp_video, "-i", finished, "-map", "0:v:0", "-map", "1:a?",
           "-map", "1:s?", "-map_metadata", "1", "-map_chapters", "1", "-c", "copy"]
    if stereo is None:
        stereo = False if fmt in ("2d",) else ("top_bottom" if ou else "left_right")
    if ext == ".mkv" and stereo:
        cmd += ["-metadata:s:v:0", f"stereo_mode={stereo}"]
    if ext == ".mp4":
        cmd += ["-movflags", "+faststart"]
    r = fio.run(cmd + [tmp_out])
    if r.returncode != 0:
        raise RuntimeError("Could not rebuild the movie: " + (r.stderr or "")[-300:])
    if ext == ".mp4" and stereo:                         # 🥽 the 3D flag VR players look for
        try:
            from .mp4meta import inject_st3d
            inject_st3d(tmp_out, stereo, log=lambda m: None)
        except Exception:       # noqa
            pass
    from .versions import replace_keeping
    replace_keeping(tmp_out, finished, "3D / shot repair", log=log)         # ↶ the version before is kept
    for p in os.listdir(tmp):
        try:
            os.remove(os.path.join(tmp, p))
        except OSError:
            pass
    return changed


def _thumb(frame, w=480):
    import cv2
    if frame is None:
        return None
    h = int(frame.shape[0] * w / frame.shape[1]) // 2 * 2
    return cv2.resize(frame, (w, max(2, h)), interpolation=cv2.INTER_AREA)


def repair(source, finished, settings, log=print, progress=None, stop=None, review=None, make_engine=None,
           read=None, read_clip=None, cuts_near=None, encoder=None):
    """The whole check & repair. Returns a summary dict (repaired shots, before / after comfort)."""
    from . import ffmpeg_io as fio
    from .config import FOLDERS
    from .repair_video import Clock, estimate, fmt_dur
    import time as _time
    fmt = getattr(settings, "output_format", None)
    t_all = _time.time()
    rows, (ou, full), info = scan(finished, fmt, log, Clock(progress), stop, read=read)
    t_check = _time.time() - t_all
    if not rows:
        return dict(repaired=0, shots=0)
    measured = [sc for _, sc, _, _ in rows if sc is not None]
    overall = float(np.mean(measured)) if measured else None
    unknown = len(rows) - len(measured)
    if unknown:
        log(f"🩺 {unknown} of {len(rows)} moments were unmeasurable and are excluded from automatic repair.")
    if overall is None:
        log("🩺 No reliable 3D comfort score could be measured; the movie is left unchanged.")
        return dict(repaired=0, shots=0, score=None, check_s=t_check, total_s=t_check)
    dur = float(info.duration or 0)
    if cuts_near is None:
        def cuts_near(a, b):
            try:
                return find_cuts(finished, a, b, info)
            except Exception:       # noqa
                return []
    todo = shots(rows, dur, cuts_near)
    nbad = sum(1 for t, sc, why, _ in rows if bad_moment(sc, why))
    log(f"🩺 3D check & repair: {len(rows)} moments checked (one every {STEP_S:.0f} s) in {fmt_dur(t_check)}, "
        f"comfort {overall:.0f}/100 - "
        + (f"{nbad} moment(s) with a problem in {len(todo)} shot(s)." if todo else "nothing needs a repair. ✓"))
    if getattr(shots, "skipped", 0):
        log(f"   ⚠ {shots.skipped} more shot(s) have a problem - so much of the movie that the 3D setting itself is "
            "too strong: the worst shots are repaired now; a gentler preset or a lower strength fixes the rest.")
    if not todo:
        return dict(repaired=0, shots=0, score=overall, check_s=t_check, total_s=t_check)
    speed = getattr(settings, "_speed", None)
    if speed:
        log(f"⏱ Repairing {len(todo)} shot(s) ({fmt_dur(sum(s['b'] - s['a'] for s in todo))} of film) takes about "
            f"{fmt_dur(estimate(todo, speed))}.")
    t_rep = _time.time()
    progress = Clock(progress)
    tmp = os.path.join(FOLDERS["temp"], "repair3d_clips")
    os.makedirs(tmp, exist_ok=True)
    fps = float(info.fps or 24.0)
    reader = read_clip or (lambda path, ts: fio.read_frames_at(fio.probe(path), ts, workers=2))
    items = []
    for i, sh in enumerate(todo):
        if stop is not None and stop.is_set():
            raise InterruptedError
        p = plan(sh, rows)
        names = ", ".join(_NAMES.get(w, w) for w in sh["why"])
        log(f"🔧 {_t(sh['a'])}-{_t(sh['b'])}: {names} - " +
            ("converting this shot again" + (f" with {p['factor']:.0%} depth" if p["factor"] < 1 else "") +
             (", floating window" if p["floating"] else "") + (", Studio 3D painting" if p["studio"] else "")
             if p["reconvert"] else "lining the eyes up"))
        rel = [t - sh["a"] for t, _ in sh["samples"]]
        before_frames = reader(finished, [t for t, _ in sh["samples"]])
        try:
            clip, dy, gain = None, 0.0, 1.0
            after_frames = [f for f in before_frames]
            if set(sh["why"]) & POSTFIX:                 # 1st: line the eyes up / match their brightness
                dy, gain = postfix_values(before_frames, ou)
                after_frames = [postfix(f, ou, dy, gain) if f is not None else None for f in before_frames]
                ms = [measure_frame(f, ou, full) for f in after_frames if f is not None]
                ms = [result for result in ms if result[1] is not None]
                still = set()
                for w in RECONVERT:                      # a depth problem that is still there in 30 %+ of it
                    if sum(1 for _, _, why in ms if w in why) >= max(1, 0.3 * len(ms)):
                        still.add(w)
                if still:
                    p = plan_from(still, [m for m, _, _ in ms])
                    log(f"   eyes lined up; still {', '.join(_NAMES[w] for w in sorted(still))} - converting this "
                        f"shot again with {p['factor']:.0%} depth")
            if p["reconvert"]:
                clip = reconvert(source, sh, p, settings, os.path.join(tmp, f"shot{i}.mkv"), log=log, stop=stop,
                                 make_engine=make_engine, film_duration=dur)
                dy, gain = 0.0, 1.0                      # a fresh conversion: both eyes made new
                after_frames = reader(clip, rel)
            new = [measure_frame(f, ou, full)[1] for f in after_frames if f is not None]
            old = [s for _, s in sh["samples"]]
            if len(new) != len(old) or any(score is None for score in new):
                log("   repaired shot could not be measured reliably at every original sample; keeping the original")
                continue
            after = float(np.mean(new)) if new else 0.0
            before = float(np.mean(old)) if old else sh["score"]
        except InterruptedError:
            raise
        except Exception as e:      # noqa  (this shot stays as it was)
            log(f"   this shot could not be repaired ({type(e).__name__}: {str(e)[:120]}) - it stays as it was")
            continue
        better = after >= before + MIN_GAIN
        log(f"   comfort {before:.0f} → {after:.0f}" + ("" if better else " - not better, the shot stays as it was"))
        mid = len(before_frames) // 2
        items.append(dict(a=sh["a"], b=sh["b"], why=sh["why"], before=before, after=after, better=better,
                          f0=int(round(sh["a"] * fps)), f1=int(round(sh["b"] * fps)), clip=clip, dy=dy, gain=gain,
                          thumb_before=_thumb(before_frames[mid] if before_frames else None),
                          thumb_after=_thumb(after_frames[mid] if after_frames else None)))
        if progress:
            progress(stage="🔧 Repairing shots", fraction=(i + 1) / len(todo))
    keep = [it["better"] for it in items]
    if review and any(keep):
        try:
            got = review(items)
            if got is not None and len(got) == len(items):
                keep = [bool(k) for k in got]
        except Exception:       # noqa
            pass
    fixes = [dict(f0=it["f0"], f1=it["f1"], clip=it["clip"], dy=it["dy"], gain=it["gain"])
             for it, k in zip(items, keep) if k]
    summary = dict(shots=len(items), repaired=len(fixes), score=overall,
                   items=[{k: v for k, v in it.items() if not k.startswith("thumb")} for it in items])
    try:
        if fixes:
            n = rebuild(finished, fixes, fmt, log=log, progress=progress, stop=stop, encoder=encoder)
            log(f"🔧 {len(fixes)} shot(s) repaired ({n} frames) - the finished 3D movie is updated.")
        elif items:
            log("🔧 No repair was kept - the 3D movie stays as it was converted.")
        summary.update(check_s=t_check, repair_s=_time.time() - t_rep, total_s=_time.time() - t_all)
        log(f"⏱ 3D check & repair took {fmt_dur(summary['total_s'])} (check {fmt_dur(t_check)}, repairs "
            f"{fmt_dur(summary['repair_s'])}).")
    finally:
        for f in os.listdir(tmp):
            try:
                os.remove(os.path.join(tmp, f))
            except OSError:
                pass
    return summary


_NAMES = {"pop": "too much pop-out", "deep": "background too deep", "edge": "cut by the frame edge",
          "vert": "eyes not lined up", "rival": "eyes don't match", "bright": "eyes differ in brightness"}


def _t(t):
    t = int(t)
    return f"{t // 3600}:{t % 3600 // 60:02d}:{t % 60:02d}"
