# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""🩺🔧 Check & repair for every tab (Restore, Colorize, Upscale, All-in-One, Audio) - before the movie is handed over.
(The 3D tab has its own, repair3d.py, which also checks the depth.)

After each job (switch "🩺 Check & repair the finished video" on every tab, on by default):
  1. CHECK - one moment every STEP_S seconds, the finished video next to the video it was made from:
       • picture tabs: BLACK frames the original doesn't have, a FROZEN picture where the original moves, BROKEN
         frames (a glitch, a wrong or corrupted picture - the finished frame doesn't show what the original shows);
       • 🎨 Colorize: also the colour check (colour_qc: flicker, drift, blotches, bleeding, green haze, uncoloured
         patches) - as in ✨ Auto colorize's step 9;
       • 🔊 Audio: DROPOUTS - the finished sound goes silent where the original has sound (every sound track).
  2. SHOTS - problem moments are joined and widened to the shot they are in (cuts found in the original).
  3. REPAIR - each shot is made again from the original with the same tab and the same settings (problems like
     these come from a hiccup - a driver reset, a read error - and are gone when it is done again).
  4. CHECK AGAIN - the new version of the shot is only used when its problem is gone.
  5. REVIEW - before / after of every repaired shot, keep or reject each (nobody at the PC: after 15 minutes the
     fixed ones are kept by themselves).
  6. The movie is rebuilt with the kept repairs (everything else copied as it is). Anything wrong: the movie
     stays exactly as it was made."""
import copy
import os
import subprocess
import time

import numpy as np

STEP_S = 3.0
MAX_SAMPLES = 2400
CORR_MIN = 0.55            # the finished picture must still show what the original shows
BLACK_OUT, BLACK_SRC = 8.0, 25.0
FROZEN_DIFF, MOVING_DIFF = 0.6, 4.0
SILENT_DB, SOUND_DB = -60.0, -40.0
PICTURE_TABS = {"restore", "colorize", "color", "upscale", "allinone"}
NAMES = {"black": "black picture", "frozen": "frozen picture", "broken": "broken frame",
         "dropout": "sound drops out"}


# ------------------------------------------------------------------ ⏱ processing time
def fmt_dur(sec):
    """⏱ A processing time: 0D 01H 23M 45S (timefmt.py)."""
    from .timefmt import dhms
    return dhms(max(0, sec or 0))


class Clock:
    """⏱ Time taken and time left for one part of the work: wraps a progress(stage, fraction) callback so it also
    reports eta (seconds left) and elapsed - the tab's progress panel shows the time left."""

    def __init__(self, progress=None):
        self.t0, self.progress = time.time(), progress

    def elapsed(self):
        return time.time() - self.t0

    def eta(self, fraction):
        el = self.elapsed()
        return el * (1 - fraction) / fraction if fraction > 0.02 else None

    def __call__(self, stage="", fraction=0.0, **k):
        if self.progress is None:
            return
        eta = self.eta(fraction)
        txt = stage + (f" · {fmt_dur(eta)} left" if eta is not None else "")
        self.progress(stage=txt, fraction=fraction, eta=eta, elapsed=self.elapsed())


def estimate(shots_, speed):
    """Seconds to make these shots again: their length x how long this PC took per second of film (the job just
    done), plus the check of each and putting them back."""
    film = sum(s["b"] - s["a"] for s in shots_)
    return film * max(0.05, float(speed or 1.0)) * 1.15 + 20 * len(shots_)


# ------------------------------------------------------------------ measuring
def _small(frame, ou=None):
    """64x36 brightness of a frame (the first eye of a 3D frame)."""
    import cv2
    f = frame
    if ou is True:
        f = f[: f.shape[0] // 2]
    elif ou is False:
        f = f[:, : f.shape[1] // 2]
    g = cv2.cvtColor(np.ascontiguousarray(f), cv2.COLOR_RGB2GRAY)
    rows, cols = np.where(g.mean(1) > 14)[0], np.where(g.mean(0) > 14)[0]      # black bars left out (a tab may
    if len(rows) > g.shape[0] * 0.4 and len(cols) > g.shape[1] * 0.4:           # have removed them)
        g = g[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]
    return cv2.resize(g, (64, 36), interpolation=cv2.INTER_AREA).astype(np.float32)


def _corr(a, b):
    a0, b0 = a - a.mean(), b - b.mean()
    den = float(np.sqrt((a0 * a0).sum() * (b0 * b0).sum()))
    return float((a0 * b0).sum()) / den if den > 1e-3 else 1.0


def stereo_of(src_info, out_info):
    """Is the finished video a 3D frame (two pictures side by side / over-under)? -> None / False (SBS) / True (OU)"""
    sa = src_info.width / max(src_info.height, 1)
    oa = out_info.width / max(out_info.height, 1)
    if abs(oa / sa - 2.0) < 0.15:
        return False
    if abs(sa / oa - 2.0) < 0.15:
        return True
    return None


def picture_problems(s_small, o_small, prev):
    """Problems of one moment. prev = (source, output) smalls of the moment before (frozen check)."""
    why = []
    if o_small.mean() < BLACK_OUT and s_small.mean() > BLACK_SRC:
        why.append("black")
    elif s_small.std() > 8 and o_small.std() > 4 and _corr(s_small, o_small) < CORR_MIN:
        why.append("broken")
    if prev is not None and "black" not in why:          # (black is black - not also "frozen")
        ps, po = prev
        if np.abs(o_small - po).mean() < FROZEN_DIFF and np.abs(s_small - ps).mean() > MOVING_DIFF:
            why.append("frozen")
    return why


def scan_picture(source, output, log=print, progress=None, stop=None, read=None, step=None):
    """[(t, problems)] - one moment every `step` seconds, the finished picture next to the original."""
    from . import ffmpeg_io as fio
    step = step or STEP_S
    si, oi = fio.probe(source), fio.probe(output)
    ou = stereo_of(si, oi)
    dur = min(float(si.duration or 0), float(oi.duration or 0))
    n = int(min(MAX_SAMPLES, max(8, dur // step)))
    times = [dur * (i + 0.5) / n for i in range(n)]
    rows, prev = [], None
    for k in range(0, n, 48):
        if stop is not None and stop.is_set():
            raise InterruptedError
        ts = times[k:k + 48]
        sf = read(source, ts) if read else fio.read_frames_at(si, ts, workers=3)
        of = read(output, ts) if read else fio.read_frames_at(oi, ts, workers=3)
        for t, a, b in zip(ts, sf, of):
            if a is None or b is None:
                prev = None
                continue
            ss, os_ = _small(a), _small(b, ou)
            rows.append((t, picture_problems(ss, os_, prev)))
            prev = (ss, os_)
        if progress:
            progress(stage="🩺 Checking the finished video", fraction=min(1.0, (k + 48) / n))
    return rows


def loudness(path, track=0, rate=4000):
    """dB of each STEP_S window of one sound track (mono, 4 kHz - plenty to hear a dropout)."""
    from . import ffmpeg_io as fio
    r = subprocess.run([fio.ffmpeg_bin(), "-v", "error", "-i", path, "-map", f"0:a:{track}", "-ac", "1", "-ar",
                        str(rate), "-f", "s16le", "-"], capture_output=True,
                       creationflags=0x08000000 if os.name == "nt" else 0)
    a = np.frombuffer(r.stdout, np.int16).astype(np.float32) / 32768.0
    w = int(rate * STEP_S)
    n = len(a) // w
    if n == 0:
        return np.zeros(0)
    rms = np.sqrt((a[: n * w].reshape(n, w) ** 2).mean(1) + 1e-12)
    return 20 * np.log10(rms)


def audio_tracks(path):
    from . import ffmpeg_io as fio
    r = fio.run([fio.ffprobe_bin(), "-v", "error", "-select_streams", "a", "-show_entries", "stream=index",
                 "-of", "csv=p=0", path])
    return len([x for x in r.stdout.split() if x.strip()])


def scan_audio(source, output, log=print, progress=None, stop=None):
    """[(t, problems)] - every sound track of the finished video next to the original's first one."""
    ref = loudness(source, 0)
    rows = {}
    for k in range(audio_tracks(output)):
        if stop is not None and stop.is_set():
            raise InterruptedError
        out = loudness(output, k)
        for i in range(min(len(ref), len(out))):
            t = (i + 0.5) * STEP_S
            rows.setdefault(t, [])
            if out[i] < SILENT_DB and ref[i] > SOUND_DB and "dropout" not in rows[t]:
                rows[t].append("dropout")
        if progress:
            progress(stage="🩺 Checking the finished sound", fraction=(k + 1) / max(1, audio_tracks(output)))
    return sorted(rows.items())


# ------------------------------------------------------------------ shots
def shots(rows, duration, cuts_near=None, pad=1.0, max_s=120.0):
    """[dict(a, b, why, times)] - neighbouring problem moments joined, widened to their shot."""
    bad = [(t, w) for t, w in rows if w]
    groups = []
    for t, w in bad:
        if groups and t - groups[-1][-1][0] <= STEP_S * 2.01:
            groups[-1].append((t, w))
        else:
            groups.append([(t, w)])
    out = []
    for g in groups:
        t0, t1 = g[0][0], g[-1][0]
        a, b = max(0.0, t0 - pad), min(duration, t1 + pad)
        if cuts_near is not None:
            cs = cuts_near(max(0.0, t0 - 12), min(duration, t1 + 12))
            before = [c for c in cs if c <= t0]
            after = [c for c in cs if c > t1]
            if before:
                a = before[-1]
            if after:
                b = after[0]
        b = min(b, a + max_s)
        why = sorted({x for _, w in g for x in w})
        out.append(dict(a=round(a, 3), b=round(b, 3), why=why, times=[t for t, _ in g]))
    merged = []
    for s in out:
        if merged and s["a"] < merged[-1]["b"]:
            m = merged[-1]
            m["b"], m["why"] = max(m["b"], s["b"]), sorted(set(m["why"]) | set(s["why"]))
            m["times"] += s["times"]
        else:
            merged.append(s)
    return merged


# ------------------------------------------------------------------ repairing
def remake(source, shot, settings, out, make_engine, log=print):
    """The shot made again from the original with the same tab and settings. -> path"""
    from . import ffmpeg_io as fio
    from .quicktest import _cut
    a, b = shot["a"], shot["b"]
    cut = _cut(source, a, b - a, os.path.splitext(out)[0] + "_src.mkv", fio.probe(source))
    s2 = copy.deepcopy(settings)
    if hasattr(s2, "time_offset"):
        s2.time_offset = float(getattr(settings, "time_offset", 0.0) or 0.0) + float(a)
    if hasattr(s2, "pins_video") and not getattr(s2, "pins_video", ""):
        s2.pins_video = source
    for k, v in (("repair_check", False), ("repair_3d", False)):
        if hasattr(s2, k):
            setattr(s2, k, v)
    eng = make_engine(s2)
    try:
        eng._repair_clip = True
    except Exception:       # noqa
        pass
    ret = eng.convert(cut, out)
    try:
        os.remove(cut)
    except OSError:
        pass
    return ret if isinstance(ret, str) and os.path.exists(ret) else out


def splice_audio(finished, fixes, log=print):
    """Every sound track of the finished video with the repaired stretches from the remade clips (picture,
    subtitles and chapters copied as they are). fixes: [dict(a, b, clip)]"""
    from . import ffmpeg_io as fio
    from .config import FOLDERS
    n = audio_tracks(finished)
    if not n or not fixes:
        return 0
    fixes = sorted(fixes, key=lambda f: f["a"])
    cmd = [fio.ffmpeg_bin(), "-v", "error", "-y", "-i", finished]
    for f in fixes:
        cmd += ["-i", f["clip"]]
    parts, maps = [], []
    for k in range(n):
        seq, t = [], 0.0
        for j, f in enumerate(fixes, 1):
            lab = f"o{k}_{j}"
            parts.append(f"[0:a:{k}]atrim={t:.3f}:{f['a']:.3f},asetpts=PTS-STARTPTS[{lab}]")
            seq.append(f"[{lab}]")
            cl = f"c{k}_{j}"
            parts.append(f"[{j}:a:{min(k, max(0, audio_tracks(f['clip']) - 1))}]atrim=0:{f['b'] - f['a']:.3f},"
                         f"asetpts=PTS-STARTPTS[{cl}]")
            seq.append(f"[{cl}]")
            t = f["b"]
        parts.append(f"[0:a:{k}]atrim=start={t:.3f},asetpts=PTS-STARTPTS[e{k}]")
        seq.append(f"[e{k}]")
        parts.append("".join(seq) + f"concat=n={len(seq)}:v=0:a=1[a{k}]")
        maps += ["-map", f"[a{k}]"]
    tmp = os.path.join(FOLDERS["temp"], "repair_audio" + os.path.splitext(finished)[1])
    os.makedirs(os.path.dirname(tmp), exist_ok=True)
    cmd += ["-filter_complex", ";".join(parts), "-map", "0:v?"] + maps + ["-map", "0:s?", "-map_metadata", "0",
                                                                           "-map_chapters", "0", "-c:v", "copy",
                                                                           "-c:s", "copy", "-c:a", "aac", "-b:a",
                                                                           "320k", tmp]
    r = fio.run(cmd)
    if r.returncode != 0:
        raise RuntimeError("sound could not be put back: " + (r.stderr or "")[-300:])
    from .versions import replace_keeping
    replace_keeping(tmp, finished, "sound repair", log=log)                 # ↶ the version before is kept
    return len(fixes)


def repair(source, finished, settings, tab, make_engine, log=print, progress=None, stop=None, review=None,
           read=None, cuts_near=None, speed=None):
    """The check & repair of one finished video. speed = seconds this PC took per second of film for the job
    (for the ⏱ estimate). Returns a summary dict (with the times taken)."""
    from . import ffmpeg_io as fio
    from .config import FOLDERS
    audio = tab == "audio"
    t_all = time.time()
    rows = scan_audio(source, finished, log, Clock(progress), stop) if audio else \
        scan_picture(source, finished, log, Clock(progress), stop, read=read)
    t_check = time.time() - t_all
    nbad = sum(1 for _, w in rows if w)
    si = fio.probe(source)
    dur = float(si.duration or 0)
    if cuts_near is None:
        def cuts_near(a, b):
            try:
                from .repair3d import find_cuts
                return find_cuts(source, a, b, si)
            except Exception:       # noqa
                return []
    todo = shots(rows, dur, cuts_near) if nbad else []
    log(f"🩺 Check: {len(rows)} moments of {os.path.basename(finished)} checked (one every {STEP_S:.0f} s) in "
        f"{fmt_dur(t_check)} - "
        + (f"{nbad} with a problem in {len(todo)} shot(s): "
           + ", ".join(sorted({NAMES[w] for s in todo for w in s["why"]})) + "." if todo else "all good. ✓"))
    if not todo:
        return dict(shots=0, repaired=0, check_s=t_check, repair_s=0.0, total_s=t_check)
    if speed:
        log(f"⏱ Making {len(todo)} shot(s) again ({fmt_dur(sum(s['b'] - s['a'] for s in todo))} of film) takes "
            f"about {fmt_dur(estimate(todo, speed))}.")
    t_rep = time.time()
    clock = Clock(progress)
    tmp = os.path.join(FOLDERS["temp"], "repair_clips")
    os.makedirs(tmp, exist_ok=True)
    reader = read or (lambda path, ts: fio.read_frames_at(fio.probe(path), ts, workers=2))
    fps = float(fio.probe(finished).fps or si.fps or 24.0)
    items = []
    try:
        for i, sh in enumerate(todo):
            if stop is not None and stop.is_set():
                raise InterruptedError
            log(f"🔧 {_t(sh['a'])}-{_t(sh['b'])}: {', '.join(NAMES[w] for w in sh['why'])} - making this shot again "
                f"({i + 1} of {len(todo)})")
            clock(stage=f"🔧 Repairing shot {i + 1} of {len(todo)}", fraction=i / len(todo))
            try:
                clip = remake(source, sh, settings, os.path.join(tmp, f"shot{i}{os.path.splitext(finished)[1]}"),
                              make_engine, log)
                rel = [t - sh["a"] for t in sh["times"]]
                if audio:
                    lo = loudness(clip, 0)
                    ref = loudness(source, 0)
                    fixed = all(int(t // STEP_S) - int(sh["a"] // STEP_S) >= len(lo) or
                                lo[int(t // STEP_S) - int(sh["a"] // STEP_S)] >= SILENT_DB
                                for t in sh["times"] if int(t // STEP_S) < len(ref))
                    tb = ta = None
                else:
                    src_f = reader(source, sh["times"])
                    new_f = reader(clip, rel)
                    old_f = reader(finished, sh["times"])
                    ou = stereo_of(si, fio.probe(clip))
                    left = [picture_problems(_small(a), _small(b, ou), None) for a, b in zip(src_f, new_f)
                            if a is not None and b is not None]
                    fixed = bool(left) and sum(1 for w in left if set(w) & {"black", "broken"}) == 0
                    mid = len(old_f) // 2
                    from .repair3d import _thumb
                    tb = _thumb(old_f[mid]) if old_f else None
                    ta = _thumb(new_f[mid]) if new_f else None
            except InterruptedError:
                raise
            except Exception as e:      # noqa
                log(f"   this shot could not be made again ({type(e).__name__}: {str(e)[:120]}) - it stays as it was")
                continue
            log("   ✓ fixed" if fixed else "   still not right - the shot stays as it was")
            items.append(dict(a=sh["a"], b=sh["b"], why=sh["why"], before=0.0 if fixed else 0.0,
                              after=100.0 if fixed else 0.0, better=fixed, clip=clip,
                              f0=int(round(sh["a"] * fps)), f1=int(round(sh["b"] * fps)), dy=0.0, gain=1.0,
                              thumb_before=tb, thumb_after=ta))
        keep = [it["better"] for it in items]
        if review and any(keep):
            try:
                got = review(items)
                if got is not None and len(got) == len(items):
                    keep = [bool(k) for k in got]
            except Exception:       # noqa
                pass
        kept = [it for it, k in zip(items, keep) if k]
        if kept and audio:
            splice_audio(finished, [dict(a=it["a"], b=it["b"], clip=it["clip"]) for it in kept], log)
        elif kept:
            from .repair3d import rebuild
            rebuild(finished, [dict(f0=it["f0"], f1=it["f1"], clip=it["clip"], dy=0.0, gain=1.0) for it in kept],
                    None, log=log, progress=Clock(progress), stop=stop, stereo=_stereo_tag(finished),
                    stage="🔧 Putting the repaired shots into the video")
        t_repair, total = time.time() - t_rep, time.time() - t_all
        if kept:
            log(f"🔧 {len(kept)} shot(s) repaired - {os.path.basename(finished)} is updated.")
        elif items:
            log("🔧 No repair was kept - the video stays as it was made.")
        log(f"⏱ Check & repair took {fmt_dur(total)} (check {fmt_dur(t_check)}, repairs {fmt_dur(t_repair)}).")
        return dict(shots=len(items), repaired=len(kept), check_s=t_check, repair_s=t_repair, total_s=total)
    finally:
        for f in os.listdir(tmp):
            try:
                os.remove(os.path.join(tmp, f))
            except OSError:
                pass


def _stereo_tag(path):
    """The 3D flag the finished file already has (a 3D All-in-One result keeps it), else False."""
    try:
        from .finisher import describe
        return describe(path).get("stereo") or False
    except Exception:       # noqa
        return False


def _t(t):
    t = int(t)
    return f"{t // 3600}:{t % 3600 // 60:02d}:{t % 60:02d}"


# ------------------------------------------------------------------ 🎨 colour check for the Colorize tab
def before_name(finished):
    """'X (Colorized).mkv' -> 'X (Colorized) (before colour repair).mkv' (numbered when taken)."""
    base, ext = os.path.splitext(finished)
    p, n = f"{base} (before colour repair){ext}", 2
    while os.path.exists(p):
        p, n = f"{base} (before colour repair {n}){ext}", n + 1
    return p


def save_repaired(repaired, finished, log=print):
    """💾 The repaired video takes the finished name; the colorized video as it came out of step 8 stays next to it
    ('… (before colour repair)') - so a repair you don't like later, or a crash halfway, never loses it."""
    import shutil
    before = before_name(finished)
    os.replace(finished, before)                         # same folder: instant
    try:
        shutil.move(repaired, finished)                  # (the repair is made in the temp folder - maybe another drive)
    except Exception:
        if not os.path.exists(finished):
            os.replace(before, finished)
        raise
    log(f"💾 The colorized video before the repair is kept: {before}")
    return before


def colour_check(finished, log=print, progress=None, stop=None, review=None, scan=None, fix=None, model="",
                 learn=True, editor=None, auto=False):
    """🎨 Colorize tab (▶ Start): the colour check & repair of ✨ Auto colorize's step 9 (colour_qc) - every frame
    checked, the defects repaired (only the colour, never the picture's detail), before / after, then kept."""
    from . import colour_qc as Q
    from . import ffmpeg_io as fio
    from .config import FOLDERS
    t0 = time.time()
    rep = (scan or Q.scan)(finished, log=log, progress=Clock(progress), stop=stop)
    if not rep or not rep.get("bad"):
        log(f"🎨 Colour check: no colour defects found ({fmt_dur(time.time() - t0)}). ✓")
        return 0
    d = os.path.join(FOLDERS["temp"], "colour_repair")
    os.makedirs(d, exist_ok=True)
    base, ext = os.path.splitext(os.path.basename(finished))
    out = os.path.join(d, base + " (repaired)" + ext)
    painter = None
    try:
        import torch
        from . import ai_paint
        painter = ai_paint.get("cuda" if torch.cuda.is_available() else "cpu", log)
    except Exception:       # noqa
        painter = None
    out = (fix or Q.repair)(finished, rep, out, log=log, progress=Clock(progress), stop=stop, painter=painter) or out
    if not os.path.exists(out):
        return 0
    use = None
    if auto or editor:
        from . import colour_edit as CE
    if auto:                                             # 🤖 the program decides what really needed fixing
        try:
            S = CE.Session(finished, out, rep, painter=painter)
            S.auto_decide(log=log)
            if S.changed():
                tmp = os.path.splitext(out)[0] + " (auto)" + ext
                S.render(tmp, log=log, progress=Clock(progress), stop=stop)
                os.replace(tmp, out)
            S.forget()
            use = True
        except InterruptedError:
            raise
        except Exception as e:      # noqa
            log(f"🤖 Auto repair could not decide ({type(e).__name__}) - the repair is shown to you.")
    elif editor:                                         # 🖌 full-screen inspector & editor
        try:
            got = editor(dict(src=finished, out=finished, repaired=out, report=rep, painter=painter))
            use = True if got is None else bool(got)     # nobody answered: the repair is kept
        except Exception as e:      # noqa
            log(f"🖌 The colour editor could not open ({type(e).__name__}) - simple review instead.")
            use = None
    evs = rep.get("events") or []
    items = []
    for a, b, kind, n in (evs[:30] if use is None else []):
        t = (a + b) / 2
        from .repair3d import _thumb
        try:
            tb = _thumb(fio.read_frame_at(fio.probe(finished), t))
            ta = _thumb(fio.read_frame_at(fio.probe(out), t))
        except Exception:       # noqa
            tb = ta = None
        items.append(dict(a=a, b=b, why=[Q.KINDS.get(kind, kind)], before=0.0, after=100.0, better=True,
                          thumb_before=tb, thumb_after=ta))
    use = True if use is None else use
    if review and items:
        try:
            got = review(items)
            use = got is None or any(got)
        except Exception:       # noqa
            use = True
    if use:
        save_repaired(out, finished, log=log)                                # 💾 the version before is kept
        log(f"🎨 Colour defects repaired in {rep['bad']} frame(s) - {os.path.basename(finished)} is updated "
            f"(⏱ {fmt_dur(time.time() - t0)}).")
        if learn:                                        # 📚 🩺 the colorizer learns from the repair you kept
            try:
                from . import learn_colour as LC
                LC.remember_decision(rep.get("counts"), True)
                LC.remember_repairs(model, rep)
                LC.learn_repaired(finished, rep, log=log)
            except Exception as e:      # noqa
                log(f"📚 repair learning skipped ({type(e).__name__})")
        return 1
    os.remove(out)
    if learn:
        try:
            from .learn_colour import remember_decision
            remember_decision(rep.get("counts"), False)          # 📚 rejected: teaches nothing else
        except Exception:       # noqa
            pass
    log("🎨 Colour repairs not kept - the colorized video stays as it was.")
    return 0
