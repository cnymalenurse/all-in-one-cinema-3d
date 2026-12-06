# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""🎓 Colour tutor - Claude Colorizer AI teaches every other colour engine in the program.

Claude Colorizer AI learns a lot: your example photos, the real colours of your approved films, the repairs you
kept, your 👍 / 👎 scene ratings, the overnight fine-tuning. The other engines (DDColor-L, DDColor Artistic,
DeOldify Stable / Artistic, DDColor Tiny on its own, and any colour model you add) could not use any of that -
most of them are fixed ONNX files that can't be retrained. The tutor fixes that:

  1. After every film you approve (and the repaired frames you kept), the film's good frames are the LESSONS - the
     colours Claude Colorizer AI and you agreed on (the same pictures the 🌙 overnight fine-tuning uses).
  2. Each engine colours the black & white version of every new lesson. The tutor compares, pixel by pixel, what
     the engine made with what was approved - for each brightness and each colour the engine tends to make - and
     keeps the totals (a small table per engine: 8 brightness x 16 x 16 colour cells).
  3. From the table it builds that engine's CORRECTION: "when you make this colour at this brightness, the
     approved colour was usually this". Cells seen only a few times are trusted only a little.
  4. 🛡 Safe, like the fine-tuning: 10 % of the lessons are never learned from - they test it. The correction is
     only switched on when it makes the engine's colours clearly closer to the approved ones (>= 3 %) and not
     paler; otherwise that engine stays as it was. It is re-checked after every new film.
  5. The correction is used every time the engine colours - on its own AND inside Claude Colorizer AI (its
     members), so Claude Colorizer AI gets better too. Only colour changes, never the picture's detail.
  6. 💾 Kept: models\\colorize\\finetune\\tutor (one small file per engine, never overwritten by an update, in the
     learning backup). Existing imported tables can still be read locally; no online sharing is performed.
  7. If an engine changes (the 🌙 fine-tuned DDColor Tiny is renewed), its table starts again by itself."""
import hashlib
import json
import os
import re
import threading
import time

import numpy as np

from .config import FOLDERS

NL, NC = 8, 16                  # table: brightness x a x b cells
AB_MAX = 96.0                   # colour range covered (Lab a / b)
STAT = 128                      # lessons are compared at this size
SHRINK = 400.0                  # a cell needs about this many pixels before it is fully trusted
MAX_DELTA = 40.0
MIN_GAIN = 0.03                 # test lessons must get >= 3 % closer to the approved colours
MAX_PALER = 0.08                # ... and not more than 8 % paler
MIN_TEST = 6                    # fewer own test lessons: only the community table (if any) is used
COMMUNITY_WEIGHT = 0.5
BATCH = 4
_LOCK = threading.Lock()
_CACHE = {}


def tutor_dir():
    d = os.path.join(FOLDERS["models"], "colorize", "finetune", "tutor")
    os.makedirs(d, exist_ok=True)
    return d


def community_file():
    from .claude_color import EX_DIR
    return os.path.join(EX_DIR, "_community_tutor.npz")


def slug(model):
    s = re.sub(r"[^A-Za-z0-9]+", "_", str(model)).strip("_")[:60]
    return f"{s}_{hashlib.md5(str(model).encode()).hexdigest()[:6]}"


def settings_file():
    return os.path.join(FOLDERS["settings"], "engine_tutor.json")


def settings():
    try:
        with open(settings_file(), encoding="utf-8") as f:
            d = json.load(f)
    except Exception:       # noqa
        d = {}
    return {"use": bool(d.get("use", True))}


def set_use(on):
    os.makedirs(os.path.dirname(settings_file()), exist_ok=True)
    with open(settings_file(), "w", encoding="utf-8") as f:
        json.dump({"use": bool(on)}, f)
    _CACHE.clear()


# ------------------------------------------------------------------ which engines
def engines():
    """The colour engines that can be taught: every installed model except Claude Colorizer AI itself."""
    try:
        from .colorize import is_downloaded, list_models
        return [name for name, m in list_models().items() if m.get("kind") != "claude" and is_downloaded(name)]
    except Exception:       # noqa
        return []


def variant(model):
    """The engine as it is used now ('DDColor Tiny' and its 🌙 fine-tuned version are different engines)."""
    if str(model).startswith("DDColor Tiny"):
        try:
            from .finetune import use_tuned
            p = use_tuned()
            if p:
                return f"{model}|tuned {int(os.path.getmtime(p))}"
        except Exception:       # noqa
            pass
    return str(model)


# ------------------------------------------------------------------ the table
def _blank():
    return dict(sum_t=np.zeros((NL, NC, NC, 2)), sum_e=np.zeros((NL, NC, NC, 2)), n=np.zeros((NL, NC, NC)))


def _idx(L, a, b):
    li = np.clip(np.rint(L / 100.0 * (NL - 1)), 0, NL - 1).astype(np.int64)
    ai = np.clip(np.rint((a + AB_MAX) / (2 * AB_MAX) * (NC - 1)), 0, NC - 1).astype(np.int64)
    bi = np.clip(np.rint((b + AB_MAX) / (2 * AB_MAX) * (NC - 1)), 0, NC - 1).astype(np.int64)
    return (li * NC + ai) * NC + bi


def add_pair(st, L, ab_e, ab_t):
    """One lesson: L (H,W) 0..100, the engine's ab (2,H,W) and the approved ab (2,H,W) -> into the table."""
    k = _idx(L.ravel(), ab_e[0].ravel(), ab_e[1].ravel())
    size = NL * NC * NC
    st["n"] += np.bincount(k, minlength=size).reshape(NL, NC, NC)
    for c in range(2):
        st["sum_t"][..., c] += np.bincount(k, weights=ab_t[c].ravel(), minlength=size).reshape(NL, NC, NC)
        st["sum_e"][..., c] += np.bincount(k, weights=ab_e[c].ravel(), minlength=size).reshape(NL, NC, NC)


def grid(st, extra=None, w_extra=COMMUNITY_WEIGHT):
    """Table (+ the community table) -> correction grid (NL, NC, NC, 2) of colour shifts."""
    n = st["n"].astype(np.float64)
    st_, se = st["sum_t"].astype(np.float64), st["sum_e"].astype(np.float64)
    if extra is not None:
        n, st_, se = n + w_extra * extra["n"], st_ + w_extra * extra["sum_t"], se + w_extra * extra["sum_e"]
    d = (st_ - se) / np.maximum(n, 1e-9)[..., None]
    trust = (n / (n + SHRINK))[..., None]
    d = d * trust
    # smooth over neighbouring cells (weighted by how much each cell was seen) - no jumps between colours
    w = n[..., None] * trust
    num, den = d * w, w.copy()
    for ax in range(3):
        num = _blur(num, ax)
        den = _blur(den, ax)
    sm = num / np.maximum(den, 1e-9)
    out = np.where(n[..., None] > 0, 0.5 * d + 0.5 * sm, sm * np.minimum(1.0, den / (SHRINK + 1e-9)))
    return np.clip(out, -MAX_DELTA, MAX_DELTA).astype(np.float32)


def _blur(x, ax):
    pad = [(0, 0)] * x.ndim
    pad[ax] = (1, 1)
    p = np.pad(x, pad, mode="edge")
    sl = lambda s: tuple(slice(s, s + x.shape[ax]) if i == ax else slice(None) for i in range(x.ndim))  # noqa
    return 0.25 * p[sl(0)] + 0.5 * p[sl(1)] + 0.25 * p[sl(2)]


def apply_np(L, ab, g):
    """Correct an engine's colours with the grid (trilinear). L (H,W), ab (2,H,W) -> ab."""
    fl = np.clip(L / 100.0 * (NL - 1), 0, NL - 1)
    fa = np.clip((ab[0] + AB_MAX) / (2 * AB_MAX) * (NC - 1), 0, NC - 1)
    fb = np.clip((ab[1] + AB_MAX) / (2 * AB_MAX) * (NC - 1), 0, NC - 1)
    l0, a0, b0 = np.floor(fl).astype(int), np.floor(fa).astype(int), np.floor(fb).astype(int)
    l1, a1, b1 = np.minimum(l0 + 1, NL - 1), np.minimum(a0 + 1, NC - 1), np.minimum(b0 + 1, NC - 1)
    tl, ta, tb = fl - l0, fa - a0, fb - b0
    out = np.zeros((2,) + L.shape, np.float32)
    for li, wl in ((l0, 1 - tl), (l1, tl)):
        for ai, wa in ((a0, 1 - ta), (a1, ta)):
            for bi, wb in ((b0, 1 - tb), (b1, tb)):
                w = wl * wa * wb
                out += np.moveaxis(g[li, ai, bi], -1, 0) * w
    return ab + out


def apply_torch(L, ab, g):
    """The same on the graphics card: L (B,1,S,S) 0..100, ab (B,2,S,S) -> ab. g: torch (1,2,NL,NC,NC)."""
    import torch
    import torch.nn.functional as F
    x = (ab[:, 1] / AB_MAX).clamp(-1, 1)                      # b -> last grid axis
    y = (ab[:, 0] / AB_MAX).clamp(-1, 1)                      # a
    z = (L[:, 0] / 50.0 - 1.0).clamp(-1, 1)                   # brightness
    coords = torch.stack([x, y, z], -1)[None]                 # (1, B, S, S, 3)
    d = F.grid_sample(g.to(ab.dtype), coords.to(ab.dtype), mode="bilinear", padding_mode="border",
                      align_corners=True)[0]                  # (2, B, S, S)
    return ab + d.permute(1, 0, 2, 3)


# ------------------------------------------------------------------ files
def _path(model):
    return os.path.join(tutor_dir(), slug(model) + ".npz")


def load_stats(model):
    try:
        z = np.load(_path(model), allow_pickle=False)
        st = {k: z[k].astype(np.float64) for k in ("sum_t", "sum_e", "n")}
        meta = json.loads(bytes(z["meta"]).decode())
        return st, meta
    except Exception:       # noqa
        return _blank(), dict(model=str(model), seen=[], active=False, gain=0.0, tests=0, lessons=0)


def save_stats(model, st, meta):
    p = _path(model)
    tmp = p + ".tmp.npz"
    np.savez_compressed(tmp, meta=np.frombuffer(json.dumps(meta).encode(), np.uint8), **st)
    os.replace(tmp, p)
    _CACHE.pop(str(model), None)


def load_community():
    """{engine: table} - everyone's lessons, shipped with each new version (shared learning)."""
    out = {}
    try:
        z = np.load(community_file(), allow_pickle=False)
        names = json.loads(bytes(z["names"]).decode())
        for i, m in enumerate(names):
            out[m] = {k: z[f"{i}_{k}"].astype(np.float64) for k in ("sum_t", "sum_e", "n")}
    except Exception:       # noqa
        pass
    return out


def save_community(tables):
    names = sorted(tables)
    arrays = {f"{i}_{k}": np.asarray(tables[m][k], np.float64) for i, m in enumerate(names)
              for k in ("sum_t", "sum_e", "n")}
    p = community_file()
    os.makedirs(os.path.dirname(p), exist_ok=True)
    np.savez_compressed(p + ".tmp.npz", names=np.frombuffer(json.dumps(names).encode(), np.uint8), **arrays)
    os.replace(p + ".tmp.npz", p)


# ------------------------------------------------------------------ used while colouring
def correction(model):
    """The grid to correct this engine with right now, or None (switched off / not better / nothing learned)."""
    if not settings()["use"]:
        return None
    v = variant(model)
    p = _path(v)
    mt = os.path.getmtime(p) if os.path.exists(p) else 0.0
    cf = community_file()
    cm = os.path.getmtime(cf) if os.path.exists(cf) else 0.0
    hit = _CACHE.get(v)
    if hit and hit[0] == (mt, cm):
        return hit[1]
    g = None
    st, meta = load_stats(v)
    com = None if "|tuned" in v else load_community().get(str(model))
    if meta.get("active"):
        g = grid(st, com)
    elif meta.get("tests", 0) < MIN_TEST and com is not None and float(com["n"].sum()) > 2e6:
        g = grid(_blank(), com, 1.0)                        # not enough own lessons yet: everyone's lessons
    _CACHE[v] = ((mt, cm), g)
    return g


def correct_torch(model, L, ab):
    g = correction(model)
    if g is None:
        return ab
    import torch
    key = ("t", variant(model), str(ab.device))
    gt = _CACHE.get(key)
    if gt is None or gt[0] is not g:
        gt = (g, torch.from_numpy(np.moveaxis(g, -1, 0).copy())[None].to(ab.device))
        _CACHE[key] = gt
    return apply_torch(L, ab, gt[1])


# ------------------------------------------------------------------ learning
def lessons():
    """(train, test) lesson pictures - the same as the 🌙 fine-tuning (approved film frames, kept repairs)."""
    from . import finetune as FT
    return FT.split(sorted(FT.pictures()))


def _read(path):
    import cv2
    im = cv2.imread(path, cv2.IMREAD_COLOR)
    if im is None:
        return None
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)


def _lab_small(rgb):
    import cv2
    from .colorspace import rgb_to_lab
    sm = cv2.resize(rgb, (STAT, STAT), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    lab = rgb_to_lab(np.moveaxis(sm, -1, 0))
    return lab[0], lab[1:]


def default_runner(model, log=print):
    """-> run(list of RGB pictures) -> list of ab (2,STAT,STAT): the engine's own colours, uncorrected."""
    import torch
    import torch.nn.functional as F
    from .colorize import ColorSettings, Colorizer
    from .colorspace import gray_rgb_from_L, rgb_to_lab
    col = Colorizer(ColorSettings(model=model), log=lambda *a: None)
    col._tutor_off = True                                  # (learn from what the engine itself makes)
    S = int(getattr(col, "size", 512) or 512)

    @torch.inference_mode()
    def run(pics):
        x = torch.stack([torch.from_numpy(p).permute(2, 0, 1).float() / 255.0 for p in pics]).to(col.device)
        L = rgb_to_lab(F.interpolate(x, size=(S, S), mode="area"))[:, :1]
        ab = col._predict_ab(gray_rgb_from_L(L)).float()
        ab = F.interpolate(ab, size=(STAT, STAT), mode="area")
        return [a.cpu().numpy() for a in ab]
    run.close = lambda: (col.close() if hasattr(col, "close") else None)
    return run


def evaluate(model, run, test, g):
    """(error before, error after, colourfulness after / before) on the test lessons."""
    eb = ea = cb = ca = 0.0
    n = 0
    for i in range(0, len(test), BATCH):
        pics = [p for p in (_read(t) for t in test[i:i + BATCH]) if p is not None]
        if not pics:
            continue
        outs = run(pics)
        for rgb, ab_e in zip(pics, outs):
            L, ab_t = _lab_small(rgb)
            ab_c = apply_np(L, ab_e, g)
            eb += float(np.hypot(*(ab_e - ab_t)).mean())
            ea += float(np.hypot(*(ab_c - ab_t)).mean())
            cb += float(np.hypot(*ab_e).mean())
            ca += float(np.hypot(*ab_c).mean())
            n += 1
    if not n:
        return 0.0, 0.0, 1.0
    return eb / n, ea / n, (ca / max(cb, 1e-6))


def pending(models=None):
    """Engines with new lessons they haven't learned yet -> {engine: number of new lessons}."""
    try:
        train, _ = lessons()
    except Exception:       # noqa
        return {}
    names = {os.path.basename(p) for p in train}
    out = {}
    for m in models or engines():
        _, meta = load_stats(variant(m))
        new = len(names - set(meta.get("seen") or []))
        if new:
            out[m] = new
    return out


def learn(models=None, log=print, progress=None, stop=None, busy=None, make_runner=None):
    """🎓 Teach every engine the new lessons, re-check it on the test lessons, switch its correction on or off.
    Can stop any time (stop / busy) - what was learned is kept and it carries on next time. -> {engine: result}"""
    if not _LOCK.acquire(blocking=False):
        return {}
    results = {}
    try:
        train, test = lessons()
        if not train:
            return {}
        todo = pending(models)
        for k, m in enumerate(todo):
            if (stop is not None and stop.is_set()) or (busy and busy()):
                log("🎓 Colour tutor paused (the PC is busy) - it carries on later.")
                break
            v = variant(m)
            st, meta = load_stats(v)
            seen = set(meta.get("seen") or [])
            new = [p for p in train if os.path.basename(p) not in seen]
            try:
                run = (make_runner or default_runner)(m, log)
            except Exception as e:      # noqa  (an engine that doesn't load here is skipped)
                log(f"🎓 {m}: not taught ({type(e).__name__})")
                continue
            try:
                done = 0
                for i in range(0, len(new), BATCH):
                    if (stop is not None and stop.is_set()) or (busy and busy()):
                        break
                    part = new[i:i + BATCH]
                    pics, names = [], []
                    for p in part:
                        rgb = _read(p)
                        if rgb is not None:
                            pics.append(rgb)
                            names.append(os.path.basename(p))
                    if pics:
                        for rgb, ab_e in zip(pics, run(pics)):
                            L, ab_t = _lab_small(rgb)
                            add_pair(st, L, ab_e, ab_t)
                    seen.update(os.path.basename(p) for p in part)
                    done += len(part)
                    if progress:
                        progress(stage=f"🎓 Teaching {m}", fraction=(k + done / max(1, len(new))) / len(todo))
                meta.update(model=v, seen=sorted(seen), lessons=int(meta.get("lessons", 0)) + done,
                            when=time.strftime("%Y-%m-%d %H:%M"))
                # 🛡 the check: closer to the approved colours on lessons it never learned from, and not paler
                com = None if "|tuned" in v else load_community().get(str(m))
                g = grid(st, com)
                if len(test) >= 1:
                    eb, ea, pale = evaluate(m, run, test, g)
                    gain = (eb - ea) / max(eb, 1e-6)
                    meta.update(tests=len(test), err_before=round(eb, 3), err_after=round(ea, 3),
                                gain=round(gain, 4), paler=round(1 - pale, 4))
                    meta["active"] = bool(len(test) >= MIN_TEST and gain >= MIN_GAIN and 1 - pale <= MAX_PALER)
                save_stats(v, st, meta)
                results[m] = dict(meta)
                if meta.get("active"):
                    log(f"🎓 {m}: learned from {meta['lessons']} lesson(s) - its colours are now "
                        f"{meta['gain']:.0%} closer to the approved colours (checked on {meta['tests']} test "
                        "pictures). Used every time it colours, also inside Claude Colorizer AI.")
                else:
                    log(f"🎓 {m}: learned from {meta['lessons']} lesson(s); not switched on yet (" +
                        (f"only {meta.get('tests', 0)} test pictures so far" if meta.get("tests", 0) < MIN_TEST
                         else f"{meta.get('gain', 0):.0%} closer - not enough") + ").")
            finally:
                try:
                    getattr(run, "close", lambda: None)()
                except Exception:       # noqa
                    pass
                try:
                    import torch
                    torch.cuda.empty_cache()
                except Exception:       # noqa
                    pass
    finally:
        _LOCK.release()
    return results


def summary():
    """Plain words for the window: each engine, its lessons and whether its correction is used."""
    rows = []
    for m in engines():
        _, meta = load_stats(variant(m))
        if not meta.get("lessons"):
            rows.append((m, "no lessons yet"))
        elif meta.get("active"):
            rows.append((m, f"✓ taught - {meta['lessons']} lessons, colours {meta.get('gain', 0):.0%} closer to "
                            "the approved ones"))
        else:
            rows.append((m, f"learning - {meta['lessons']} lessons (switched on when it is clearly better)"))
    return rows


def forget(model=None):
    for m in ([model] if model else engines()):
        try:
            os.remove(_path(variant(m)))
        except OSError:
            pass
    _CACHE.clear()


# ------------------------------------------------------------------ 🤝 shared learning (numbers only)
def share_tables():
    """{engine: table} of the engines as everyone has them (not the personally fine-tuned DDColor Tiny)."""
    out = {}
    for m in engines():
        st, meta = load_stats(str(m))               # (the plain engine's table - never the fine-tuned one's)
        if meta.get("lessons"):
            out[str(m)] = st
    return out
