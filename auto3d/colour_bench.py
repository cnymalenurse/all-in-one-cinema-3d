# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""📊 Colour benchmark for 🤖 Claude Colorizer AI - measures how close the colours are to the REAL colours, and
tunes Claude Colorizer AI from it.

How it works:
  1. Real colour photos are collected: the downloaded / imported photos in the People and Objects folders and the
     real reference photos of the 🌐 reality check (AI photos are NOT used - their colours are not "true").
  2. Each photo is made black & white and colorized by every colour model in Claude Colorizer AI and by Claude
     Colorizer AI itself (all models combined + what it learned from the example photos + face-aware skin).
  3. The result is compared with the real colours, pixel by pixel: colour error ΔE (CIELab a/b distance - 0 is
     perfect, under ~10 is hard to tell apart, 25+ is clearly wrong), plus how often it is clearly wrong (ΔE > 25)
     and whether the colour strength is right.
  4. Tuning: how much Claude Colorizer AI trusts each colour model, and how strongly it uses the learned example
     colours, are searched so that the colour error on these photos is as small as possible. The best settings are
     saved (models/colorize/claude_tuning.json) and used from then on; the results are shown and kept.
The benchmark changes nothing in your videos and can be run again at any time (e.g. after adding photos)."""
import json
import os
import time

import numpy as np

from .config import FOLDERS

TUNING_FILE = os.path.join(FOLDERS["models"], "colorize", "claude_tuning.json")
MAX_PHOTOS = 60
TUNE_SIZE = 192                     # tuning compares at this size (fast; colour errors are smooth)
PRIOR_CHOICES = (0.2, 0.45, 0.7)
CALM_CHOICES = (0.0, 0.1, 0.2, 0.35)
EDGE_CHOICES = (0.0, 1 / 256, 1 / 128, 1 / 64)
LIMIT_CHOICES = (0.0, 1.0, 1.3, 1.7)
SEGW_CHOICES = (0.0, 0.25, 0.5, 0.8)
DEFAULTS = dict(prior=0.45, calm=0.2, edge=1 / 128, limit=1.0, segw=0.5)
TRUST_STEPS = (0.1, 0.33, 0.6, 1.6, 3.0, 8.0)


# ------------------------------------------------------------------ photos
def real_photos(limit=MAX_PHOTOS):
    """Real colour photos to test with (never AI photos), spread over people and objects."""
    from .claude_color import ANIMALS_DIR, IMG_EXT, OBJECTS_DIR, PEOPLE_DIR, PLACES_DIR
    from .reality_check import REF_DIR
    groups = []
    for d in (PEOPLE_DIR, OBJECTS_DIR, PLACES_DIR, ANIMALS_DIR):
        if os.path.isdir(d):
            groups.append([os.path.join(d, f) for f in sorted(os.listdir(d))
                           if f.lower().endswith(IMG_EXT) and not f.lower().startswith("ai_")])
    ref = []
    if os.path.isdir(REF_DIR):
        for root, _, files in os.walk(REF_DIR):
            ref += [os.path.join(root, f) for f in sorted(files) if f.lower().endswith(IMG_EXT)]
    groups.append(ref)
    out, i = [], 0
    while len(out) < limit and any(i < len(g) for g in groups):     # take from each group in turn
        for g in groups:
            if i < len(g) and len(out) < limit:
                out.append(g[i])
        i += 1
    return out


def load(path, size):
    """-> (rgb float (H,W,3) 0..1, Lab (3,H,W)) at size x size (the models work square)."""
    from PIL import Image
    from .colorspace import rgb_to_lab
    with Image.open(path) as im:
        im = im.convert("RGB").resize((size, size), Image.BICUBIC)
        rgb = np.asarray(im, np.float32) / 255.0
    lab = rgb_to_lab(np.ascontiguousarray(rgb.transpose(2, 0, 1))[None])[0]
    return rgb, lab


# ------------------------------------------------------------------ 🎞 old-film look for the test photos
AGED_SHARE = 0.5          # every second test photo is made to look like an old black & white film frame


def old_film(L, seed=0):
    """A sharp modern photo's brightness made to look like a frame of an old black & white film - film grain,
    slight softness, faded or harsh contrast, lifted blacks, darker corners - so the benchmark tests the colour
    models on pictures like the ones they really get. L (H,W) 0..100 -> L (H,W) 0..100."""
    import cv2
    rng = np.random.default_rng(seed)
    L = np.asarray(L, np.float32) / 100.0
    h, w = L.shape
    sig = float(rng.uniform(0.5, 1.3)) * max(h, w) / 256.0      # softness of old lenses / film copies
    L = cv2.GaussianBlur(L, (0, 0), sig)
    g = float(rng.uniform(0.8, 1.25))                            # faded (flat) or harsh (contrasty) copies
    L = np.clip(0.5 + (L - 0.5) * g, 0, 1)
    L = float(rng.uniform(0.0, 0.07)) + L * (1 - float(rng.uniform(0.0, 0.07)))   # lifted blacks, dull whites
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r2 = ((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2
    L = L * (1 - float(rng.uniform(0.05, 0.18)) * np.clip(r2 - 0.3, 0, 1))  # darker corners
    grain = rng.normal(0, float(rng.uniform(0.015, 0.04)), (h, w)).astype(np.float32)
    grain = cv2.GaussianBlur(grain, (0, 0), 0.6) * 1.6           # film grain is a little clumpy
    L = L + grain * (0.6 + 0.8 * L * (1 - L) * 4) / 1.4
    n = int(rng.integers(0, 6))                                  # a few dust specks
    for _ in range(n):
        cv2.circle(L, (int(rng.integers(0, w)), int(rng.integers(0, h))), int(rng.integers(1, 3)),
                   float(rng.choice([0.05, 0.95])), -1)
    return (np.clip(L, 0, 1) * 100.0).astype(np.float32)


def _is_aged(name, index, share=AGED_SHARE):
    if share <= 0:
        return False
    if share >= 1:
        return True
    return index % int(round(1 / share)) == 1


# ------------------------------------------------------------------ scoring
def score(ab, true_ab, L=None):
    """Colour error of a colorized picture against the real one -> dict(de, wrong, strength)."""
    ab, true_ab = np.asarray(ab, np.float32), np.asarray(true_ab, np.float32)
    de = np.hypot(ab[0] - true_ab[0], ab[1] - true_ab[1])
    c, ct = np.hypot(ab[0], ab[1]), np.hypot(true_ab[0], true_ab[1])
    m = np.ones_like(de, bool) if L is None else (L > 5) & (L < 97)       # ignore pure black / white
    return dict(de=float(de[m].mean()), wrong=float((de[m] > 25).mean()),
                strength=float(c[m].mean() / max(ct[m].mean(), 1e-3)))


def _mean(rows, key):
    return float(np.mean([r[key] for r in rows])) if rows else 0.0


def _resize_ab(ab, size):
    import cv2
    return np.stack([cv2.resize(np.ascontiguousarray(c), (size, size), interpolation=cv2.INTER_AREA) for c in ab])


# ------------------------------------------------------------------ running
def collect(images, members, size, log=print, progress=None, stop=None, segmenter=None, aged=AGED_SHARE):
    """Colorize every photo with every model once. members: [(name, fn(gray (1,3,S,S) float 0..1) -> ab
    (1,2,S,S) numpy)] -> list of cases dict(name, L, true, ab (K,2,S,S), face). 🎞 aged = share of the photos
    first made to look like old film frames (the colours are still compared with the real photo's)."""
    cases = []
    for n, path in enumerate(images, 1):
        if stop is not None and stop.is_set():
            break
        try:
            rgb, lab = load(path, size)
        except Exception as e:      # noqa
            log(f"  {os.path.basename(path)}: skipped ({type(e).__name__})")
            continue
        L = lab[0]
        old = _is_aged(os.path.basename(path), n, aged)
        if old:
            import zlib
            L = old_film(L, zlib.crc32(os.path.basename(path).encode()))
        g = np.repeat((L / 100.0)[None, None], 3, 1).astype(np.float32)
        abs_ = []
        for name, fn in members:
            abs_.append(np.asarray(fn(g), np.float32)[0])
        gray = (np.clip(L / 100.0, 0, 1) * 255).astype(np.uint8)
        gm = None
        if segmenter is not None:                         # 🧩 what things are in this photo
            try:
                gm = segmenter.groups(gray, size)
            except Exception:      # noqa
                gm = None
        cases.append(dict(name=os.path.basename(path), L=L, true=lab[1:], ab=np.stack(abs_), gray=gray, seg=gm,
                          aged=old))
        if progress:
            progress(n, len(images), "colorizing the test photos")
    return cases


def evaluate(cases, trust, fuse_fn, learned=None, faces=None, prior=0.45, size=None, calm=0.2, edge=1 / 128,
             limit=1.0, segw=0.5):
    """Claude Colorizer AI's colour error on the cases with these settings -> (summary, per-photo rows)."""
    from .claude_color import face_mask
    rows = []
    for c in cases:
        L, ab, true, gm = c["L"], c["ab"], c["true"], c.get("seg")
        if size and size < L.shape[0]:
            import cv2
            L = cv2.resize(L, (size, size), interpolation=cv2.INTER_AREA)
            ab = np.stack([_resize_ab(a, size) for a in ab])
            true = _resize_ab(true, size)
            if gm is not None:
                gm = cv2.resize(gm, (size, size), interpolation=cv2.INTER_NEAREST)
        fm = None
        if faces is not None:
            key = ("faces", L.shape[0])
            if key not in c:
                lms = faces.find(c["gray"])
                sc = L.shape[0] / c["gray"].shape[0]
                c[key] = face_mask(lms, L.shape[0], L.shape[1], sc, sc) if lms else None
            fm = c[key]
        f, _ = fuse_fn(ab, trust, L, learned, fm, prior=prior, calm=calm, edge=edge, limit=limit, seg=gm, segw=segw)
        r = score(f, true, L)
        r["photo"] = c["name"]
        r["aged"] = bool(c.get("aged"))
        rows.append(r)
    return dict(de=_mean(rows, "de"), wrong=_mean(rows, "wrong"), strength=_mean(rows, "strength")), rows


def tune(cases, names, trust0, fuse_fn, learned=None, faces=None, log=print, stop=None):
    """Search the trust of each model and the combining settings (learned colours, calming, edge filter, colour
    limit) for the smallest colour error. -> (trust, settings dict, error before, error after)."""
    t = np.asarray(trust0, np.float32).copy()
    st = dict(DEFAULTS)

    def err(t_, st_):
        return evaluate(cases, t_, fuse_fn, learned, faces, st_["prior"], TUNE_SIZE, st_["calm"], st_["edge"],
                        st_["limit"], st_["segw"])[0]["de"]
    best = start = err(t, st)
    choices = dict(prior=PRIOR_CHOICES, calm=CALM_CHOICES, edge=EDGE_CHOICES, limit=LIMIT_CHOICES)
    if any(c.get("seg") is not None for c in cases) and learned is not None and learned.grp[..., 3].sum() > 0:
        choices["segw"] = SEGW_CHOICES
    for rnd in range(3):                                     # coordinate search
        changed = False
        for k in range(len(t)):
            for f in TRUST_STEPS:
                if stop is not None and stop.is_set():
                    return t, st, start, best
                t2 = t.copy()
                t2[k] = float(np.clip(t2[k] * f, 0.005, 20.0))
                e = err(t2, st)
                if e < best - 1e-4:
                    best, t, changed = e, t2, True
        for key, vals in choices.items():
            for v in vals:
                st2 = dict(st, **{key: v})
                e = err(t, st2)
                if e < best - 1e-4:
                    best, st, changed = e, st2, True
        if not changed:
            break
    t = t / max(float(t.max()), 1e-6) * 1.2                 # same scale as before (the best model: 1.2)
    log(f"  Tuning: colour error {start:.2f} -> {best:.2f}")
    return t, st, start, best


def benchmark(cases, names, trust, fuse_fn, learned=None, faces=None, log=print, stop=None, do_tune=True):
    """-> results dict (per model, Claude before/after tuning, tuned settings)."""
    res = {"photos": len(cases), "models": {}, "date": time.strftime("%Y-%m-%d %H:%M")}
    for k, name in enumerate(names):
        rows = [score(c["ab"][k], c["true"], c["L"]) for c in cases]
        res["models"][name] = dict(de=_mean(rows, "de"), wrong=_mean(rows, "wrong"), strength=_mean(rows, "strength"))
    before, rows = evaluate(cases, trust, fuse_fn, learned, faces, 0.45)
    res["claude_before"] = before
    res.update(DEFAULTS, trust={n: float(x) for n, x in zip(names, trust)}, claude_after=before)
    if do_tune and cases:
        t, st, _, _ = tune(cases, names, trust, fuse_fn, learned, faces, log, stop)
        after, rows2 = evaluate(cases, t, fuse_fn, learned, faces, st["prior"], None, st["calm"], st["edge"],
                                st["limit"], st["segw"])
        if after["de"] <= before["de"]:           # (otherwise: tuning did not help at full size - keep the old)
            res.update(st, trust={n: float(x) for n, x in zip(names, t)}, claude_after=after)
            rows = rows2
    res["worst"] = sorted(rows, key=lambda r: -r["de"])[:5]
    res["hard"] = [r["photo"] for r in sorted(rows, key=lambda r: -r["de"])[:max(5, len(rows) // 4)]]   # 🌙
    old = [r for r in rows if r.get("aged")]
    if old and len(old) < len(rows):                 # 🎞 how well old-film-looking photos are coloured
        res["aged_de"] = _mean(old, "de")
        res["clean_de"] = _mean([r for r in rows if not r.get("aged")], "de")
    return res


# ------------------------------------------------------------------ saved tuning
def save(res, path=None):
    path = path or TUNING_FILE
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    os.replace(path + ".tmp", path)


def tuned(path=None):
    """The saved tuning: (trust per model name or None, prior, calm, edge, limit, segw)."""
    d = DEFAULTS
    try:
        with open(path or TUNING_FILE, encoding="utf-8") as f:
            d = dict(DEFAULTS, **json.load(f))
        trust = d.get("trust") or None
    except (OSError, ValueError):
        trust = None
    return trust, float(d["prior"]), float(d["calm"]), float(d["edge"]), float(d["limit"]), float(d["segw"])


def report(res):
    """Plain-English text of the results."""
    lines = [f"📊 Colour benchmark - {res['photos']} real colour photo(s), {res.get('date', '')}",
             "Colour error ΔE (lower is better: under 10 = hard to tell from the real colours, 25+ = clearly wrong)",
             ""]
    for name, r in sorted(res["models"].items(), key=lambda x: x[1]["de"]):
        lines.append(f"  {r['de']:6.2f}   {r['wrong']:5.1%} clearly wrong   colour strength {r['strength']:.0%}   {name}")
    b = res.get("claude_before")
    a = res.get("claude_after")
    if b:
        lines += ["", f"  {b['de']:6.2f}   {b['wrong']:5.1%} clearly wrong   colour strength {b['strength']:.0%}   "
                      "🤖 Claude Colorizer AI (before tuning)"]
    if a:
        better = (b["de"] - a["de"]) / max(b["de"], 1e-6) if b else 0
        lines.append(f"  {a['de']:6.2f}   {a['wrong']:5.1%} clearly wrong   colour strength {a['strength']:.0%}   "
                     f"🤖 Claude Colorizer AI (tuned){f' - {better:.0%} better' if better > 0.001 else ''}")
        lines += ["", "Tuned settings (used from now on):"]
        for n, t in res.get("trust", {}).items():
            lines.append(f"  trust {t:4.2f}  {n}")
        lines.append(f"  learned example colours: {res.get('prior', 0.45):.0%}")
        lines.append(f"  calming of unsure colours: {res.get('calm', 0.2):.0%}")
        e = res.get("edge", 1 / 128)
        lines.append("  colour-follows-edges filter: " + ("off" if not e else f"{e * 512:.0f} px at 512 px"))
        lm = res.get("limit", 1.0)
        lines.append("  real-photo colour limit: " + ("off" if not lm else f"x{lm:.1f}"))
        lines.append(f"  🧩 real colours of each kind of thing: {res.get('segw', 0.5):.0%}")
    if "aged_de" in res:
        lines += ["", f"🎞 Photos made to look like old film frames: ΔE {res['aged_de']:.2f}   "
                      f"(sharp modern photos: ΔE {res['clean_de']:.2f})"]
    if res.get("worst"):
        lines += ["", "Hardest photos: " + ", ".join(f"{w['photo']} ({w['de']:.0f})" for w in res["worst"])]
    return "\n".join(lines)


def run(log=print, progress=None, stop=None, images=None, size=256):
    """The whole benchmark with the installed colour models (needs the graphics card)."""
    from . import colorize as cz
    from .claude_color import NAME, fuse
    images = images if images is not None else real_photos()
    if len(images) < 5:
        raise RuntimeError("the benchmark needs at least 5 real colour photos - press ⬇ Download examples or "
                           "📥 Import photos in the Example photos window first")
    cz.release_gpu()
    c = cz.Colorizer(cz.ColorSettings(model=NAME, force_gray=True), log=log)
    ens = c.ensemble
    import torch

    def member_fn(m):
        def fn(g):
            with torch.inference_mode():
                x = torch.from_numpy(g).to(c.device)
                if m.size != size:
                    x = torch.nn.functional.interpolate(x, size=(m.size, m.size), mode="bilinear",
                                                        align_corners=False)
                ab = m._predict_ab(x).float()
                if ab.shape[-1] != size:
                    ab = torch.nn.functional.interpolate(ab, size=(size, size), mode="bilinear", align_corners=False)
                return ab.cpu().numpy()
        return fn
    names = [getattr(getattr(m, "s", None), "model", f"model {k + 1}") for k, (m, _) in enumerate(ens.members)]
    members = [(n, member_fn(m)) for n, (m, _) in zip(names, ens.members)]
    log(f"📊 Benchmark: {len(images)} real colour photo(s), {len(members)} colour model(s)…")
    cases = collect(images, members, size, log, progress, stop, getattr(ens, "seg", None))
    try:
        ens.close()
    except Exception:
        pass
    del c
    cz.release_gpu()
    res = benchmark(cases, names, ens.trust, fuse, ens.learned, ens.faces, log, stop)
    save(res)
    log(report(res))
    return res
