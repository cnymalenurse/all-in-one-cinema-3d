# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""🔭 Model scout (version 1.3.3) - finds NEW free colour and depth AI models on the internet (Hugging Face) and only
adopts one that is MEASURED to be better than what the program uses now.

What is looked at (safety first):
  • only models with a free licence, used by many people (downloads), not gated, and loadable WITHOUT running
    their own code (no "custom code" - the program never runs code that comes with a model);
  • depth models: standard Transformers depth models (safetensors files);
  • colour models: ONNX files, tried in the input formats the program already knows (DDColor, DeOldify).
How "better" is decided (on THIS PC, in a trial folder - nothing changes before it passed):
  • 🎨 colour: real colour photos are made black & white and coloured again by the new model and by each
    model you have - the new one must come CLOSER TO THE REAL COLOURS (lower colour error, ΔE) than your best one by
    at least 3 %, and keep at least 60 % of the real colour strength (a washed-out model can't win);
  • 🧊 depth: there is no "true depth" for the test pictures, so the new model must be clearly SHARPER where things
    meet (depth edges on the picture's edges, at least 5 % better than your best), AGREE with the depth models you
    have about what is near and far, and be at most 2x slower.
Adopted models are added to the menus (🔭 in front of the name); a colour model that won also joins 🤖 Claude
Colorizer AI (the colour benchmark then sets how much it is trusted). Everything is reversible: ✕ Remove."""
import json
import os
import re
import shutil
import time

import numpy as np

from .config import FOLDERS

FREE_LICENCES = {"apache-2.0", "mit", "bsd-2-clause", "bsd-3-clause", "cc-by-4.0", "cc0-1.0", "cc-by-sa-4.0",
                 "openrail", "cc-by-nc-4.0", "cc-by-nc-sa-4.0", "unlicense"}
MIN_DOWNLOADS = {"depth": 2000, "colour": 300}
COLOUR_GAIN, COLOUR_STRENGTH = 0.97, 0.60
DEPTH_EDGE_GAIN, DEPTH_AGREE_DROP, DEPTH_SLOWER = 1.05, 0.03, 2.0
MAX_GB = {"depth": 2.5, "colour": 1.5}


def _file():
    return os.path.join(FOLDERS["settings"], "scouted_models.json")


def state():
    try:
        with open(_file(), encoding="utf-8") as f:
            d = json.load(f)
        return d if isinstance(d, dict) else {}
    except Exception:       # noqa
        return {}


def save_state(d):
    os.makedirs(os.path.dirname(_file()), exist_ok=True)
    with open(_file() + ".tmp", "w", encoding="utf-8") as f:
        json.dump(d, f, indent=1)
    os.replace(_file() + ".tmp", _file())


def trial_dir():
    return os.path.join(FOLDERS["temp"], "model_scout")


# ------------------------------------------------------------------ finding
def _licence(m):
    for t in m.get("tags") or []:
        if t.startswith("license:"):
            return t.split(":", 1)[1].lower()
    return (m.get("cardData") or {}).get("license", "").lower() if isinstance(m.get("cardData"), dict) else ""


def _size_gb(m, pick):
    s = sum(int(x.get("size") or 0) for x in m.get("siblings") or [] if pick(x.get("rfilename", "")))
    return s / 1e9


def _usable(m, kind, known):
    rid = m.get("id") or m.get("modelId") or ""
    tags = set(m.get("tags") or [])
    return (rid and rid not in known and not m.get("gated") and not m.get("private") and not m.get("disabled")
            and "custom_code" not in tags and _licence(m) in FREE_LICENCES
            and int(m.get("downloads") or 0) >= MIN_DOWNLOADS[kind])


def search(fetch=None, log=print):
    """-> [candidate dict] - new depth and colour models worth trying (nothing downloaded yet)."""
    from .config import MODEL_INFO
    from .updater import fetch_json
    from .colorize import COLOR_MODELS
    fetch = fetch or fetch_json
    st = state()
    known = {v.get("repo") for v in MODEL_INFO.values()} | {v.get("repo") for v in COLOR_MODELS.values()} | \
        set(st.get("tried", {}))
    out = []
    try:
        res = fetch("https://huggingface.co/api/models?pipeline_tag=depth-estimation&library=transformers"
                    "&sort=downloads&direction=-1&limit=60&full=true")
        for m in res:
            files = [x.get("rfilename", "") for x in m.get("siblings") or []]
            if _usable(m, "depth", known) and "config.json" in files and any(f.endswith(".safetensors") for f in files):
                gb = _size_gb(m, lambda f: f.endswith(".safetensors"))
                if gb <= MAX_GB["depth"]:
                    out.append(dict(kind="depth", repo=m["id"], licence=_licence(m), downloads=int(m["downloads"]),
                                    size_gb=round(gb, 2)))
    except Exception as e:      # noqa
        log(f"🔭 depth models could not be searched ({type(e).__name__})")
    for q in ("colorization", "colorize"):
        try:
            res = fetch(f"https://huggingface.co/api/models?search={q}&sort=downloads&direction=-1&limit=60&full=true")
        except Exception as e:      # noqa
            log(f"🔭 colour models could not be searched ({type(e).__name__})")
            continue
        for m in res:
            onnx = [x for x in m.get("siblings") or [] if x.get("rfilename", "").endswith(".onnx")
                    and re.search(r"colo", x.get("rfilename", ""), re.I)]
            if _usable(m, "colour", known) and onnx and m["id"] not in {c["repo"] for c in out}:
                f = max(onnx, key=lambda x: int(x.get("size") or 0))
                gb = int(f.get("size") or 0) / 1e9
                if 0.005 < gb <= MAX_GB["colour"] or not f.get("size"):
                    out.append(dict(kind="colour", repo=m["id"], file=f["rfilename"], licence=_licence(m),
                                    downloads=int(m["downloads"]), size_gb=round(gb, 2)))
    log(f"🔭 {len(out)} new model(s) worth trying.")
    return out


# ------------------------------------------------------------------ measuring
def _spearman(a, b):
    ra = np.argsort(np.argsort(a.ravel())).astype(np.float64)
    rb = np.argsort(np.argsort(b.ravel())).astype(np.float64)
    c = np.corrcoef(ra, rb)[0, 1]
    return float(c) if np.isfinite(c) else 0.0


def edge_score(depth, gray):
    """How well the depth's edges sit on the picture's edges (0..1) - sharper, better-placed depth scores higher."""
    import cv2
    d = cv2.resize(depth.astype(np.float32), (gray.shape[1], gray.shape[0]))
    d = (d - d.min()) / max(float(d.max() - d.min()), 1e-6)
    gd = np.hypot(cv2.Sobel(d, cv2.CV_32F, 1, 0), cv2.Sobel(d, cv2.CV_32F, 0, 1))
    g = gray.astype(np.float32) / 255.0
    gi = np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
    strong = gi > np.percentile(gi, 90)
    return float(gd[strong].mean() / max(float(gd.mean()), 1e-6)) / 10.0


def test_pictures(n=8):
    """Real photos from the program's example folders (+ the built-in test picture)."""
    from PIL import Image
    out = []
    try:
        from .colour_bench import real_photos
        for p in real_photos()[:n]:
            try:
                out.append(Image.open(p).convert("RGB").resize((512, 384)))
            except Exception:       # noqa
                pass
    except Exception:       # noqa
        pass
    from .updater import test_picture
    out.append(test_picture())
    return out


def judge_depth(cand_fn, current_fns, pictures, timer=time.time):
    """cand_fn / current_fns {name: fn(img) -> depth}. -> (ok, why, numbers)"""
    import cv2
    t0 = timer()
    try:
        cand = [np.asarray(cand_fn(p), np.float32) for p in pictures]
    except Exception as e:      # noqa
        return False, f"doesn't run on this PC ({type(e).__name__})", {}
    t_c = (timer() - t0) / max(len(pictures), 1)
    if any(not np.isfinite(d).all() or float(d.std()) < 1e-6 for d in cand):
        return False, "makes empty / broken depth pictures", {}
    cur, times = {}, {}
    for n, fn in current_fns.items():
        t0 = timer()
        try:
            cur[n] = [np.asarray(fn(p), np.float32) for p in pictures]
            times[n] = (timer() - t0) / max(len(pictures), 1)
        except Exception:       # noqa
            pass
    if not cur:
        return False, "no installed depth model to compare with", {}
    grays = [cv2.cvtColor(np.asarray(p), cv2.COLOR_RGB2GRAY) for p in pictures]
    e_c = float(np.mean([edge_score(d, g) for d, g in zip(cand, grays)]))
    e_cur = {n: float(np.mean([edge_score(d, g) for d, g in zip(ds, grays)])) for n, ds in cur.items()}
    best = max(e_cur, key=e_cur.get)

    def agree(ds, others):
        vals = []
        for i, d in enumerate(ds):
            o = [cv2.resize(x[i], (d.shape[1], d.shape[0])) for x in others]
            if o:
                vals.append(abs(_spearman(d, np.median(np.stack(o), 0))))
        return float(np.mean(vals)) if vals else 1.0
    a_c = agree(cand, list(cur.values()))
    a_best = agree(cur[best], [v for n, v in cur.items() if n != best]) if len(cur) > 1 else a_c
    sign = np.sign(np.mean([_spearman(c, cur[best][i] if cur[best][i].shape == c.shape else
                                      cv2.resize(cur[best][i], (c.shape[1], c.shape[0])))
                            for i, c in enumerate(cand)]))
    nums = dict(edge=round(e_c, 4), edge_best=round(e_cur[best], 4), best=best, agree=round(a_c, 3),
                agree_best=round(a_best, 3), sec=round(t_c, 3), sec_best=round(times.get(best, t_c), 3),
                same_way=bool(sign >= 0))
    if a_c < 0.6:
        return False, f"disagrees with your depth models about what is near and far ({a_c:.2f})", nums
    if a_c < a_best - DEPTH_AGREE_DROP:
        return False, f"less reliable than {best} ({a_c:.2f} vs {a_best:.2f})", nums
    if t_c > DEPTH_SLOWER * max(times.get(best, t_c), 1e-3):
        return False, f"too slow ({t_c:.2f} s vs {times.get(best, t_c):.2f} s a picture)", nums
    if e_c < e_cur[best] * DEPTH_EDGE_GAIN:
        return False, f"not sharper than {best} ({e_c:.3f} vs {e_cur[best]:.3f})", nums
    return True, (f"{(e_c / e_cur[best] - 1):.0%} sharper depth edges than {best}, agrees with your models "
                  f"({a_c:.2f}), {t_c:.2f} s a picture"), nums


def colour_error(ab, true_ab):
    """(mean colour error ΔE_ab, colour strength compared with the real photo)."""
    de = float(np.mean(np.hypot(ab[0] - true_ab[0], ab[1] - true_ab[1])))
    strength = float(np.mean(np.hypot(ab[0], ab[1])) / max(float(np.mean(np.hypot(true_ab[0], true_ab[1]))), 1e-6))
    return de, strength


def judge_colour(cand_fn, current_fns, cases):
    """cases [(gray (1,3,S,S), true ab (2,S,S))]; fns(gray) -> ab (1,2,S,S). -> (ok, why, numbers)"""
    def score(fn):
        des, sts = [], []
        for g, t in cases:
            ab = np.asarray(fn(g), np.float32)[0]
            de, s = colour_error(ab, t)
            des.append(de)
            sts.append(s)
        return float(np.mean(des)), float(np.mean(sts))
    try:
        de_c, st_c = score(cand_fn)
    except Exception as e:      # noqa
        return False, f"doesn't run in any known format ({type(e).__name__})", {}
    cur = {}
    for n, fn in current_fns.items():
        try:
            cur[n] = score(fn)
        except Exception:       # noqa
            pass
    if not cur:
        return False, "no installed colour model to compare with", {}
    best = min(cur, key=lambda n: cur[n][0])
    nums = dict(de=round(de_c, 2), strength=round(st_c, 2), best=best, de_best=round(cur[best][0], 2))
    if not np.isfinite(de_c):
        return False, "makes broken colours", nums
    if st_c < COLOUR_STRENGTH:
        return False, f"colours too weak ({st_c:.0%} of the real colour strength)", nums
    if de_c > cur[best][0] * COLOUR_GAIN:
        return False, f"not closer to the real colours than {best} (error {de_c:.1f} vs {cur[best][0]:.1f})", nums
    return True, (f"{1 - de_c / cur[best][0]:.0%} closer to the real colours than {best} (error {de_c:.1f} vs "
                  f"{cur[best][0]:.1f}), colour strength {st_c:.0%}"), nums


# ------------------------------------------------------------------ trying (on this PC)
def _installed_depth_fns():
    from .config import MODEL_INFO
    from .updater import _depth_of, local_revision
    fns = {}
    for name, info in MODEL_INFO.items():
        if info.get("repo") and local_revision(info["repo"]) and not info.get("files"):
            fns[name] = (lambda r: (lambda img: _depth_of(r, img)))(info["repo"])
        if len(fns) >= 3:
            break
    return fns


def try_depth(c, log=print, download=None):
    from .updater import _depth_of
    hub = os.path.join(trial_dir(), "hub")
    os.makedirs(hub, exist_ok=True)
    if download is None:
        from huggingface_hub import snapshot_download

        def download():
            from .netguard import wait
            wait("the model scout", log)
            return snapshot_download(c["repo"], cache_dir=hub, allow_patterns=["*.json", "*.txt", "*.safetensors"])
    snap = download()
    c["trial"] = snap
    return judge_depth(lambda img: _depth_of(snap, img), _installed_depth_fns(), test_pictures())


def _colour_cases(size=256, n=12):
    from .colour_bench import load, real_photos
    cases = []
    for p in real_photos()[:n]:
        try:
            _, lab = load(p, size)
        except Exception:       # noqa
            continue
        g = np.repeat((lab[0] / 100.0)[None, None], 3, 1).astype(np.float32)
        cases.append((g, lab[1:]))
    return cases


def _colour_fn(model_name, size=256):
    import torch
    from . import colorize as cz
    c = cz.Colorizer(cz.ColorSettings(model=model_name, force_gray=True), log=lambda m: None)

    def fn(g):
        with torch.inference_mode():
            x = torch.from_numpy(g).to(c.device)
            if c.size != size:
                x = torch.nn.functional.interpolate(x, size=(c.size, c.size), mode="bilinear", align_corners=False)
            ab = c._predict_ab(x).float()
            if ab.shape[-1] != size:
                ab = torch.nn.functional.interpolate(ab, size=(size, size), mode="bilinear", align_corners=False)
            return ab.cpu().numpy()
    return fn


def try_colour(c, log=print, download=None, make_fn=None, current=None, cases=None):
    """The ONNX is tried as DDColor and as DeOldify; the better format is kept."""
    from . import colorize as cz
    from .claude_color import MEMBERS
    d = os.path.join(trial_dir(), re.sub(r"[^\w.-]+", "_", c["repo"]))
    os.makedirs(d, exist_ok=True)
    if download is None:
        from huggingface_hub import hf_hub_download

        def download():
            from .netguard import wait
            wait("the model scout", log)
            return hf_hub_download(c["repo"], c["file"], local_dir=d)
    path = download()
    c["trial"] = path
    make_fn = make_fn or _colour_fn
    cases = cases if cases is not None else _colour_cases()
    if len(cases) < 5:
        return False, "needs at least 5 real colour photos in the example folders", {}
    if current is None:
        current = {}
        for name, *_ in MEMBERS:
            if cz.is_downloaded(name):
                try:
                    current[name] = make_fn(name)
                except Exception:       # noqa
                    pass
    best = (False, "doesn't run in any known format", {})
    for kind, size in (("ddcolor", 512), ("deoldify", 256)):
        tmp = f"🔭 trial {kind}"
        cz.COLOR_MODELS[tmp] = dict(path=path, kind=kind, size=size, size_gb=c.get("size_gb", 0.2), hidden=True,
                                    license=c.get("licence", ""), note="")
        try:
            ok, why, nums = judge_colour(make_fn(tmp), current, cases)
        except Exception as e:      # noqa
            ok, why, nums = False, f"doesn't run as {kind} ({type(e).__name__})", {}
        finally:
            cz.COLOR_MODELS.pop(tmp, None)
        nums["format"], nums["size"] = kind, size
        if ok or (not best[0] and nums.get("de") is not None and
                  (best[2].get("de") is None or nums["de"] < best[2]["de"])):
            best = (ok, why, nums)
        if ok:
            break
    return best


# ------------------------------------------------------------------ adopting (and taking back)
def adopt(c, nums, log=print):
    st = state()
    name = "🔭 " + c["repo"].split("/")[-1].replace("-", " ").replace("_", " ")
    if c["kind"] == "depth":
        from .updater import _repo_dir
        dst = _repo_dir(c["repo"])
        src = os.path.dirname(os.path.dirname(c["trial"]))            # .../models--x--y
        if not os.path.isdir(dst):
            shutil.move(src, dst)
        entry = dict(repo=c["repo"], kind="inverse" if nums.get("same_way", True) else "depth", multiple=14,
                     height=518, size_gb=c.get("size_gb", 0.5), license=c.get("licence", ""), speed="Measured",
                     note="Found by 🔭 Model scout: " + nums.get("why", ""))
    else:
        from .colorize import COLOR_DIR
        os.makedirs(COLOR_DIR, exist_ok=True)
        dst = os.path.join(COLOR_DIR, "scouted_" + os.path.basename(c["trial"]))
        shutil.copy2(c["trial"], dst)
        entry = dict(path=dst, kind=nums.get("format", "ddcolor"), size=nums.get("size", 512),
                     size_gb=c.get("size_gb", 0.2), license=c.get("licence", ""), repo=c["repo"],
                     note="Found by 🔭 Model scout: " + nums.get("why", ""))
    st.setdefault("adopted", {})[name] = dict(kind=c["kind"], entry=entry, when=time.strftime("%Y-%m-%d"))
    save_state(st)
    register()
    log(f"🔭 {name} adopted - " + nums.get("why", "") + ". (✕ Remove in ☰ Tools → 🔭 Model scout takes it back.)")
    return name


def remove(name, log=print):
    st = state()
    a = st.get("adopted", {}).pop(name, None)
    if not a:
        return False
    save_state(st)
    from .config import MODEL_INFO
    from . import colorize as cz
    from . import claude_color as cc
    MODEL_INFO.pop(name, None)
    cz.COLOR_MODELS.pop(name, None)
    cc.MEMBERS[:] = [m for m in cc.MEMBERS if m[0] != name]
    if a["kind"] == "colour" and os.path.exists(a["entry"].get("path", "")):
        os.remove(a["entry"]["path"])
    log(f"🔭 {name} removed - the program is as it was before.")
    return True


def register():
    """At start: the adopted models join the menus (and a winning colour model joins Claude Colorizer AI)."""
    from .config import MODEL_INFO
    from . import colorize as cz
    from . import claude_color as cc
    for name, a in state().get("adopted", {}).items():
        if a["kind"] == "depth":
            MODEL_INFO.setdefault(name, a["entry"])
        else:
            if not os.path.exists(a["entry"].get("path", "")):
                continue
            cz.COLOR_MODELS.setdefault(name, a["entry"])
            if not any(m[0] == name for m in cc.MEMBERS):
                need = 0 if a["entry"].get("size_gb", 0) < 0.4 else 6
                cc.MEMBERS.append((name, 1.0, need, 999))


def scout(log=print, stop=None, busy=None, fetch=None, tryers=None):
    """Search → try each in the trial folder → adopt only the ones that measured better. -> [results]"""
    tryers = tryers or {"depth": try_depth, "colour": try_colour}
    st = state()
    results = []
    for c in search(fetch=fetch, log=log):
        if stop is not None and stop.is_set():
            break
        if busy and busy():
            log("🔭 a job started - the scout stops (it never slows a job down).")
            break
        log(f"🔭 Trying {c['repo']} ({c['kind']}, {c.get('size_gb', '?')} GB, {c['licence']})…")
        try:
            ok, why, nums = tryers[c["kind"]](c, log=log)
        except Exception as e:      # noqa
            ok, why, nums = False, f"{type(e).__name__}: {str(e)[:120]}", {}
        nums["why"] = why
        st = state()
        st.setdefault("tried", {})[c["repo"]] = dict(ok=ok, why=why, kind=c["kind"], when=time.strftime("%Y-%m-%d"))
        save_state(st)
        name = adopt(c, nums, log) if ok else None
        if not ok:
            log(f"   ✕ not adopted: {why}")
        results.append(dict(c, ok=ok, why=why, name=name))
        shutil.rmtree(trial_dir(), ignore_errors=True)
    st = state()
    st["last"] = time.time()
    save_state(st)
    return results


def due(days=30):
    st = state()
    return st.get("auto", True) and time.time() - float(st.get("last", 0)) > days * 86400
