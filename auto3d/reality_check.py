# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""🌐 Reality check for AI photos: compare them with REAL photos from the web and make their colours realistic.

AI image models sometimes give skin a slightly wrong tone (too orange, too pink, too grey), make colours too
loud or too flat, or tint the whole picture. Claude Colorizer AI learns its colours from these photos, so here
each AI photo is checked against real photographs of the same kind and gently corrected:

  1. Real reference photos - for a face photo: freely licensed portraits of the same background and sex
     (e.g. "Nigerian woman portrait"); for clothing: real fashion photos of men / women wearing the SAME colour
     (e.g. "burgundy woman outfit street fashion"), so fabric colours look the way that colour really photographs;
     for everyday objects: real photos of the same object (e.g. "electric kettle photo"); for places and
     landscapes: real photos of the same kind of place (e.g. "alpine lake photo"). They come
     from Openverse and Wikimedia Commons (the same free sources as ⬇ Download examples), a few per kind,
     cached in models/colorize/real_reference with their credits - downloaded once, reused afterwards.
     Without internet the real photos already in the People / Objects folders are used instead.
  2. Measured on both: skin colour per brightness (faces), colour strength, colour cast of the grey parts and
     contrast.
  3. The AI photo is moved toward the real photos - skin tone, colour strength, cast and contrast - within safe
     limits so it never looks processed. GENERATED.csv records what was changed ("reality" column).
Runs automatically after every batch of AI photos; 🌐 Check against real photos runs it for older ones."""
import csv
import os
import re

import numpy as np

from .config import FOLDERS

REF_DIR = os.path.join(FOLDERS["models"], "colorize", "real_reference")
PER_KIND = 5                         # real reference photos per kind (background + sex, or clothing + sex)
MAX_SKIN_SHIFT = 25.0                # most the skin colour is moved (Lab units)
GAIN_LIMITS = (0.78, 1.25)           # colour strength change
CAST_LIMIT = 10.0                    # most of a colour cast that is taken out (Lab units)
BANDS = 8                            # brightness bands for the skin tone
FACE_RE = re.compile(r"(?i)^ai_face_(\d+)\.jpg$")
OUTFIT_RE = re.compile(r"(?i)^ai_outfit_(\d+)\.jpg$")
OBJECT_RE = re.compile(r"(?i)^ai_object_(\d+)\.jpg$")
PLACE_RE = re.compile(r"(?i)^ai_place_(\d+)\.jpg$")
ANIMAL_RE = re.compile(r"(?i)^ai_animal_(\d+)\.jpg$")


# ------------------------------------------------------------------ what kind of real photo to compare with
def kind_of(name):
    """AI photo file name -> (cache key, web search, 'face' / 'outfit') or None."""
    from .ai_examples import face_prompt, outfit_prompt
    m = FACE_RE.match(name)
    if m:
        info = face_prompt(int(m.group(1)) - 1)[2]
        who = "man" if info["sex"] == "m" else "woman"
        return f"face_{_slug(info['group'])}_{who}", f"{info['group']} {who} portrait", "face"
    m = OUTFIT_RE.match(name)
    if m:                                 # real fashion photos in the SAME colour, same sex
        info = outfit_prompt(int(m.group(1)) - 1)[2]
        colour = outfit_colour(info["outfit"])
        return (f"outfit_{_slug(colour)}_{info['sex']}", f"{colour} {info['sex']} outfit street fashion",
                "outfit")
    m = OBJECT_RE.match(name)
    if m:                                 # real photos of the same everyday object
        from .ai_examples import object_base
        base = object_base(int(m.group(1)) - 1)
        return f"object_{_slug(base)}", f"{base} photo", "object"
    m = PLACE_RE.match(name)
    if m:                                 # 🏞 real photos of the same kind of place
        from .ai_examples import place_text
        base = place_text(int(m.group(1)) - 1)[0]
        return f"place_{_slug(base)}", f"{base} photo", "place"
    m = ANIMAL_RE.match(name)
    if m:                                 # 🐾 real photos of the same animal
        from .ai_examples import animal_text
        base = animal_text(int(m.group(1)) - 1)[0]
        return f"animal_{_slug(base)}", f"{base} photo", "animal"
    return None


def outfit_colour(outfit):
    from .ai_examples import COLOURS
    for c in sorted(COLOURS, key=len, reverse=True):       # "light grey" before "grey"
        if c in outfit:
            return c
    return "colourful"


def _slug(s):
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


# ------------------------------------------------------------------ measuring
def _lab(rgb_u8, max_side=384):
    from PIL import Image
    from .colorspace import rgb_to_lab
    im = Image.fromarray(np.asarray(rgb_u8, np.uint8))
    s = max_side / max(im.size)
    if s < 1:
        im = im.resize((max(1, int(im.width * s)), max(1, int(im.height * s))))
    a = np.asarray(im, np.float32) / 255.0
    return rgb_to_lab(np.ascontiguousarray(a.transpose(2, 0, 1))[None])[0]          # (3, H, W)


def broad_skin(a, b):
    """0..1: could be skin - also wrongly tinted AI skin (too orange, too pink, too yellow, too grey)."""
    h = np.degrees(np.arctan2(b, a)) % 360
    C = np.hypot(a, b)
    hs = np.clip(1 - np.abs(h - 50) / 36, 0, 1)
    cs = np.clip((C - 8) / 6, 0, 1) * np.clip((95 - C) / 20, 0, 1)
    return np.clip(hs * 1.6, 0, 1) * cs


def skin_mask(lab, portrait=True):
    """Skin-coloured pixels - in a portrait only in the face area in the middle."""
    L, a, b = lab
    m = (broad_skin(a, b) > 0.4) & (L > 20) & (L < 95)
    if portrait:
        H, W = L.shape
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        m &= ((xx - W * 0.5) / (W * 0.34)) ** 2 + ((yy - H * 0.45) / (H * 0.40)) ** 2 < 1.0
    return m


def measure(rgb_u8, face=True):
    """-> dict: skin (BANDS, 3: a, b, count), chroma median, cast (a, b), contrast (L 2-98 %)."""
    lab = _lab(rgb_u8)
    L, a, b = lab
    C = np.hypot(a, b)
    mid = (L > 15) & (L < 92)
    sk = skin_mask(lab, portrait=face) if face else np.zeros_like(L, bool)
    skin = np.zeros((BANDS, 3), np.float64)
    if sk.sum() > 50:
        bands = np.clip((L[sk] / 100 * BANDS).astype(int), 0, BANDS - 1)
        skin[:, 0] = np.bincount(bands, a[sk], BANDS)
        skin[:, 1] = np.bincount(bands, b[sk], BANDS)
        skin[:, 2] = np.bincount(bands, None, BANDS)
    grey = mid & (C < 13) & ~sk                    # backdrops, walls, white clothes - also when tinted
    cast = (float(np.median(a[grey])), float(np.median(b[grey]))) if grey.mean() > 0.03 else (0.0, 0.0)
    coloured = mid & (C > 13) & ~sk                # clearly coloured things (clothes, plants, cars) - not greys
    chroma = float(np.median(C[coloured])) if coloured.mean() > 0.02 else 0.0
    return dict(skin=skin, chroma=chroma, cast=cast,
                contrast=(float(np.percentile(L, 2)), float(np.percentile(L, 98))))


def combine(measures):
    """Several real photos -> one reference (skin summed per band, the rest as medians)."""
    ms = [m for m in measures if m]
    if not ms:
        return None
    skin = np.sum([m["skin"] for m in ms], 0)
    chroma = [m["chroma"] for m in ms if m["chroma"] > 0]
    return dict(skin=skin, chroma=float(np.median(chroma)) if chroma else 0.0,
                cast=(float(np.median([m["cast"][0] for m in ms])), float(np.median([m["cast"][1] for m in ms]))),
                contrast=(float(np.median([m["contrast"][0] for m in ms])),
                          float(np.median([m["contrast"][1] for m in ms]))),
                n=len(ms))


# ------------------------------------------------------------------ adjusting
def adjust(rgb_u8, ref, face=True, strength=0.7):
    """Move an AI photo's colours toward the real reference. -> (new rgb uint8, plain-English changes list)."""
    from .colorspace import lab_to_rgb, rgb_to_lab
    src = np.asarray(rgb_u8, np.uint8)
    me = measure(src, face)
    lab = rgb_to_lab(np.ascontiguousarray((src.astype(np.float32) / 255.0).transpose(2, 0, 1))[None])[0]
    L, a, b = lab[0].copy(), lab[1].copy(), lab[2].copy()
    changes = []
    # 1. colour cast of the grey parts (walls, backdrop, white clothes) toward the real photos' (about neutral)
    ca = float(np.clip((me["cast"][0] - ref["cast"][0]) * strength, -CAST_LIMIT, CAST_LIMIT))
    cb = float(np.clip((me["cast"][1] - ref["cast"][1]) * strength, -CAST_LIMIT, CAST_LIMIT))
    if abs(ca) + abs(cb) > 0.8:
        a, b = a - ca, b - cb
        changes.append(f"cast {-ca:+.1f}/{-cb:+.1f}")
    # 2. skin tone toward real skin of the same background, brightness by brightness
    if face and me["skin"][:, 2].sum() > 50 and ref["skin"][:, 2].sum() > 50:
        sk = skin_mask(np.stack([L, a, b]))
        cs = np.zeros((BANDS, 3))
        if sk.sum() > 50:
            band_sk = np.clip((L[sk] / 100 * BANDS).astype(int), 0, BANDS - 1)
            cs[:, 0] = np.bincount(band_sk, a[sk], BANDS)
            cs[:, 1] = np.bincount(band_sk, b[sk], BANDS)
            cs[:, 2] = np.bincount(band_sk, None, BANDS)
        rs = ref["skin"]
        ok = (rs[:, 2] > 20) & (cs[:, 2] > 20)
        if ok.any():
            shift = np.zeros((BANDS, 2))
            shift[ok] = rs[ok, :2] / rs[ok, 2:3] - cs[ok, :2] / cs[ok, 2:3]
            if not ok.all():                  # bands without enough skin: the average shift
                shift[~ok] = shift[ok].mean(0)
            shift = np.clip(shift * strength, -MAX_SKIN_SHIFT, MAX_SKIN_SHIFT)
            w = broad_skin(a, b) * _face_area(L.shape)                  # soft: only skin in the face area moves
            band = np.clip((L / 100 * BANDS).astype(int), 0, BANDS - 1)
            a, b = a + w * shift[band, 0], b + w * shift[band, 1]
            if float(np.abs(shift[ok]).mean()) > 0.5:
                changes.append(f"skin tone {np.mean(shift[ok, 0]):+.1f}/{np.mean(shift[ok, 1]):+.1f}")
    # 3. colour strength toward the real photos'
    Cn = np.hypot(a, b)                                  # measured AFTER the cast and skin corrections
    col = (L > 15) & (L < 92) & (Cn > 13) & ~skin_mask(np.stack([L, a, b]), portrait=face)
    now = float(np.median(Cn[col])) if col.mean() > 0.02 else 0.0
    if now > 1 and ref["chroma"] > 1:
        g = float(np.clip((ref["chroma"] / now) ** strength, *GAIN_LIMITS))
        if abs(g - 1) > 0.02:
            a, b = a * g, b * g
            changes.append(f"colour x{g:.2f}")
    # 4. contrast (black and white points) a little toward the real photos'
    lo, hi = me["contrast"]
    rlo, rhi = ref["contrast"]
    if hi - lo > 10 and rhi - rlo > 10:
        k = strength * 0.5
        nlo, nhi = lo + (rlo - lo) * k, hi + (rhi - hi) * k
        if abs(nlo - lo) > 1 or abs(nhi - hi) > 1:
            L = np.clip((L - lo) / (hi - lo) * (nhi - nlo) + nlo, 0, 100)
            changes.append("contrast")
    out = lab_to_rgb(np.stack([L, a, b])[None])[0].transpose(1, 2, 0)
    return np.clip(out * 255 + 0.5, 0, 255).astype(np.uint8), changes


def _face_area(shape):
    H, W = shape
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    d = ((xx - W * 0.5) / (W * 0.40)) ** 2 + ((yy - H * 0.45) / (H * 0.48)) ** 2
    return np.clip((1.3 - d) / 0.5, 0, 1)


# ------------------------------------------------------------------ real reference photos
def _local_reals(kind):
    """Real photos already in the example folders (downloaded or your own) - used when there is no internet."""
    from .claude_color import ANIMALS_DIR, OBJECTS_DIR, PEOPLE_DIR, PLACES_DIR
    folder = {"face": PEOPLE_DIR, "place": PLACES_DIR, "animal": ANIMALS_DIR}.get(kind, OBJECTS_DIR)   # (top level only: AI subfolders aren't real)
    if not os.path.isdir(folder):
        return []
    return [os.path.join(folder, f) for f in sorted(os.listdir(folder))
            if f.lower().endswith((".jpg", ".jpeg", ".png")) and not f.lower().startswith("ai_")][:40]


def reference(key, query, kind, log=print, fetch=None, stop=None):
    """The combined real-photo reference for one kind of AI photo (downloaded once, then cached)."""
    from PIL import Image
    folder = os.path.join(REF_DIR, key)
    have = [os.path.join(folder, f) for f in sorted(os.listdir(folder))] if os.path.isdir(folder) else []
    have = [p for p in have if p.lower().endswith(".jpg")]
    if len(have) < PER_KIND:
        os.makedirs(folder, exist_ok=True)
        try:
            if fetch is not None:
                fetch(folder, query, PER_KIND)
            else:
                from .example_download import download
                accept = None
                if kind == "face":
                    def accept(arr):              # a real portrait: enough skin in the face area
                        return skin_mask(_lab(arr)).mean() > 0.03
                download(folder, [query], want=PER_KIND, log=lambda m: None, accept=accept, stop=stop)
        except Exception as e:      # noqa - no internet / server busy: real photos on this PC instead
            log(f"    (real photos for '{query}' could not be downloaded: {type(e).__name__})")
        have = [os.path.join(folder, f) for f in sorted(os.listdir(folder)) if f.lower().endswith(".jpg")]
    paths = have or _local_reals(kind)
    ms = []
    for p in paths[:PER_KIND * 4]:
        try:
            with Image.open(p) as im:
                ms.append(measure(np.asarray(im.convert("RGB")), face=(kind == "face")))
        except Exception:
            continue
    return combine(ms), ("web" if have else "local")


# ------------------------------------------------------------------ checking AI photos
def check(paths, log=print, progress=None, stop=None, fetch=None, strength=0.7):
    """Check AI photos against real photos and adjust them. -> {"adjusted": n, "fine": n, "skipped": n}."""
    from PIL import Image
    from .ai_examples import record_reality
    from .example_download import save_small
    from .ai_examples import MAX_BYTES
    res = {"adjusted": 0, "fine": 0, "skipped": 0}
    refs = {}
    todo = [p for p in paths if kind_of(os.path.basename(p))]
    if not todo:
        return res
    log(f"🌐 Checking {len(todo)} AI photo(s) against real photos from the web…")
    for n, p in enumerate(todo, 1):
        if stop is not None and stop.is_set():
            log("  Reality check stopped.")
            break
        key, query, kind = kind_of(os.path.basename(p))
        if key not in refs:
            refs[key] = reference(key, query, kind, log=log, fetch=fetch, stop=stop)
        ref, where = refs[key]
        if ref is None:
            res["skipped"] += 1
            continue
        try:
            with Image.open(p) as im:
                rgb = np.asarray(im.convert("RGB"))
            out, changes = adjust(rgb, ref, face=(kind == "face"), strength=strength)
        except Exception as e:      # noqa
            log(f"  {os.path.basename(p)}: not checked ({type(e).__name__})")
            res["skipped"] += 1
            continue
        if changes:
            save_small(Image.fromarray(out), p + ".part", limit=MAX_BYTES)
            os.replace(p + ".part", p)
            res["adjusted"] += 1
        else:
            res["fine"] += 1
        record_reality(p, (", ".join(changes) or "realistic already") + f" (vs {ref['n']} real {where} photos)")
        if progress:
            progress(n, len(todo), "reality check")
    log(f"  ✓ Reality check: {res['adjusted']} AI photo(s) made more realistic, {res['fine']} already realistic"
        + (f", {res['skipped']} not checked" if res["skipped"] else "") + ".")
    return res


def unchecked(folders):
    """AI photos that have not been checked against real photos yet (in the folders and their 📂 AI subfolders)."""
    from .ai_examples import AI_SUB
    out = []
    dirs = []
    for top in folders:
        dirs += [top] + [os.path.join(top, x) for x in AI_SUB.values()]
    for d in dirs:
        if not os.path.isdir(d):
            continue
        done = set()
        csv_path = os.path.join(d, "GENERATED.csv")
        if os.path.exists(csv_path):
            with open(csv_path, encoding="utf-8", newline="") as f:
                done = {r["file"] for r in csv.DictReader(f) if (r.get("reality") or "").strip()}
        out += [os.path.join(d, f) for f in sorted(os.listdir(d))
                if (FACE_RE.match(f) or OUTFIT_RE.match(f) or OBJECT_RE.match(f) or PLACE_RE.match(f) or ANIMAL_RE.match(f)) and f not in done]
    return out
