# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""⬇ Download example colour photos for 🤖 Claude Colorizer AI: 200 of people and 200 of everyday objects.

Sources (both free, no login, no key, and every picture is freely licensed - CC BY / CC BY-SA / CC0 /
public domain - so it may be downloaded and kept):
  1. Openverse (openverse.org, by WordPress.org): openly licensed photos from Flickr and other sites -
     everyday people and things
  2. Wikimedia Commons: its reviewed "Quality images", "Featured pictures" and "Valued images" first
Not Google Images: its results are mostly copyrighted pictures without a licence to download them, and
Google does not allow automated downloading from its search pages.
For each photo the author, licence and source page are written to CREDITS.csv in the same folder.
  • only REAL colour photographs: black & white / sepia / monochrome, drawings, paintings, cartoons,
    animation, 3D renders, logos and diagrams are skipped (by their title / tags and by the picture itself),
  • only photos that are IN FOCUS: blurry, out-of-focus or blown-up pictures are skipped,
  • saved at most 1024 px and never bigger than 120 KB per file (enough to learn colours),
  • the photos are only used on this PC to learn real colours - they are not part of your videos.
Runs again safely: photos already there are kept, only missing ones are downloaded."""
import csv
import html
import io
import json
import os
import re
import time
import urllib.parse
import urllib.request

import numpy as np

API = "https://commons.wikimedia.org/w/api.php"
UA = "AllInOneCinema3DDeluxe/1.0 (example photos for local colorization; personal use) Python-urllib"
MAX_SIDE = 1024
WANT = 200                        # photos per folder (people / objects)
MAX_BYTES = 120_000               # no example photo file is bigger than this (120 KB)
FREE = re.compile(r"(?i)\b(cc[ -]?by|cc[ -]?by[ -]?sa|cc0|public domain|pd\b|attribution|gfdl)")
BW_WORDS = re.compile(r"(?i)(black[ _-]?and[ _-]?white|b&w|\bbw\b|monochrome|grayscale|greyscale|sepia|"
                      r"silhouette|x-?ray|drawing|drawn|painting|painted|illustration|illustrated|engraving|etching|"
                      r"lithograph|woodcut|poster|map\b|logo|cartoon|caricature|comic|manga|anime|animation|"
                      r"animated|clip-?art|vector|\bsvg\b|icon|emoji|sketch|doodle|watercolou?r|oil on canvas|"
                      r"artwork|digital art|fan-?art|render|rendering|\b3d\b|cgi|blender|ai[ -]generated|"
                      r"midjourney|stable diffusion|dall-?e|screenshot|diagram|chart|infographic|mural|graffiti|"
                      r"stamp|banknote|coat of arms|flag of|toy figure|figurine|lego|sculpture|statue|mannequin|"
                      r"wax figure|painted portrait)")
# searches inside Commons' reviewed collections (CirrusSearch), varied so the colours cover many subjects
# 👥 PEOPLE: men and women of many backgrounds, so skin tones and hair colours of every kind are learned.
# (Nationalities are only search words - photos are kept by what they show: a clear face, in colour.)
_GROUPS = [
    # Europe / European descent
    "White", "English", "Irish", "Scottish", "Welsh", "French", "German", "Italian", "Spanish", "Portuguese",
    "Greek", "Polish", "Russian", "Ukrainian", "Scandinavian", "Dutch",
    # Africa / African descent
    "Black", "African American", "Nigerian", "Ghanaian", "Ethiopian", "Kenyan", "Somali", "South African",
    "Caribbean", "Jamaican", "Haitian",
    # the Americas
    "Mexican", "Latino", "Hispanic", "Puerto Rican", "Cuban", "Brazilian", "Colombian", "Peruvian",
    "Native American", "Inuit",
    # Middle East / North Africa
    "Middle Eastern", "Arab", "Persian", "Turkish", "Egyptian", "Moroccan",
    # South Asia
    "Brown skin", "South Asian", "Indian", "Pakistani", "Bangladeshi", "Sri Lankan", "Nepali",
    # East / Southeast / Central Asia
    "East Asian", "Asian", "Chinese", "Japanese", "Korean", "Mongolian", "Vietnamese", "Thai", "Filipino",
    "Indonesian", "Malaysian", "Kazakh",
    # Oceania
    "Pacific Islander", "Hawaiian", "Samoan", "Maori", "Aboriginal Australian",
    # mixed
    "Mixed race", "Multiracial",
]
# both sexes for every background: "<background> man portrait", "<background> woman portrait" (alternating, so
# the photos stay balanced between men and women), then men and women of every age and in everyday life
PEOPLE = [f"{g} {w} portrait" for g in _GROUPS for w in ("man", "woman")] + [
    "elderly man portrait", "elderly woman portrait", "young man portrait", "young woman portrait",
    "boy portrait", "girl portrait", "teenage boy", "teenage girl", "father and son", "mother and daughter",
    "man working", "woman working", "man reading", "woman reading", "man in suit", "woman in dress",
    "couple", "family portrait", "bride and groom"]

# 🧺 OBJECTS: common things seen in everyday life (and in old films)
OBJECTS = [
    # vehicles & street
    "car", "vintage car", "classic car", "bus", "truck", "motorcycle", "bicycle", "train", "tram", "taxi",
    "tractor", "airplane", "sailboat", "fishing boat", "street", "traffic light", "street lamp", "mailbox",
    "park bench", "fire hydrant", "shop window", "storefront", "gas station", "bridge",
    # home & furniture
    "living room", "kitchen", "bedroom", "bathroom", "dining table", "sofa", "armchair", "chair", "bed",
    "pillow", "blanket", "wardrobe", "bookshelf", "curtains", "carpet rug", "fireplace", "window", "door",
    "staircase", "mirror",
    # kitchen & food
    "coffee cup", "teapot", "plate of food", "bowl", "glass of water", "milk bottle", "wine bottle",
    "fruit bowl", "apples", "oranges", "bananas", "tomatoes", "vegetables", "pumpkin", "corn", "eggs",
    "bread", "cheese", "sandwich", "pizza", "soup", "cake", "ice cream", "pots and pans", "refrigerator",
    "stove",
    # clothing & accessories
    "dress", "suit and tie", "shirt", "sweater", "coat", "jeans", "uniform", "shoes", "boots", "hat",
    "handbag", "backpack", "wallet", "umbrella", "wristwatch", "eyeglasses", "jewelry", "scarf", "gloves",
    # household things & electronics
    "lamp", "clock", "telephone", "mobile phone", "radio", "television", "computer", "laptop", "typewriter",
    "camera", "record player", "headphones", "sewing machine", "iron", "washing machine", "broom", "bucket",
    "basket", "towel", "soap", "toothbrush", "keys", "pen and paper", "books", "newspaper",
    "letter envelope", "suitcase", "candles", "flowers in vase",
    # tools & work
    "tools", "hammer", "ladder", "workbench", "wheelbarrow", "garden tools",
    # toys, music, sport
    "toys", "doll", "teddy bear", "ball", "kite", "guitar", "piano", "violin",
    # outdoors & nature
    "house", "brick wall", "wooden fence", "garden", "lawn grass", "trees", "forest", "flowers", "sky clouds",
    "sunset", "beach", "lake", "river", "mountain", "farm field", "snow",
    # animals
    "dog", "cat", "horse", "cow", "sheep", "pig", "chicken", "duck", "birds", "fish",
    # places
    "church", "restaurant", "cafe interior", "bar pub", "office", "classroom", "hospital", "train station",
    "market stall", "grocery store", "library", "hotel room",
]
OPENVERSE = "openverse"
OV_API = "https://api.openverse.org/v1/images/"
OV_PAGES = 5                      # anonymous Openverse users get the first pages of each search
COLLECTIONS = [OPENVERSE, 'incategory:"Quality images"', 'incategory:"Featured pictures on Wikimedia Commons"',
               'incategory:"Valued images sorted by promotion date"',
               ""]          # last: any photo on Commons (all freely licensed) if the reviewed sets run short


def _get(url, timeout=40):
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def _strip(htmltext):
    return html.unescape(re.sub(r"<[^>]+>", "", htmltext or "")).strip()[:200]


def search(query, collection, offset=0, api=API):
    """-> (list of candidate dicts, next offset or None)."""
    params = {"action": "query", "format": "json", "generator": "search", "gsrnamespace": "6",
              "gsrsearch": f"{query} filetype:bitmap {collection}", "gsrlimit": "40", "gsroffset": str(offset),
              "prop": "imageinfo", "iiprop": "url|extmetadata|mime|size", "iiurlwidth": str(MAX_SIDE)}
    d = json.loads(_get(api + "?" + urllib.parse.urlencode(params)))
    out = []
    for p in (d.get("query", {}).get("pages", {}) or {}).values():
        ii = (p.get("imageinfo") or [{}])[0]
        meta = ii.get("extmetadata", {}) or {}
        lic = _strip((meta.get("LicenseShortName") or {}).get("value", ""))
        title = p.get("title", "")
        if ii.get("mime") != "image/jpeg":                   # real photos; drawings/graphics are mostly PNG/SVG
            continue
        if min(ii.get("width", 0), ii.get("height", 0)) < 500 or not FREE.search(lic):
            continue
        if BW_WORDS.search(title) or BW_WORDS.search(_strip((meta.get("Categories") or {}).get("value", ""))):
            continue
        out.append(dict(title=title, url=ii.get("thumburl") or ii.get("url"), page=ii.get("descriptionurl", ""),
                        author=_strip((meta.get("Artist") or {}).get("value", "")) or "unknown",
                        license=lic, license_url=_strip((meta.get("LicenseUrl") or {}).get("value", ""))))
    nxt = d.get("continue", {}).get("gsroffset")
    return out, (int(nxt) if nxt is not None else None)


_OV_LAST = [0.0]
OV_GAP_S = 3.2                    # anonymous limit is about 20 searches a minute: stay under it


def search_openverse(query, page=1, api=OV_API):
    """Openverse: openly licensed photos (anonymous, 20 per page). -> (candidates, next page or None)."""
    wait = OV_GAP_S - (time.time() - _OV_LAST[0])
    if wait > 0:
        time.sleep(wait)
    _OV_LAST[0] = time.time()
    params = {"q": query, "license_type": "modification", "category": "photograph", "extension": "jpg",
              "page_size": "20",
              "page": str(page), "mature": "false"}
    d = json.loads(_get(api + "?" + urllib.parse.urlencode(params)))
    out = []
    for r in d.get("results", []):
        lic = (r.get("license") or "").lower()
        if lic not in ("cc0", "pdm", "by", "by-sa"):
            continue
        if min(r.get("width") or 0, r.get("height") or 0) < 500 and (r.get("width") or 0):
            continue
        title = r.get("title") or ""
        tags = " ".join(t.get("name", "") for t in (r.get("tags") or []) if isinstance(t, dict))
        if (r.get("category") or "photograph") != "photograph":
            continue
        if BW_WORDS.search(title) or BW_WORDS.search(tags):
            continue
        lic_name = {"cc0": "CC0", "pdm": "Public domain"}.get(lic, f"CC {lic.upper()} {r.get('license_version') or ''}")
        out.append(dict(title=title[:200], url=r.get("url") or "", page=r.get("foreign_landing_url") or r.get("url", ""),
                        author=(r.get("creator") or "unknown")[:200], license=lic_name.strip(),
                        license_url=r.get("license_url") or ""))
    more = page < min(OV_PAGES, int(d.get("page_count") or 0))
    return out, (page + 1 if more else None)


def save_small(img, path, limit=MAX_BYTES):
    """Save as JPEG no bigger than `limit` bytes: lower the quality first, then the size (colours are learned
    from the whole picture, so 600-1000 px is plenty)."""
    import io as _io
    img = img.convert("RGB")
    for _ in range(12):
        for q in (88, 82, 76, 70, 64):
            b = _io.BytesIO()
            img.save(b, "JPEG", quality=q, optimize=True)
            if b.tell() <= limit:
                with open(path, "wb") as f:
                    f.write(b.getvalue())
                return path
        img = img.resize((max(64, int(img.width * 0.85)), max(64, int(img.height * 0.85))))
    raise RuntimeError("could not make the picture small enough")


def is_photo(img):
    """True for real photographs - False for drawings, cartoons, animation, renders, logos and diagrams.
    A camera photo has fine detail and sensor/film noise everywhere and thousands of colour shades; a drawing
    or animation frame has large perfectly flat colour areas and a few dominant colours."""
    im = img.convert("RGB")
    im.thumbnail((384, 384))
    a = np.asarray(im, np.float32)
    if min(a.shape[:2]) < 32:
        return False
    g = a.mean(2)
    lap = np.abs(4 * g[1:-1, 1:-1] - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:])
    flat = float((lap < 1.0).mean())                         # share of perfectly flat pixels
    q = (a // 8).astype(np.int32)
    _, cnt = np.unique(q[..., 0] * 1024 + q[..., 1] * 32 + q[..., 2], return_counts=True)
    top8 = float(np.sort(cnt)[-8:].sum() / cnt.sum())       # share of the 8 most common colours
    return flat < 0.6 and top8 < 0.7 and not (flat > 0.45 and top8 > 0.45)


SHARP_MIN = 0.5                   # in-focus photos score about 1.2-6; out-of-focus ones 0.03-0.3


def sharpness(img):
    """How sharp the SHARPEST parts of the picture are: fine detail (Laplacian variance) relative to each
    area's own contrast, for the 4 sharpest of 8x8 areas, measured at 512 px. Relative to contrast, so dark or
    low-contrast photos are judged fairly; only the sharpest areas, so a portrait with a soft background still
    counts as sharp (its face is). Out of focus everywhere, motion-blurred or blown up from a tiny picture ->
    low score."""
    im = img.convert("L")
    im.thumbnail((512, 512))
    g = np.asarray(im, np.float32)
    if min(g.shape) < 24:
        return 0.0
    lap = 4 * g[1:-1, 1:-1] - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:]
    h, w = lap.shape
    th, tw = max(1, h // 8), max(1, w // 8)
    tiles = []
    for i in range(8):
        for j in range(8):
            area = g[1 + i * th:1 + (i + 1) * th, 1 + j * tw:1 + (j + 1) * tw]
            tiles.append(float(lap[i * th:(i + 1) * th, j * tw:(j + 1) * tw].var()) / (float(area.var()) + 10.0))
    return float(np.mean(sorted(tiles)[-4:]))


def is_sharp(img):
    """True when the photo is in focus (not blurry / out of focus)."""
    return sharpness(img) >= SHARP_MIN


def is_colour(img):
    """True for real colour photos (not black & white, sepia or nearly monochrome)."""
    a = np.asarray(img.convert("RGB").resize((96, 96)), np.float32) / 255.0
    mx, mn = a.max(-1), a.min(-1)
    sat = (mx - mn) / np.maximum(mx, 1e-3)
    hue_spread = np.std(np.arctan2(a[..., 1] - a[..., 2], a[..., 0] - 0.5 * (a[..., 1] + a[..., 2]))[sat > 0.15]) \
        if (sat > 0.15).mean() > 0.05 else 0.0
    return float(np.median(sat)) > 0.12 and (sat > 0.25).mean() > 0.15 and hue_spread > 0.35


def is_colour_loose(img):
    """Gentler colour test for photos the USER picked to import: only black & white (and almost-grey) pictures
    fail. Clean studio portraits - skin tones on a white or grey background - are colour photos but fail the
    strict web-download test above, because most of their pixels are neutral and all the colour is one hue."""
    a = np.asarray(img.convert("RGB").resize((96, 96)), np.float32) / 255.0
    mx, mn = a.max(-1), a.min(-1)
    sat = (mx - mn) / np.maximum(mx, 1e-3)
    if float(np.percentile(sat, 90)) >= 0.12 and float((sat > 0.15).mean()) >= 0.2:
        return True
    # a small face on a big plain background: a little, but clearly coloured, skin is enough
    return float((sat > 0.3).mean()) >= 0.02 and float(np.percentile(sat, 99)) >= 0.33


def is_photo_loose(img):
    """Gentler drawing/cartoon test for the user's own imports. A plain white or grey studio backdrop is flat,
    so only the COLOURED part of the picture (skin, hair, clothes) is judged: in a photo it has fine texture,
    in a cartoon or drawing it is mostly perfectly flat paint."""
    im = img.convert("RGB")
    im.thumbnail((384, 384))
    a = np.asarray(im, np.float32)
    if min(a.shape[:2]) < 32:
        return False
    g = a.mean(2)
    lap = np.abs(4 * g[1:-1, 1:-1] - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:])
    c = a[1:-1, 1:-1]
    mx, mn = c.max(-1), c.min(-1)
    fg = (mx - mn) / np.maximum(mx, 1.0) >= 0.12            # coloured pixels, not the backdrop
    if fg.mean() < 0.02:
        return True                                          # (almost grey: the colour test decides)
    return float((lap[fg] < 1.0).mean()) < 0.72


SHARP_MIN_IMPORT = 0.08           # the user's own imports: only reject pictures that are badly blurred


def is_sharp_loose(img):
    return sharpness(img) >= SHARP_MIN_IMPORT


def _existing(folder):
    """Photos already here, this folder's CREDITS.csv, and every source page already downloaded into ANY
    example folder (people / objects / not_colour), so a photo moved by the sorter is never fetched twice."""
    os.makedirs(folder, exist_ok=True)
    names = [f for f in os.listdir(folder) if f.lower().startswith(("commons_", "openverse_"))]
    credits = os.path.join(folder, "CREDITS.csv")
    done = set()
    parent = os.path.dirname(folder)
    for sub in sorted(set(os.listdir(parent)) | {os.path.basename(folder)}):
        cp = os.path.join(parent, sub, "CREDITS.csv")
        if os.path.exists(cp):
            try:
                with open(cp, encoding="utf-8", newline="") as f:
                    done |= {r.get("source", "") for r in csv.DictReader(f)}
            except Exception:
                pass
    return names, credits, done


def _next_name(folder, n, prefix="commons"):
    while True:
        name = f"{prefix}_{n:04d}.jpg"
        if not os.path.exists(os.path.join(folder, name)):
            return name, n
        n += 1


def _passes(queries, need):
    """Search terms in rounds: first a few photos from EVERY term (variety), then more per term if short."""
    import math
    first = max(1, math.ceil(need / max(len(queries), 1)))
    for cap in (first, first + 2, 6):
        for q in queries:
            yield cap, q


def load_terms():
    """Search terms from models/colorize/claude_examples/search_terms.txt (written with the defaults the first
    time - edit it to search for other people or objects). -> (people, objects)"""
    from .claude_color import EX_DIR
    path = os.path.join(EX_DIR, "search_terms.txt")
    if not os.path.exists(path):
        try:
            os.makedirs(EX_DIR, exist_ok=True)
            with open(path, "w", encoding="utf-8") as f:
                f.write("# Search terms for the example photo download (one per line). Lines starting with # are\n"
                        "# ignored. Edit freely, then press Download again.\n\n[people]\n" + "\n".join(PEOPLE)
                        + "\n\n[objects]\n" + "\n".join(OBJECTS) + "\n")
        except OSError:
            pass
        return list(PEOPLE), list(OBJECTS)
    people, objects, cur = [], [], None
    try:
        for line in open(path, encoding="utf-8"):
            t = line.strip()
            if not t or t.startswith("#"):
                continue
            if t.lower() in ("[people]", "[objects]"):
                cur = people if t.lower() == "[people]" else objects
            elif cur is not None:
                cur.append(t)
    except OSError:
        pass
    return people or list(PEOPLE), objects or list(OBJECTS)


def download(folder, queries, want=WANT, log=print, progress=None, stop=None, api=API, accept=None, ov_api=None):
    """Download up to `want` freely licensed colour photos into folder -> number saved now.
    accept(rgb_uint8_array) -> bool can reject photos of the wrong kind (people folder: needs a face)."""
    from PIL import Image
    names, credits, done = _existing(folder)
    have = len(names)
    if have >= want:
        log(f"  {os.path.basename(folder)}: already {have} photos")
        return 0
    new_file = not os.path.exists(credits)
    saved, tried, num = 0, 0, have + 1
    with open(credits, "a", encoding="utf-8", newline="") as cf:
        w = csv.writer(cf)
        if new_file:
            w.writerow(["file", "title", "author", "license", "license_url", "source"])
        ov_api = ov_api or (OV_API if api == API else None)      # tests with a fake Commons: no Openverse
        for coll in COLLECTIONS:
            if coll == OPENVERSE and not ov_api:
                continue
            for cap, q in _passes(queries, want - have):
                if have + saved >= want:
                    break
                if coll == OPENVERSE and not ov_api:
                    break
                offset = 1 if coll == OPENVERSE else 0
                per_query = 0
                while offset is not None and have + saved < want and per_query < cap:
                    if stop is not None and stop.is_set():
                        return saved
                    try:
                        cands, offset = (search_openverse(q, offset, ov_api) if coll == OPENVERSE
                                         else search(q, coll, offset, api))
                    except Exception as e:      # noqa
                        log(f"  ({'Openverse' if coll == OPENVERSE else 'Commons'} search '{q}' failed: "
                            f"{type(e).__name__})")
                        if coll == OPENVERSE and "429" in str(e):
                            ov_api = None              # anonymous limit reached - continue with Commons
                        break
                    for c in cands:
                        if have + saved >= want or per_query >= cap:
                            break
                        if c["page"] in done or not c["url"]:
                            continue
                        tried += 1
                        try:
                            img = Image.open(io.BytesIO(_get(c["url"])))
                            img.load()
                        except Exception:
                            continue
                        done.add(c["page"])
                        if not is_colour(img) or not is_photo(img):     # real colour photos only
                            continue
                        small = img.convert("RGB")
                        small.thumbnail((MAX_SIDE, MAX_SIDE))
                        if not is_sharp(small):                          # in focus only
                            continue
                        img = img.convert("RGB")
                        img.thumbnail((MAX_SIDE, MAX_SIDE))
                        if accept is not None:
                            try:
                                import numpy as _np
                                if not accept(_np.asarray(img)):
                                    continue
                            except Exception:
                                pass
                        name, num = _next_name(folder, num, "openverse" if coll == OPENVERSE else "commons")
                        save_small(img, os.path.join(folder, name))      # at most 120 KB
                        w.writerow([name, c["title"], c["author"], c["license"], c["license_url"], c["page"]])
                        cf.flush()
                        saved += 1
                        per_query += 1
                        if progress:
                            progress(have + saved, want)
                        time.sleep(0.15)          # be gentle with the servers
                    if not cands:
                        break
                if have + saved >= want:
                    break
            if have + saved >= want:
                break
    log(f"  {os.path.basename(folder)}: {saved} new photo(s), {have + saved} in total ({tried} checked)")
    return saved


def download_all(want=WANT, log=print, progress=None, stop=None, api=API, face=None):
    """200 people + 200 objects into the Claude Colorizer AI example folders."""
    from .claude_color import OBJECTS_DIR, PEOPLE_DIR
    from .example_sort import MIN_FACE, FaceCheck
    log(f"⬇ Downloading {want} people and {want} everyday object photos from Openverse and Wikimedia Commons "
        "(free licences)…")
    face = face if face is not None else FaceCheck(log)

    def has_face(rgb):
        s = face(rgb)
        return True if s is None else s >= MIN_FACE

    people_terms, object_terms = load_terms()
    a = download(PEOPLE_DIR, people_terms, want, log, (lambda n, t: progress("people", n, t)) if progress else None,
                 stop, api, accept=has_face)
    b = download(OBJECTS_DIR, object_terms, want, log, (lambda n, t: progress("objects", n, t)) if progress else None,
                 stop, api, accept=lambda rgb: (lambda v: v is None or v < MIN_FACE)(face(rgb)))
    log("⬇ Done. Claude Colorizer AI learns from them automatically at the next colorization "
        "(authors and licences: CREDITS.csv in each folder).")
    return a, b
