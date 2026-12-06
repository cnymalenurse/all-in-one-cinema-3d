# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""📥 Import your own photos into 🤖 Claude Colorizer AI's example folders (people / objects / places and
landscapes / animals).

* any number of files or whole folders (sub-folders too); JPG, PNG, WEBP, BMP, TIFF
* each picture is checked like the downloaded ones: a REAL colour photo (not black & white / sepia, not a
  drawing / cartoon / render) and in focus - pictures that fail are skipped and counted
* sorted by a visible face (people) or no face (objects) - or put where you choose
* at most 10000 photos per folder; a photo is never bigger than 1 MB (bigger ones are saved smaller)
* the same picture is never imported twice (checked by its content)
* the original files are only read, never moved or changed; IMPORTS.csv in each folder lists what came from
  where
"""
import csv
import hashlib
import os
import re
import shutil

MAX_PER_FOLDER = 10000
MAX_FILE = 1_000_000          # 1 MB
MAX_SIDE = 2048
EXTS = (".jpg", ".jpeg", ".jfif", ".jpe", ".png", ".webp", ".bmp", ".tif", ".tiff", ".gif", ".avif",
        ".heic", ".heif")                       # 📥 everything is saved as JPG in the example folders
try:                                            # iPhone photos (HEIC) - when pillow-heif is installed
    from pillow_heif import register_heif_opener
    register_heif_opener()
except Exception:       # noqa
    pass
AUTO, PEOPLE, OBJECTS = "auto", "people", "objects"
PLACES, ANIMALS = "places", "animals"          # 🏞 Places and Landscapes · 🐾 Animals


def is_user_import(path):
    """Photos the user imported (import_*.jpg) - checked with the gentle tests everywhere."""
    return os.path.basename(path).lower().startswith("import_")


def count_photos(folder):
    """Photos directly in one folder. Every folder holds up to 10000 on its own: People, Objects, Places and
    Landscapes, and each of their 🎨 AI subfolders (AI faces, AI clothing, AI objects, AI places)."""
    from .claude_color import IMG_EXT
    try:
        return sum(1 for f in os.listdir(folder) if f.lower().endswith(IMG_EXT)
                   and os.path.isfile(os.path.join(folder, f)))
    except OSError:
        return 0


def gather(paths):
    """Files and folders (searched with their sub-folders) -> picture files."""
    out = []
    for p in paths:
        if os.path.isdir(p):
            for root, _, files in os.walk(p):
                out += [os.path.join(root, f) for f in sorted(files) if f.lower().endswith(EXTS)]
        elif p.lower().endswith(EXTS) and os.path.isfile(p):
            out.append(p)
    return out


def _sha1(path):
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _known_hashes(folders):
    seen = set()
    for d in folders:
        p = os.path.join(d, "IMPORTS.csv")
        if os.path.exists(p):
            try:
                with open(p, encoding="utf-8", newline="") as f:
                    seen |= {r.get("sha1", "") for r in csv.DictReader(f)}
            except Exception:
                pass
    return seen


def _stem(path):
    return os.path.splitext(os.path.basename(str(path).replace("\\", "/")))[0].strip().lower()


def _known_names(folders):
    """File names (without extension) of every photo imported before - also those deleted after learning."""
    names = set()
    for d in folders:
        p = os.path.join(d, "IMPORTS.csv")
        if os.path.exists(p):
            try:
                with open(p, encoding="utf-8", newline="") as f:
                    names |= {_stem(r.get("source", "")) for r in csv.DictReader(f) if r.get("source")}
            except Exception:
                pass
    return names


def _name(folder, src):
    stem = re.sub(r"[^\w\-]+", "_", os.path.splitext(os.path.basename(src))[0]).strip("_")[:60] or "photo"
    base, n = f"import_{stem}", 0
    while True:
        name = f"{base}{'_' + str(n) if n else ''}.jpg"
        if not os.path.exists(os.path.join(folder, name)):
            return name
        n += 1


def _log_import(folder, name, src, sha):
    p = os.path.join(folder, "IMPORTS.csv")
    new = not os.path.exists(p)
    with open(p, "a", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["file", "source", "sha1"])
        w.writerow([name, src, sha])


def import_photos(paths, category=AUTO, log=print, progress=None, stop=None, face=None, check=True, strict=False):
    """Copy pictures into the people / objects folders. Returns a dict of counts.
    The user picked these pictures, so by default only the gentle checks run (black & white, cartoons and
    badly blurred pictures are still skipped); strict=True uses the web-download checks."""
    from PIL import Image
    from .claude_color import ANIMALS_DIR, OBJECTS_DIR, PEOPLE_DIR, PLACES_DIR
    from .example_download import is_colour, is_photo, is_sharp, save_small
    if not strict:
        from .example_download import is_colour_loose as is_colour, is_photo_loose as is_photo, \
            is_sharp_loose as is_sharp
    from .example_sort import MIN_FACE, FaceCheck
    dirs = {PEOPLE: PEOPLE_DIR, OBJECTS: OBJECTS_DIR, PLACES: PLACES_DIR, ANIMALS: ANIMALS_DIR}
    for d in dirs.values():
        os.makedirs(d, exist_ok=True)
    files = gather(paths)
    res = {"found": len(files), PEOPLE: 0, OBJECTS: 0, PLACES: 0, ANIMALS: 0, "duplicate": 0, "not_colour": 0, "not_photo": 0,
           "out_of_focus": 0, "full": 0, "unreadable": 0}
    if not files:
        log("📥 No pictures found to import.")
        return res
    log(f"📥 Importing {len(files)} picture(s) into Claude Colorizer AI's examples "
        f"({'sorted by faces' if category == AUTO else 'into ' + category})...")
    if category == AUTO and face is None:
        face = FaceCheck(log)
    seen = _known_hashes(dirs.values())
    names = _known_names(dirs.values())
    have = {k: count_photos(d) for k, d in dirs.items()}
    learn_only = {}                    # 📛 same name as a photo imported before, different picture: learn, don't keep
    tmp_dir = None
    for i, src in enumerate(files):
        if stop is not None and stop.is_set():
            log("📥 Import stopped.")
            break
        if progress:
            progress(i + 1, len(files))
        try:
            sha = _sha1(src)
            if sha in seen:
                res["duplicate"] += 1
                continue
            with Image.open(src) as im:
                im.load()
                rgb = im.convert("RGB")
            if check:
                if not is_colour(rgb):
                    res["not_colour"] += 1
                    continue
                if not is_photo(rgb):
                    res["not_photo"] += 1
                    continue
                if not is_sharp(rgb):
                    res["out_of_focus"] += 1
                    continue
            kind = category
            if kind == AUTO:
                import numpy as np
                small = rgb.copy()
                small.thumbnail((800, 800))
                share = face(np.asarray(small)) if face is not None else None
                kind = PEOPLE if (share is not None and share >= MIN_FACE) else OBJECTS
            if have[kind] >= MAX_PER_FOLDER:
                res["full"] += 1
                continue
            folder = dirs[kind]
            if _stem(src) in names:            # 📛 the name is taken by another picture: learned, not kept
                if tmp_dir is None:
                    from .config import FOLDERS
                    tmp_dir = os.path.join(FOLDERS["temp"], "import_learn_only")
                    os.makedirs(tmp_dir, exist_ok=True)
                t = os.path.join(tmp_dir, f"{len(sum(learn_only.values(), []))}_{_name(tmp_dir, src)}")
                small = rgb.copy()
                small.thumbnail((MAX_SIDE, MAX_SIDE))
                save_small(small, t, limit=MAX_FILE)
                learn_only.setdefault(kind, []).append(t)
                _log_import(folder, "(learned, not kept)", src, sha)
                seen.add(sha)
                res["learned_only"] = res.get("learned_only", 0) + 1
                continue
            name = _name(folder, src)
            dest = os.path.join(folder, name)
            is_jpeg = os.path.splitext(src)[1].lower() in (".jpg", ".jpeg", ".jfif", ".jpe")
            if is_jpeg and os.path.getsize(src) <= MAX_FILE and max(rgb.size) <= MAX_SIDE:
                shutil.copy2(src, dest)                         # small enough already: an exact copy
            else:
                rgb.thumbnail((MAX_SIDE, MAX_SIDE))
                save_small(rgb, dest, limit=MAX_FILE)          # never bigger than 1 MB
            _log_import(folder, name, src, sha)
            seen.add(sha)
            names.add(_stem(src))
            have[kind] += 1
            res[kind] += 1
        except Exception as e:      # noqa
            res["unreadable"] += 1
            log(f"  could not import {os.path.basename(src)} ({type(e).__name__})")
    if learn_only:
        _learn_and_delete(learn_only, log)
    log(summary(res))
    return res


def _learn_and_delete(by_kind, log=print):
    """📛 Photos whose name was already taken: Claude Colorizer AI learns them straight into its permanent knowledge
    (🗜 photo_absorb) and the copies are deleted - nothing is kept but what they taught."""
    from .claude_color import Learned
    from .photo_absorb import add
    people = by_kind.get(PEOPLE, [])
    others = [p for k, v in by_kind.items() if k != PEOPLE for p in v]
    try:
        x = Learned()
        x.learn(people, others, log=lambda m: None)
        add(x, log)
        log(f"  📛 {len(people) + len(others)} photo(s) with a name that was already taken: learned, not kept.")
    finally:
        for p in people + others:
            try:
                os.remove(p)
            except OSError:
                pass


def summary(r):
    parts = [f"{r[PEOPLE]} people", f"{r[OBJECTS]} objects"]
    if r.get(PLACES):
        parts.append(f"{r[PLACES]} places / landscapes")
    if r.get(ANIMALS):
        parts.append(f"{r[ANIMALS]} animals")
    extra = [("duplicate", "already there"), ("learned_only", "same name as an earlier photo - learned, not kept"),
             ("not_colour", "not in colour"),
             ("not_photo", "drawings/cartoons/renders"), ("out_of_focus", "out of focus"),
             ("full", f"folder full ({MAX_PER_FOLDER} max)"), ("unreadable", "could not be read")]
    skipped = [f"{r[k]} {t}" for k, t in extra if r.get(k)]
    return ("📥 Imported " + " and ".join(parts) + f" (of {r['found']})"
            + (" · skipped: " + ", ".join(skipped) if skipped else "") + ".")
