# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""Sort the Claude Colorizer AI example photos into PEOPLE and OBJECTS.

Every picture in models/colorize/claude_examples (the main folder, any sub-folder, and the people / objects
folders themselves) is checked:
  * a clearly visible face (YuNet face finder, face at least ~4 % of the picture) -> people
  * no clear face                                                                    -> objects
  * not a colour photo (black & white, sepia, monochrome)                            -> not_colour (not used)
  * not a real photo (drawing, cartoon, animation, 3D render, logo, diagram)           -> not_photo (not used)
  * out of focus / blurry                                                             -> out_of_focus (not used)
Pictures are moved, never deleted. The CREDITS.csv line of a downloaded photo moves with it.
AI photos made by the 🎨 Make AI photos button (ai_*.jpg in people / objects) are left where they are.
Every picture that is used and is bigger than 1 MB is saved smaller (as JPEG, at most 1 MB).
At most 10000 photos per folder: pictures beyond that go to over_limit (not used).
"""
import csv
import os
import shutil

import numpy as np

MIN_FACE = 0.04         # face width / shorter picture side


class FaceCheck:
    """Biggest face width as a share of the picture's shorter side (0 = no face)."""

    def __init__(self, log=print):
        self.det, self.err = None, ""
        try:
            import cv2
            from .facerestore import _yunet_path
            self.cv2 = cv2
            self.det = cv2.FaceDetectorYN.create(_yunet_path(log), "", (320, 320), 0.8, 0.3, 50)
        except Exception as e:      # noqa
            self.err = f"{type(e).__name__}: {e}"

    def __call__(self, rgb_u8):
        if self.det is None:
            return None
        cv2 = self.cv2
        h, w = rgb_u8.shape[:2]
        sc = min(1.0, 800.0 / max(h, w))
        img = cv2.resize(rgb_u8, (int(w * sc), int(h * sc)), interpolation=cv2.INTER_AREA) if sc < 1 else rgb_u8
        bgr = np.ascontiguousarray(img[..., ::-1])
        self.det.setInputSize((bgr.shape[1], bgr.shape[0]))
        try:
            _, f = self.det.detect(bgr)
        except Exception:
            return 0.0
        if f is None or not len(f):
            return 0.0
        return float(max(x[2] for x in f)) / min(bgr.shape[:2])


def _folders():
    from .claude_color import EX_DIR, OBJECTS_DIR, PEOPLE_DIR
    return EX_DIR, PEOPLE_DIR, OBJECTS_DIR, os.path.join(EX_DIR, "not_colour"), os.path.join(EX_DIR, "not_photo"), \
        os.path.join(EX_DIR, "out_of_focus"), os.path.join(EX_DIR, "over_limit")


def _all_pictures(ex_dir, skip):
    from .claude_color import IMG_EXT
    for root, dirs, files in os.walk(ex_dir):
        dirs[:] = [d for d in dirs if os.path.join(root, d) not in skip]
        for f in sorted(files):
            if f.lower().endswith(IMG_EXT):
                yield os.path.join(root, f)


def _credits(folder, name="CREDITS.csv"):
    p = os.path.join(folder, name)
    if not os.path.exists(p):
        return p, [], None
    with open(p, encoding="utf-8", newline="") as f:
        r = csv.DictReader(f)
        return p, list(r), r.fieldnames


def _write_credits(path, rows, fields):
    if fields is None:
        return
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def _free_name(folder, name):
    base, ext = os.path.splitext(name)
    out, i = name, 1
    while os.path.exists(os.path.join(folder, out)):
        out = f"{base}_{i}{ext}"
        i += 1
    return out


def _move(src, folder):
    """Move a picture (and its CREDITS.csv line) into folder. Returns the new path."""
    os.makedirs(folder, exist_ok=True)
    old_dir, name = os.path.split(src)
    new = _free_name(folder, name)
    shutil.move(src, os.path.join(folder, new))
    for csv_name in ("CREDITS.csv", "IMPORTS.csv"):          # its credit / import line moves with it
        cp, rows, fields = _credits(old_dir, csv_name)
        keep = [r for r in rows if r.get("file") != name]
        moved = [r for r in rows if r.get("file") == name]
        if moved:
            _write_credits(cp, keep, fields)
            np_, nrows, nfields = _credits(folder, csv_name)
            for r in moved:
                r["file"] = new
            _write_credits(np_, nrows + moved, nfields or fields)
    return os.path.join(folder, new)


def _shrink(path, log):
    """Picture > 120 KB -> re-saved as a JPEG of at most 120 KB (a PNG etc. becomes .jpg). -> new path"""
    from PIL import Image
    from .example_download import save_small
    from .example_import import MAX_FILE, MAX_SIDE
    if os.path.getsize(path) <= MAX_FILE:
        return path
    folder, name = os.path.split(path)
    base, ext = os.path.splitext(name)
    new_name = name if ext.lower() in (".jpg", ".jpeg") else _free_name(folder, base + ".jpg")
    with Image.open(path) as im:
        im = im.convert("RGB")
        im.thumbnail((MAX_SIDE, MAX_SIDE))
    tmp = os.path.join(folder, ".shrink_tmp.jpg")
    save_small(im, tmp, limit=MAX_FILE)
    os.replace(tmp, os.path.join(folder, new_name))
    if new_name != name:
        os.remove(path)
        for csv_name in ("CREDITS.csv", "IMPORTS.csv"):
            cp, rows, fields = _credits(folder, csv_name)
            if any(r.get("file") == name for r in rows):
                for r in rows:
                    if r.get("file") == name:
                        r["file"] = new_name
                _write_credits(cp, rows, fields)
    return os.path.join(folder, new_name)


def apply_cleanup(log=print):
    """CLEANUP.csv (shipped with the program) lists example photos found unsuitable when checked by eye -
    black & white, paintings / drawings, computer-generated or AI images. Each listed photo is moved out of
    use (to 'removed', never deleted) - only when its content matches (sha1), so your own files are never
    touched. A line 'move:<folder>:<name>' puts a photo in the other folder instead. -> number handled"""
    import hashlib
    from .claude_color import EX_DIR
    path = os.path.join(EX_DIR, "CLEANUP.csv")
    if not os.path.exists(path):
        return 0
    done = 0
    try:
        with open(path, encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
    except Exception:
        return 0
    for r in rows:
        src = os.path.join(EX_DIR, r.get("folder", ""), r.get("file", ""))
        if not r.get("file") or not os.path.isfile(src):
            continue
        try:
            with open(src, "rb") as fh:
                if hashlib.sha1(fh.read()).hexdigest() != r.get("sha1"):
                    continue
            act = r.get("action", "")
            if act.startswith("move:"):
                _, to, new = act.split(":", 2)
                dest_dir = os.path.join(EX_DIR, to)
                moved = _move(src, dest_dir)
                if os.path.basename(moved) != new and not os.path.exists(os.path.join(dest_dir, new)):
                    os.replace(moved, os.path.join(dest_dir, new))
                    cp, crow, fields = _credits(dest_dir)
                    for c in crow:
                        if c.get("file") == os.path.basename(moved):
                            c["file"] = new
                    _write_credits(cp, crow, fields)
            else:
                _move(src, os.path.join(EX_DIR, "removed"))
            done += 1
        except Exception as e:      # noqa
            log(f"  cleanup: {r.get('file')} ({type(e).__name__})")
    if done:
        log(f"  Example photos: {done} unsuitable photo(s) taken out of use (black & white, painted / drawn, "
            "computer-generated) - moved to 'removed', see CLEANUP.csv.")
    return done


def sort_examples(log=print, progress=None, stop=None, recheck=True, face=None):
    """Sort the example photos. recheck=False only sorts pictures outside the people/objects folders (fast).
    Returns {"people": n, "objects": n, "not_colour": n, "moved": n}."""
    from PIL import Image
    from .example_download import is_colour, is_photo, is_sharp, is_colour_loose, is_photo_loose, is_sharp_loose
    from .example_import import MAX_FILE, MAX_PER_FOLDER, count_photos, is_user_import
    from .ai_examples import is_generated
    ex_dir, people, objects, bw, art, blur, over = _folders()
    try:
        apply_cleanup(log)
    except Exception:
        pass
    removed = os.path.join(ex_dir, "removed")
    for d in (people, objects):
        os.makedirs(d, exist_ok=True)
    def owner(p):                       # People / Objects - also for pictures in their 🎨 AI photo subfolders
        d = os.path.dirname(p)
        for top in (people, objects):
            if d == top or d.startswith(top + os.sep):
                return top
        return d
    from .claude_color import ANIMALS_DIR, PLACES_DIR     # 🏞 places and 🐾 animals stay in their own folders
    pics = [p for p in _all_pictures(ex_dir, {bw, art, blur, over, removed, PLACES_DIR, ANIMALS_DIR})
            if recheck or owner(p) not in (people, objects)]
    out = {"people": 0, "objects": 0, "not_colour": 0, "not_photo": 0, "out_of_focus": 0, "over_limit": 0, "moved": 0}
    if not pics:
        return out
    face = face or FaceCheck(log)
    if getattr(face, "det", True) is None:
        log(f"  Photo sorter: face finder not available ({face.err}) - pictures already in people/objects stay "
            "where they are; new ones go by colour only.")
    dest = {"people": people, "objects": objects, "not_colour": bw, "not_photo": art, "out_of_focus": blur, "over_limit": over}
    have = {"people": count_photos(people), "objects": count_photos(objects)}
    for i, p in enumerate(pics):
        if stop is not None and stop.is_set():
            log("  Photo sorter stopped.")
            break
        here = os.path.dirname(p)
        learned = "Learned from your films" in p.split(os.sep)   # 📚 frames of your approved films stay too
        if (is_generated(p) or learned) and owner(p) in (people, objects):   # 🎨 AI photos made on purpose stay
            kind = "people" if owner(p) == people else "objects"
            out[kind] += 1
            if progress:
                progress(i + 1, len(pics))
            continue
        try:
            with Image.open(p) as im:
                im = im.convert("RGB")
                im.thumbnail((800, 800))
                rgb = np.asarray(im)
            mine = is_user_import(p)        # 📥 the user's own photos: gentle checks
            pic = Image.fromarray(rgb)
            if not (is_colour_loose(pic) if mine else is_colour(pic)):
                kind = "not_colour"
            elif not (is_photo_loose(pic) if mine else is_photo(pic)):
                kind = "not_photo"
            elif not (is_sharp_loose(pic) if mine else is_sharp(pic)):
                kind = "out_of_focus"
            else:
                share = face(rgb)
                if share is None:           # no face finder: keep the folder the picture is already in
                    kind = "people" if here == people else "objects"
                else:
                    kind = "people" if share >= MIN_FACE else "objects"
        except Exception as e:      # noqa
            log(f"  Photo sorter: skipped {os.path.basename(p)} ({type(e).__name__})")
            continue
        if kind in ("people", "objects") and here != dest[kind]:
            if have[kind] >= MAX_PER_FOLDER:            # that folder is full (10000 photos)
                kind = "over_limit"
            else:
                have[kind] += 1
                if here in (people, objects):
                    other = "objects" if kind == "people" else "people"
                    have[other] -= 1
        out[kind] += 1
        if here != dest[kind]:
            p = _move(p, dest[kind])
            out["moved"] += 1
            log(f"  {os.path.basename(p)} -> {kind}")
        if kind in ("people", "objects"):
            try:
                if os.path.getsize(p) > MAX_FILE:
                    _shrink(p, log)
                    out["shrunk"] = out.get("shrunk", 0) + 1
            except Exception as e:      # noqa
                log(f"  Photo sorter: could not make {os.path.basename(p)} smaller ({type(e).__name__})")
        if progress:
            progress(i + 1, len(pics))
    from .claude_color import IMG_EXT
    for d in (people, objects):         # pictures put straight into a folder can push it past the limit
        files = sorted(f for f in os.listdir(d) if f.lower().endswith(IMG_EXT))
        for f in files[MAX_PER_FOLDER:]:
            _move(os.path.join(d, f), over)
            out["over_limit"] += 1
            out["moved"] += 1
    log(f"  Photo sorter: {out['people']} people, {out['objects']} objects/places"
        + (f", {out['not_colour']} not in colour (moved to not_colour, not used)" if out["not_colour"] else "")
        + (f", {out['not_photo']} drawings/cartoons/renders (moved to not_photo, not used)" if out["not_photo"] else "")
        + (f", {out['out_of_focus']} out of focus (moved to out_of_focus, not used)" if out["out_of_focus"] else "")
        + (f", {out['over_limit']} over the {MAX_PER_FOLDER}-photo limit (moved to over_limit, not used)"
           if out["over_limit"] else "")
        + f"; {out['moved']} picture(s) moved"
        + (f", {out['shrunk']} made smaller (max 1 MB)" if out.get("shrunk") else "") + ".")
    return out
