# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""✍ Authorship record - evidence that Michael Curkendall made this program.

* Every program file of Michael Curkendall carries a copyright line at its top.
* AUTHORSHIP.txt (program folder) lists a SHA-256 fingerprint of every one of those files at the time of the
  release, plus one fingerprint of the whole set - any copy of the code can be matched to it, and a changed file shows
  up at once (verify()).
* The author mark below (AUTHOR_MARK) is built into the program and into the pictures it comes with (their file
  information), so copies of the code or the pictures still carry it.
Together with the dated public releases on GitHub, this shows who made the program and when. Removing or changing
these is not allowed (LICENSE.md, section 11). The free programs and AI models the program uses are not included -
they belong to their own creators."""
import hashlib
import os
import time

AUTHOR = "Michael Curkendall"
PROGRAM = "All In One Cinema 3D Deluxe"
MARK_TEXT = "All In One Cinema 3D Deluxe | created by Michael Curkendall | 2026"
AUTHOR_MARK = "AIOC3D-MC-" + hashlib.sha256(MARK_TEXT.encode("utf-8")).hexdigest()[:32].upper()
HEADER = ("# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. "
          "Free of charge - never to be sold. See LICENSE.md.")
RECORD = "AUTHORSHIP.txt"
SKIP_DIRS = {"thirdparty", "__pycache__", "venv", "python", "ffmpeg", "models", "temp", "logs", "settings",
             "3D Movies", "tools", "setup"}
EXTS = (".py", ".pyw", ".ps1", ".bat", ".iss", ".md", ".txt")


def own_files(root):
    """The author's own files (relative paths, sorted) - never the free programs / models of others."""
    out = []
    for d, ds, fs in os.walk(root):
        rel = os.path.relpath(d, root)
        parts = [] if rel == "." else rel.split(os.sep)
        ds[:] = sorted(x for x in ds if x not in SKIP_DIRS)
        if any(p in SKIP_DIRS for p in parts):
            continue
        for f in sorted(fs):
            if f.lower().endswith(EXTS) and f != RECORD and f != "update_source.txt":
                out.append(os.path.normpath(os.path.join(rel, f)).replace(os.sep, "/"))
    return sorted(out)


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def make(root, version="", date=None):
    """Write AUTHORSHIP.txt for a release -> the fingerprint of the whole set."""
    files = own_files(root)
    rows = [(f, sha(os.path.join(root, f))) for f in files]
    whole = hashlib.sha256("\n".join(f"{h}  {f}" for f, h in rows).encode("utf-8")).hexdigest()
    date = date or time.strftime("%Y-%m-%d")
    lines = [f"AUTHORSHIP RECORD - {PROGRAM}" + (f" {version}" if version else ""),
             "",
             f"Author and owner: {AUTHOR}",
             f"Date of this release: {date}",
             f"Author mark: {AUTHOR_MARK}",
             f"Fingerprint of all {len(rows)} files below (SHA-256): {whole}",
             "",
             f"The files below were created by {AUTHOR} (with the help of AI tools) and are protected by copyright -",
             "see LICENSE.md. Free of charge - they must never be bought or sold. The free programs and AI models the",
             "program uses (Python, PyTorch, FFmpeg, the depth and colour models, ...) are NOT listed here: they belong",
             "to their own creators. Removing or changing this record or the copyright lines is not allowed",
             "(LICENSE.md, section 11).",
             "",
             "SHA-256 fingerprint  file"]
    lines += [f"{h}  {f}" for f, h in rows]
    with open(os.path.join(root, RECORD), "w", encoding="utf-8", newline="\r\n") as fh:
        fh.write("\n".join(lines) + "\n")
    return whole


def verify(root):
    """-> (files that differ from the record, files missing). Empty lists: exactly as released."""
    try:
        with open(os.path.join(root, RECORD), encoding="utf-8") as fh:
            rows = [ln.split("  ", 1) for ln in fh.read().splitlines() if len(ln) > 66 and ln[64:66] == "  "]
    except OSError:
        return None, None
    changed, missing = [], []
    for h, f in rows:
        p = os.path.join(root, f)
        if not os.path.exists(p):
            missing.append(f)
        elif sha(p) != h:
            changed.append(f)
    return changed, missing


def add_header(path):
    """The copyright line at the top of one of the author's Python files (once)."""
    with open(path, encoding="utf-8") as f:
        src = f.read()
    if "Copyright (c) 2026 Michael Curkendall" in src[:600]:
        return False
    lines = src.split("\n")
    i = 0
    while i < len(lines) and i < 2 and (lines[i].startswith("#!") or "coding" in lines[i][:30] and
                                        lines[i].startswith("#")):
        i += 1
    lines.insert(i, HEADER)
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write("\n".join(lines))
    return True


def mark_picture(path):
    """The author mark in a PNG's file information (the picture itself is unchanged)."""
    from PIL import Image, PngImagePlugin
    with Image.open(path) as im:
        if im.format != "PNG" or (im.info.get("Author") == AUTHOR and AUTHOR_MARK in im.info.get("Copyright", "")
                                  and im.info.get("Software") == PROGRAM):
            return False                                  # (marked already - with this program's name and mark)
        info = PngImagePlugin.PngInfo()
        for k, v in im.info.items():
            if isinstance(v, str) and k not in ("Author", "Copyright", "Software"):
                info.add_text(k, v)
        info.add_text("Author", AUTHOR)
        info.add_text("Copyright", f"Copyright (c) 2026 {AUTHOR}. {PROGRAM}. {AUTHOR_MARK}")
        info.add_text("Software", PROGRAM)
        im.load()
        im.save(path, pnginfo=info, optimize=True)
    return True
