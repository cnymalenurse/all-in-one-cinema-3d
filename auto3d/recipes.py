# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""📋 Recipes - named settings for a tab ("My Quest 3D - Pop-out, AV1, 6 GB"), saved, shared and used anywhere:
▶ Start with a recipe on a tab, the command line (--recipe), the 📁 watch folder, 🎬 per-scene settings and the
A/B compare. A recipe is a small file (.a3drecipe) - export it to share it, import it on another PC.
Recipes are part of the 💾 learning backup (they are your work)."""
import json
import os
import time

EXT = ".a3drecipe"


def recipe_dir():
    from .config import FOLDERS
    d = os.path.join(FOLDERS["settings"], "recipes")
    os.makedirs(d, exist_ok=True)
    return d


def _safe(name):
    return "".join(c if c.isalnum() or c in " ._-()" else "_" for c in str(name)).strip()[:80] or "recipe"


def path_of(name):
    return os.path.join(recipe_dir(), _safe(name) + ".json")


def save(name, tab, settings, note=""):
    """Save a tab's settings (object or dict) as a recipe. -> path"""
    from .engines import key, to_dict
    d = settings if isinstance(settings, dict) else to_dict(settings)
    rec = {"app": "All In One Cinema 3D Deluxe", "kind": "recipe", "name": str(name).strip(), "tab": key(tab),
           "note": note, "saved": time.strftime("%Y-%m-%d %H:%M"), "settings": d}
    p = path_of(name)
    with open(p + ".tmp", "w", encoding="utf-8") as f:
        json.dump(rec, f, indent=1, default=str)
    os.replace(p + ".tmp", p)
    return p


def load(name_or_path):
    p = name_or_path if os.path.isfile(str(name_or_path)) else path_of(name_or_path)
    with open(p, encoding="utf-8") as f:
        r = json.load(f)
    if r.get("kind") != "recipe" or "tab" not in r:
        raise ValueError("This is not an All In One Cinema 3D Deluxe recipe.")
    return r


def listing(tab=None):
    """[recipe dict] (newest first), only one tab's when tab is given."""
    from .engines import key
    out = []
    for f in os.listdir(recipe_dir()):
        if f.endswith(".json"):
            try:
                r = load(os.path.join(recipe_dir(), f))
            except Exception:       # noqa
                continue
            if tab is None or r["tab"] == key(tab):
                out.append(r)
    return sorted(out, key=lambda r: r.get("saved", ""), reverse=True)


def settings_of(r):
    """The recipe's settings object for its tab."""
    from .engines import settings_from
    return settings_from(r["tab"], r.get("settings"))


def delete(name):
    try:
        os.remove(path_of(name))
        return True
    except OSError:
        return False


def export(name, dest):
    r = load(name)
    if not dest.lower().endswith(EXT):
        dest += EXT
    with open(dest, "w", encoding="utf-8") as f:
        json.dump(r, f, indent=1, default=str)
    return dest


def import_file(path):
    """A shared .a3drecipe -> saved here (a name already used gets ' (2)'). -> its name"""
    r = load(path)
    name, n = r["name"], 2
    while os.path.exists(path_of(name)):
        name = f"{r['name']} ({n})"
        n += 1
    save(name, r["tab"], r.get("settings") or {}, r.get("note", ""))
    return name
