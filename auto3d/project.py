# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""💾 Projects: save and reopen a whole set-up (.ac3d file).

Saved: every tab's videos with their own data (analysed best settings, 🎬 scene depth, 🎨 scene colours,
reference profile, finished file), every tab's settings, the 3D settings and the output folders. Videos themselves are not copied - the project remembers where they are.
Opening a project restarts the program with that set-up (the safest way to put every control exactly
as it was saved). Double-clicking an .ac3d file also opens it."""
import json
import os
import subprocess
import sys
import time

EXT = ".ac3d"
VERSION = 1
ROW_KEYS = ("scene_depth", "scene_color", "smart_o", "ref_profile", "out_path", "trim", "scene_tweaks", "scene_refs")
EXTRA_KEYS = ("custom_models", "output_dir", "color_fix", "smart_all", "smart_auto", "live_preview",
              "check_output")


def _row(r):
    d = {"path": r.path}
    for k in ROW_KEYS:
        v = getattr(r, k, None)
        if v:
            d[k] = v
    try:
        d["status"] = r.status.cget("text")
    except Exception:
        pass
    return d


def tab_pages(app):
    from .gui import PAGE_LABELS
    return [k for k in PAGE_LABELS if k not in ("3d", "help")]


def save(app, path):
    app._save_settings()                               # every page writes its settings into settings_extra
    ex = app.settings_extra
    tabs = {}
    for key in tab_pages(app):
        page = app.pages.get(key)
        if page is not None and getattr(page, "rows", None):
            tabs[key] = [_row(r) for r in page.rows]
    pages_settings = {k: v for k, v in ex.items() if isinstance(v, dict) and k not in ("custom_models", "ltx")}
    pages_settings.update({k: v for k, v in ex.items() if k.endswith("_output_dir")})
    data = {"app": "All In One Cinema 3D Deluxe", "version": VERSION, "saved": time.strftime("%Y-%m-%d %H:%M"),
            "job": app._collect().to_dict(), "tabs": tabs, "rows_3d": [_row(r) for r in getattr(app, "rows", [])],
            "page_settings": pages_settings, "extra": {k: ex[k] for k in EXTRA_KEYS if k in ex},
            "current_tab": ex.get("last_tab")}
    if not path.lower().endswith(EXT):
        path += EXT
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1, default=str)
    os.replace(tmp, path)
    ex["last_project"] = path
    return path


def load(path):
    with open(path, "r", encoding="utf-8") as f:
        d = json.load(f)
    if d.get("app") != "All In One Cinema 3D Deluxe":
        raise ValueError("This is not an All In One Cinema 3D Deluxe project file.")
    return d


def missing_videos(d):
    paths = [r["path"] for rows in d.get("tabs", {}).values() for r in rows] + [r["path"] for r in d.get("rows_3d", [])]
    return [p for p in dict.fromkeys(paths) if not os.path.exists(p)]


def prepare_open(app, path):
    """Write the project's settings as the program settings and mark it to be loaded after the restart.
    app=None: called at start-up (double-clicked .ac3d file)."""
    from .gui import SETTINGS_DIR, SETTINGS_FILE
    d = load(path)
    if app is not None:
        ex = dict(app.settings_extra)
    else:
        try:
            with open(SETTINGS_FILE, "r", encoding="utf-8") as f:
                ex = json.load(f).get("extra", {})
        except Exception:
            ex = {}
    ex.update(d.get("page_settings", {}))
    ex.update(d.get("extra", {}))
    if d.get("current_tab"):
        ex["last_tab"] = d["current_tab"]
    ex["open_project"] = path
    ex["last_project"] = path
    os.makedirs(SETTINGS_DIR, exist_ok=True)
    with open(SETTINGS_FILE, "w", encoding="utf-8") as f:
        json.dump({"job": d.get("job", {}), "extra": ex}, f, indent=2)
    return d


def restart():
    exe = sys.executable
    if exe.lower().endswith("python.exe") and os.path.exists(exe[:-10] + "pythonw.exe"):
        exe = exe[:-10] + "pythonw.exe"
    subprocess.Popen([exe, "-m", "auto3d"], cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _restore_rows(rows, data):
    by_path = {r.path: r for r in rows}
    for rd in data:
        r = by_path.get(rd["path"])
        if r is None:
            continue
        for k in ROW_KEYS:
            if k in rd:
                setattr(r, k, rd[k])
        if rd.get("trim") and hasattr(r, "set_trim"):         # ✂ show the saved trim on the row
            try:
                r.set_trim(tuple(rd["trim"]))
            except Exception:
                pass
        if rd.get("status", "").startswith("✓"):
            try:
                r.set_status(rd["status"])
            except Exception:
                pass
        try:
            r.scenes_changed()
        except Exception:
            pass


def apply_pending(app):
    """After the restart: put the project's videos (and their own data) back on every tab."""
    path = app.settings_extra.pop("open_project", None)
    if not path:
        return None
    try:
        d = load(path)
    except Exception as e:      # noqa
        app._log(f"💾 Project could not be opened: {e}")
        return None
    rows3d = [r for r in d.get("rows_3d", []) if os.path.exists(r["path"])]
    if rows3d:
        app._add_paths([r["path"] for r in rows3d])
        _restore_rows(getattr(app, "rows", []), rows3d)
    for key, rows in d.get("tabs", {}).items():
        rows = [r for r in rows if os.path.exists(r["path"])]
        if not rows:
            continue
        page = app.get_page(key)
        auto = app.settings_extra.get("smart_auto", True)
        app.settings_extra["smart_auto"] = False       # the project already has each video's analysis
        try:
            page.add_paths([r["path"] for r in rows])
        finally:
            app.settings_extra["smart_auto"] = auto
        _restore_rows(page.rows, rows)
    miss = missing_videos(d)
    app._log(f"💾 Project opened: {os.path.basename(path)} (saved {d.get('saved', '?')})"
             + (f" - {len(miss)} video(s) not found: " + ", ".join(os.path.basename(m) for m in miss[:5]) if miss else ""))
    app._save_settings()
    return d
