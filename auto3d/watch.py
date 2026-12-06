# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""📁 Watch folder - drop videos into a folder and they are processed by themselves with a 📋 recipe.

☰ Tools → 📁 Watch folder: choose the folder, the recipe (its tab does the work) and where the finished videos go.
Every minute the folder is looked at; a new video is taken once it has stopped growing (copying finished) and
nothing else is running - then the recipe's tab makes it, with the job-complete window and 🔔 sound at the end.
Each video is done once (remembered in settings\\watch_seen.json)."""
import json
import os
import threading
import time

VIDEO = (".mp4", ".mkv", ".avi", ".mov", ".m4v", ".wmv", ".ts", ".m2ts", ".webm", ".mpg", ".mpeg", ".vob")


def _seen_file():
    from .config import FOLDERS
    return os.path.join(FOLDERS["settings"], "watch_seen.json")


def seen():
    try:
        with open(_seen_file(), encoding="utf-8") as f:
            return set(json.load(f))
    except Exception:       # noqa
        return set()


def mark(path):
    s = seen()
    s.add(os.path.abspath(path))
    p = _seen_file()
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(sorted(s)[-5000:], f)


class Watcher:
    """settings: dict(on, folder, recipe, out_dir). tick() is called every minute by the program."""

    def __init__(self, cfg, run=None, busy=lambda: None, log=print, done=None):
        self.cfg, self.busy, self.log, self.done = cfg, busy, log, done
        self.run_fn = run or self._run
        self.sizes, self.thread, self.stop = {}, None, threading.Event()

    def candidates(self):
        """New videos that stopped growing since the last look."""
        folder = self.cfg.get("folder")
        if not folder or not os.path.isdir(folder):
            return []
        done, out = seen(), []
        outdir = os.path.abspath(self.cfg.get("out_dir") or "")
        for f in sorted(os.listdir(folder)):
            p = os.path.abspath(os.path.join(folder, f))
            if not f.lower().endswith(VIDEO) or p in done or not os.path.isfile(p):
                continue
            if outdir and os.path.dirname(p) == outdir and ("(" in f):
                continue                                  # (a finished video saved into the same folder)
            sz = os.path.getsize(p)
            if self.sizes.get(p) == sz and sz > 0:
                out.append(p)
            self.sizes[p] = sz
        return out

    def running(self):
        return self.thread is not None and self.thread.is_alive()

    def tick(self):
        if not self.cfg.get("on") or self.running() or self.busy():
            return None
        new = self.candidates()
        if not new:
            return None
        self.stop.clear()
        self.thread = threading.Thread(target=self._work, args=(new,), daemon=True, name="watch-folder")
        self.thread.start()
        return new

    def _work(self, paths):
        from .error_report import write
        from .errors import friendly
        outs, errs, t0 = [], [], time.time()
        for p in paths:
            if self.stop.is_set():
                break
            mark(p)                                        # (once - also when it fails)
            self.log(f"📁 Watch folder: {os.path.basename(p)} - {self.cfg.get('recipe')}…")
            try:
                outs.append(self.run_fn(p))
            except Exception as e:      # noqa
                rep = None
                try:
                    rep = write("Watch folder", p, e)
                except Exception:       # noqa
                    pass
                errs.append(dict(name=os.path.basename(p), reason=friendly(e), report=rep, video=p))
                self.log(f"📁 Watch folder: {os.path.basename(p)} failed - {friendly(e)}")
        if self.done:
            self.done(outs, errs, time.time() - t0)

    def _run(self, path):
        from . import engines, recipes
        rec = recipes.load(self.cfg["recipe"])
        return engines.run(rec["tab"], path, recipes.settings_of(rec), self.cfg.get("out_dir", ""), log=self.log,
                           stop=self.stop)
