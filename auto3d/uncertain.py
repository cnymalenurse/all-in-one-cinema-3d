# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""🎯 Unsure scenes first - Claude Colorizer AI asks you about the scenes it is least sure of.

While a film is coloured, Claude Colorizer AI combines several colour models. Where they agree, the colours are
almost always right; where they disagree (a dress one model makes blue and another red) the colours are a guess.
That disagreement is measured on every frame and kept per second of the film (a tiny file, no pictures). In step 10
(👍 / 👎 the scenes) the scenes with the most disagreement are shown FIRST and marked 🎯, so the 10-20 minutes of
looking that you spend go where they help most - and what you rate there teaches the program the most.
Only numbers are kept: no pictures, nothing leaves the PC."""
import json
import os
import re

import numpy as np

from .config import FOLDERS

TOP = 20                 # scenes shown first (marked 🎯)
MIN_UNSURE = 0.12        # a scene must be at least this unsure to be marked (0 = all models agree, 1 = no agreement)
KEEP_FILMS = 60          # files kept (oldest removed)


def folder():
    return os.path.join(FOLDERS["logs"], "unsure")


def _key(path):
    base = os.path.splitext(os.path.basename(path or ""))[0]
    base = re.sub(r"\s*\((before colour repair|colour repaired)\)\s*$", "", base, flags=re.I)
    return re.sub(r"[^\w .()-]", "_", base).strip() or "film"


def file_for(output_path):
    return os.path.join(folder(), _key(output_path) + ".json")


class Recorder:
    """Per-second mean uncertainty of the frames coloured (frame number -> film second via fps)."""

    def __init__(self, fps=24.0):
        self.fps = float(fps or 24.0)
        self.sums = {}

    def add(self, frame_no, value):
        if value is None:
            return
        v = float(value)
        if not np.isfinite(v):
            return
        s = int(frame_no / self.fps)
        t = self.sums.setdefault(s, [0.0, 0])
        t[0] += min(max(v, 0.0), 1.0)
        t[1] += 1

    def table(self):
        return {s: t[0] / t[1] for s, t in self.sums.items() if t[1]}

    def save_part(self, part_path):
        """Kept beside a finished block of the film, so a resumed job still knows its earlier blocks."""
        if not self.sums:
            return
        try:
            with open(part_path + ".unsure.json", "w", encoding="utf-8") as f:
                json.dump({str(k): round(v, 4) for k, v in self.table().items()}, f)
        except OSError:
            pass


def finish(part_files, output_path, log=None):
    """Join the blocks' uncertainty into one file for the finished film -> the table, or {}."""
    table = {}
    for p in part_files:
        try:
            with open(p + ".unsure.json", encoding="utf-8") as f:
                for k, v in json.load(f).items():
                    table[int(k)] = float(v)
        except (OSError, ValueError):
            continue
    if not table:
        return {}
    try:
        os.makedirs(folder(), exist_ok=True)
        with open(file_for(output_path), "w", encoding="utf-8") as f:
            json.dump({str(k): round(v, 4) for k, v in sorted(table.items())}, f)
        _trim()
        if log:
            hi = sum(1 for v in table.values() if v >= MIN_UNSURE)
            log(f"🎯 Colour certainty measured - {hi} second(s) where the colour models disagreed are shown first "
                "in step 10.")
    except OSError:
        pass
    return table


def _trim():
    try:
        fs = sorted((os.path.join(folder(), f) for f in os.listdir(folder()) if f.endswith(".json")),
                    key=os.path.getmtime)
        for f in fs[:-KEEP_FILMS]:
            os.remove(f)
    except OSError:
        pass


def load(output_path):
    """{second: uncertainty} of a finished film, or {}."""
    try:
        with open(file_for(output_path), encoding="utf-8") as f:
            return {int(k): float(v) for k, v in json.load(f).items()}
    except (OSError, ValueError):
        return {}


def score(table, a, b):
    """Mean uncertainty of the film from a to b seconds (None = not measured)."""
    vals = [v for s, v in table.items() if a - 0.5 <= s < b]
    return float(np.mean(vals)) if vals else None


def order(parts, table, top=TOP, min_unsure=MIN_UNSURE):
    """-> (new order of part indices, set of 🎯 indices). The 🎯 scenes come first (most unsure first), the rest
    stay in film order."""
    n = len(parts)
    if not table or n < 2:
        return list(range(n)), set()
    sc = [(score(table, a, b), i) for i, (a, b) in enumerate(parts)]
    cand = sorted(((s, i) for s, i in sc if s is not None and s >= min_unsure), reverse=True)
    flagged = [i for _, i in cand[:min(top, max(1, n // 2))]]
    fs = set(flagged)
    return flagged + [i for i in range(n) if i not in fs], fs
