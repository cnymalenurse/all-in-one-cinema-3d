# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""🌙 Hard-example mining for the overnight fine-tuning.

Training on random pictures spends most of the time on pictures the colour model already colours well. Here the
pictures it gets WRONG are practised more often:
  * the 📊 colour benchmark's hardest real photos (largest colour error) count 3x,
  * frames of your approved films count 1.5x (the kind of pictures it really has to colour),
  * 🩺 frames whose colour repair you KEPT count 3x - the right colours exactly where it went wrong,
  * and while it trains, every picture's own error is followed: pictures that keep coming out wrong are chosen up
    to 4x as often, pictures it has mastered half as often.
Half of the pictures are still chosen completely at random, so nothing is forgotten. The 10 % test pictures are
never trained on, and the fine-tuned model is still only used when the test pictures really come out better."""
import json
import os
import random

HARD_X = 3.0          # benchmark's hardest photos
FILM_X = 1.5          # frames of approved films
FIX_X = 3.0           # 🩺 repaired frames you kept: exactly where the AI went wrong
RANDOM_SHARE = 0.5    # this share of picks is plain random
LOSS_MIN, LOSS_MAX = 0.5, 4.0
EMA = 0.7             # how quickly a picture's remembered error follows its newest one


def benchmark_hard(path=None):
    """Names of the benchmark's hardest photos (from its last run), or an empty set."""
    try:
        from .colour_bench import TUNING_FILE
        with open(path or TUNING_FILE, encoding="utf-8") as f:
            d = json.load(f)
        names = d.get("hard") or [w.get("photo") for w in d.get("worst") or []]
        return {str(n) for n in names if n}
    except (OSError, ValueError, ImportError, AttributeError):
        return set()


class Picker:
    def __init__(self, paths, hard=None, seed=0, random_share=RANDOM_SHARE):
        self.paths = list(paths)
        self.rng = random.Random(seed)
        self.random_share = random_share
        hard = benchmark_hard() if hard is None else set(hard)
        self.base = []
        for p in self.paths:
            n = os.path.basename(p)
            w = 1.0
            if n in hard:
                w *= HARD_X
            if n.startswith("film_"):
                w *= FILM_X
            if n.startswith("fix_"):
                w *= FIX_X
            self.base.append(w)
        self.hard_n = sum(1 for p in self.paths if os.path.basename(p) in hard)
        self.loss = {}

    def _weights(self):
        if not self.loss:
            return self.base
        mean = sum(self.loss.values()) / len(self.loss)
        out = []
        for p, w in zip(self.paths, self.base):
            r = self.loss.get(p)
            if r is not None and mean > 0:
                w *= min(LOSS_MAX, max(LOSS_MIN, r / mean))
            out.append(w)
        return out

    def pick(self):
        if not self.paths:
            raise ValueError("no training pictures")
        if self.rng.random() < self.random_share:
            return self.rng.choice(self.paths)
        return self.rng.choices(self.paths, weights=self._weights(), k=1)[0]

    def report(self, path, loss):
        """The error of one training picture (after it was used)."""
        try:
            v = float(loss)
        except (TypeError, ValueError):
            return
        old = self.loss.get(path)
        self.loss[path] = v if old is None else EMA * v + (1 - EMA) * old
