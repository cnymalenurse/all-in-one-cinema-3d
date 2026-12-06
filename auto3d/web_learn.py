# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""🌐 Learn from the web - Claude Colorizer AI studies freely licensed colour photos without keeping them.

Each photo is fetched into memory only (never saved to the disk), checked (a real colour photo that is clear enough:
sharp, not shaken, well exposed, not hazy, not grainy, not blocky - photo_quality.py), learned
from - skin colours, colours by brightness / texture / height in the picture, the colours of each kind of thing -
and forgotten. What is learned is added to a small knowledge file (fixed-size colour tables: about 10 KB per
category, whatever the number of photos).

Five categories, each learned until it is good enough:
  • it has studied at least MIN_PHOTOS photos, and
  • the last SETTLE_WINDOW photos changed its colour knowledge by less than SETTLE_CHANGE (1 %), checked every
    CHECK_EVERY photos - then the category is "learned" and stops,
  • or MAX_PHOTOS (safety cap) is reached.
All web-learning files together never grow beyond MAX_TOTAL_MB (5 MB); in practice they stay well under 1 MB.

Sources: Wikimedia Commons and Openverse (official APIs, free licences only - the same as the example-photo
downloader). Stop and start any time: everything learned is kept and it continues where it stopped."""
import csv
import hashlib
import io
import json
import os
import time

import numpy as np

MIN_PHOTOS = 500
CHECK_EVERY = 50
SETTLE_WINDOW = 300          # photos
SETTLE_CHANGE = 0.01         # 1 %
MAX_PHOTOS = 5000            # per category
MAX_TOTAL_MB = 5.0
GAP_S = 0.25                 # pause between pictures - be gentle with the servers

MAIN = ["people", "clothing", "objects", "places", "animals"]
# 🎞 decades: real colour photos OF that time (Kodachrome / Ektachrome): its clothes, cars, paint, streets - used for
# films of that decade (era.py), on top of the general knowledge
DECADES = ["1930s", "1940s", "1950s", "1960s", "1970s", "1980s"]
ERA_CATS = [f"era_{d}" for d in DECADES]
CATS = MAIN + ERA_CATS
NAMES = {"people": "Faces & skin", "clothing": "Clothing", "objects": "Objects", "places": "Places & landscapes",
         "animals": "Animals & sea life", **{f"era_{d}": f"{d} colour photos" for d in DECADES}}
ERA_MIN = 300                # decades: fewer real colour photos exist - settled sooner
DECADE_MIN_USE = 30          # a decade's knowledge is used from this many photos on


def _dir():
    from .claude_color import EX_DIR
    d = os.path.join(EX_DIR, "_web_learning")
    os.makedirs(d, exist_ok=True)
    return d


ERA_THINGS = ["street", "fashion", "family", "car", "kitchen", "living room", "store", "diner", "portrait",
              "city", "train station", "beach", "wedding", "farm", "kodachrome", "slide", "advertisement", "house"]


def queries(cat):
    """What to search for, per category (varied, so the photos cover many kinds of people / things)."""
    from . import ai_examples as ai
    from . import example_download as ed
    if cat.startswith("era_"):
        d = cat[4:]
        return [f"{d} {t} color photograph" for t in ERA_THINGS]
    if cat == "people":
        return list(ed.PEOPLE)
    if cat == "objects":
        return list(ed.OBJECTS)
    if cat == "places":
        return [f"{b} photo" for b, _ in ai.PLACES]
    if cat == "animals":
        return [f"{a} photo" for a, _ in ai.ANIMALS]
    base = ["dress", "suit and tie", "coat", "uniform", "knitted sweater", "denim jacket", "silk blouse", "kimono",
            "sari", "tweed jacket", "evening gown", "wedding dress", "leather jacket", "school uniform", "overalls",
            "raincoat", "hat", "scarf", "military uniform", "folk costume", "nurse uniform", "chef uniform",
            "cowboy clothing", "1950s fashion", "1940s fashion", "vintage clothing", "plaid shirt", "polka dot dress"]
    return [f"{b} fashion photo" for b in base]


# ------------------------------------------------------------------ the knowledge (small, fixed size)
class Knowledge:
    """One colour table (claude_color.Learned) per category + how far each category is."""

    def __init__(self):
        from .claude_color import Learned
        self.tables = {c: Learned() for c in CATS}
        self.state = {c: {"photos": 0, "checked": 0, "history": [], "done": "", "q": 0, "offset": None,
                          "coll": 0, "refused": {}} for c in CATS}
        self.seen = set()            # 8-byte hashes of the pages already studied

    # ---- files
    @staticmethod
    def paths():
        d = _dir()
        return (os.path.join(d, "knowledge.npz"), os.path.join(d, "progress.json"), os.path.join(d, "seen.bin"),
                os.path.join(d, "sources.csv"))

    @classmethod
    def load(cls):
        k = cls()
        kn, pr, sn, _ = cls.paths()
        try:
            d = np.load(kn)
            for c in CATS:
                t = k.tables[c]
                for f in ("obj_sum", "obj_n", "skin_sum", "skin_n", "grp"):
                    key = f"{c}__{f}"
                    if key in d and d[key].shape == getattr(t, f).shape:
                        setattr(t, f, d[key].astype(np.float64))
        except Exception:       # noqa
            pass
        try:
            with open(pr, encoding="utf-8") as f:
                st = json.load(f)
            for c in CATS:
                k.state[c].update(st.get(c, {}))
        except Exception:       # noqa
            pass
        try:
            raw = open(sn, "rb").read()
            k.seen = {raw[i:i + 8] for i in range(0, len(raw) - len(raw) % 8, 8)}
        except OSError:
            pass
        return k

    def save(self):
        kn, pr, sn, _ = self.paths()
        arrs = {}
        for c, t in self.tables.items():
            for f in ("obj_sum", "obj_n", "skin_sum", "skin_n", "grp"):
                arrs[f"{c}__{f}"] = getattr(t, f).astype(np.float32)
        tmp = kn + ".tmp.npz"
        np.savez_compressed(tmp, **arrs)
        os.replace(tmp, kn)
        with open(pr + ".tmp", "w", encoding="utf-8") as f:
            json.dump(self.state, f)
        os.replace(pr + ".tmp", pr)
        with open(sn + ".tmp", "wb") as f:
            f.write(b"".join(sorted(self.seen)))
        os.replace(sn + ".tmp", sn)

    @classmethod
    def size_mb(cls):
        return sum(os.path.getsize(p) for p in cls.paths() if os.path.exists(p)) / 1024 ** 2

    # ---- progress
    def percent(self, c):
        s = self.state[c]
        if s["done"]:
            return 100
        settled = 0.0
        h = s["history"]
        if h:
            settled = max(0.0, min(1.0, SETTLE_CHANGE / max(h[-1], 1e-9)))
        need = ERA_MIN if c.startswith("era_") else MIN_PHOTOS
        return int(min(99, 100 * (0.5 * min(1.0, s["photos"] / need) + 0.5 * settled)))

    def era_percent(self):
        return int(sum(self.percent(c) for c in ERA_CATS) / len(ERA_CATS))

    def summary(self):
        return " · ".join([f"{NAMES[c]} {self.percent(c)}%" for c in MAIN] + [f"Decades {self.era_percent()}%"])

    def all_done(self):
        return all(self.state[c]["done"] for c in CATS)

    def total(self):
        """Everything learned from the web as one colour table (added to what the example folders teach)."""
        from .claude_color import Learned
        x = Learned()
        for c, t in self.tables.items():
            if c not in MAIN:
                continue                              # (decade knowledge is used only for films of that decade)
            x.obj_sum = x.obj_sum + t.obj_sum
            x.obj_n = x.obj_n + t.obj_n
            x.skin_sum = x.skin_sum + t.skin_sum
            x.skin_n = x.skin_n + t.skin_n
            x.grp = x.grp + t.grp
        people = self.state["people"]["photos"]
        x.photos = (people, sum(self.state[c]["photos"] for c in MAIN) - people)
        return x

    def decade(self, d):
        """The colour table learned from real colour photos of decade d ("1950s"), or None."""
        c = f"era_{d}"
        if c not in self.tables or self.state[c]["photos"] < DECADE_MIN_USE:
            return None
        t = self.tables[c]
        t.photos = (0, self.state[c]["photos"])
        return t


def fingerprint(t):
    """The colour knowledge of one table as numbers (typical colour per bin, weighted) - to see how much it changes."""
    n = t.obj_n
    mean = t.obj_sum[..., :2] / np.maximum(n, 1)[..., None]
    sk = t.skin_sum / np.maximum(t.skin_n, 1)[..., None]
    g = t.grp[..., :2] / np.maximum(t.grp[..., 3], 1)[..., None]
    return mean, n, sk, t.skin_n, g, t.grp[..., 3]


def change(before, after):
    """Relative change of the colour knowledge between two fingerprints (0.01 = 1 %)."""
    tot, wsum = 0.0, 0.0
    for (m0, n0), (m1, n1) in (((before[0], before[1]), (after[0], after[1])),
                               ((before[2], before[3]), (after[2], after[3])),
                               ((before[4], before[5]), (after[4], after[5]))):
        w = np.minimum(n0, n1)
        if w.sum() <= 0:
            continue
        d = np.hypot(*np.moveaxis(m1 - m0, -1, 0))
        scale = np.maximum(np.hypot(*np.moveaxis(m1, -1, 0)), 5.0)          # chroma, at least 5 ab units
        tot += float((d / scale * w).sum())
        wsum += float(w.sum())
    return tot / wsum if wsum else 1.0


# ------------------------------------------------------------------ the learner
class WebLearner:
    def __init__(self, log=print, progress=None, stop=None, api=None, ov_api=None, fetch=None, faces=None, seg=None,
                 gap=GAP_S):
        from . import example_download as ed
        self.log, self.progress, self.stop = log, progress, stop
        self.api = api or ed.API
        self.ov_api = ov_api if ov_api is not None else (ed.OV_API if self.api == ed.API else None)
        self.fetch = fetch or ed._get
        self.k = Knowledge.load()
        self._faces, self._seg = faces, seg
        self.gap = gap

    def _faces_ok(self):
        if self._faces is None:
            try:
                from .claude_color import Faces
                self._faces = Faces(self.log)
            except Exception:       # noqa
                self._faces = False
        return self._faces or None

    def _segm(self):
        if self._seg is None:
            try:
                from .claude_color import _seg_for_learning
                self._seg = _seg_for_learning(self.log) or False
            except Exception:       # noqa
                self._seg = False
        return self._seg or None

    def _candidates(self, cat):
        """The next search results for this category (continues where the last run stopped)."""
        from . import example_download as ed
        s = self.k.state[cat]
        qs = queries(cat)
        colls = [c for c in ed.COLLECTIONS if c != ed.OPENVERSE or self.ov_api]
        for _ in range(len(qs) * len(colls) + 1):
            if s["coll"] >= len(colls):
                return []
            q = qs[s["q"] % len(qs)]
            coll = colls[s["coll"]]
            try:
                if coll == ed.OPENVERSE:
                    cands, nxt = ed.search_openverse(q, s["offset"] or 1, self.ov_api)
                else:
                    cands, nxt = ed.search(q, coll, s["offset"] or 0, self.api)
            except Exception as e:      # noqa
                self.log(f"  (search '{q}' failed: {type(e).__name__})")
                if coll == ed.OPENVERSE and "429" in str(e):
                    self.ov_api = None
                cands, nxt = [], None
            s["offset"] = None
            s["q"] += 1                                   # next time: the next search term (variety)
            if s["q"] % len(qs) == 0:
                s["coll"] += 1                            # every term done in this collection: the next one
            if cands:
                return cands
        return []

    def _learn_one(self, cat, c):
        from PIL import Image
        from . import example_download as ed
        from .claude_color import Learned, rgb_to_lab
        h = hashlib.sha1((c.get("page") or c.get("url", "")).encode()).digest()[:8]
        if h in self.k.seen or not c.get("url"):
            return False
        self.k.seen.add(h)
        try:
            im = Image.open(io.BytesIO(self.fetch(c["url"])))       # in memory only - never written to disk
            im.load()
        except Exception:       # noqa
            return False
        if not ed.is_colour(im) or not ed.is_photo(im):
            self._refuse(cat, "not a colour photo")
            return False
        from .photo_quality import REASONS, check            # 🔎 clear enough to learn colours from?
        ok, why = check(im.convert("RGB"))
        if not ok:
            self._refuse(cat, REASONS.get(why, why))
            return False
        im = im.convert("RGB")
        im.thumbnail((512, 512))
        rgb = np.asarray(im, np.float32) / 255.0
        t = self.k.tables[cat]
        if cat == "people":
            if not t.add_people(rgb, self._faces_ok()):
                return False                              # no face found: not a people photo after all
        else:
            t.add_objects(rgb)
        seg = self._segm()
        if seg is not None:
            try:
                lab = rgb_to_lab(rgb)
                gray = (np.clip(lab[..., 0] / 100, 0, 1) * 255).astype(np.uint8)
                t.grp += Learned.group_stats(lab, seg.groups(gray, 128))
            except Exception:       # noqa
                pass
        self._credit(cat, c)
        del im, rgb
        return True

    def _refuse(self, cat, why):
        r = self.k.state[cat].setdefault("refused", {})
        r[why] = r.get(why, 0) + 1

    def refused_text(self, cat):
        r = self.k.state[cat].get("refused") or {}
        return ", ".join(f"{n} {w}" for w, n in sorted(r.items(), key=lambda x: -x[1])[:5])

    def _credit(self, cat, c):
        """Which page each studied photo came from (compact; at most 1 MB)."""
        p = Knowledge.paths()[3]
        new = not os.path.exists(p)
        if not new and os.path.getsize(p) > 1024 ** 2:
            return
        with open(p, "a", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["category", "license", "source"])
            w.writerow([cat, c.get("license", ""), (c.get("page") or "")[:160]])

    def _check(self, cat, before):
        """Every CHECK_EVERY photos: how much did the knowledge change? -> settled?"""
        s, t = self.k.state[cat], self.k.tables[cat]
        now = fingerprint(t)
        if before is not None:
            s["history"] = (s["history"] + [change(before, now)])[-20:]
        win = max(1, SETTLE_WINDOW // CHECK_EVERY)
        recent = s["history"][-win:]
        need = ERA_MIN if cat.startswith("era_") else MIN_PHOTOS
        if s["photos"] >= need and len(recent) >= win and sum(recent) < SETTLE_CHANGE:
            s["done"] = "learned"
            self.log(f"  ✓ {NAMES[cat]}: learned enough from {s['photos']} photos (the last {SETTLE_WINDOW} "
                     f"changed it by {100 * sum(recent):.2f} %).")
        elif s["photos"] >= MAX_PHOTOS:
            s["done"] = "cap"
            self.log(f"  ✓ {NAMES[cat]}: {MAX_PHOTOS} photos studied (the safety limit).")
        return now

    def run(self, cats=None):
        """Learn until every category is done, the user stops, or the size limit is reached."""
        cats = [c for c in (cats or CATS) if not self.k.state[c]["done"]]
        if not cats:
            self.log("🌐 Claude Colorizer AI has already learned enough from the web in every category.")
            return self.k
        self.log("🌐 Learning from freely licensed web photos (looked at in memory only - nothing is saved): "
                 + self.k.summary())
        last_save = time.time()
        for cat in cats:
            s = self.k.state[cat]
            before = fingerprint(self.k.tables[cat])
            since = 0
            empty = 0
            while not s["done"]:
                if self.stop is not None and self.stop.is_set():
                    self.k.save()
                    self.log("🌐 Stopped - everything learned so far is kept: " + self.k.summary())
                    return self.k
                cands = self._candidates(cat)
                if not cands:
                    empty += 1
                    if empty > 2:
                        s["done"] = "no more photos"
                        self.log(f"  {NAMES[cat]}: no more new photos found ({s['photos']} studied).")
                        break
                    continue
                empty = 0
                for c in cands:
                    if self.stop is not None and self.stop.is_set() or s["done"]:
                        break
                    s["checked"] += 1
                    if self._learn_one(cat, c):
                        s["photos"] += 1
                        since += 1
                        if self.progress:
                            self.progress(cat, self.k.percent(cat), s["photos"])
                        if since >= CHECK_EVERY:
                            before = self._check(cat, before)
                            since = 0
                    if self.gap:
                        time.sleep(self.gap)
                    if time.time() - last_save > 30:
                        self.k.save()
                        last_save = time.time()
                        if Knowledge.size_mb() > MAX_TOTAL_MB:
                            self.log(f"🌐 The web-learning files reached {MAX_TOTAL_MB:.0f} MB - stopping here.")
                            for c2 in CATS:
                                self.k.state[c2]["done"] = self.k.state[c2]["done"] or "size limit"
                            break
            self.k.save()
            if self.refused_text(cat):
                self.log(f"  🔎 {NAMES[cat]}: photos not clear enough to learn from, skipped: {self.refused_text(cat)}")
        self.log("🌐 " + ("Finished - " if self.k.all_done() else "") + self.k.summary()
                 + f" · knowledge files {Knowledge.size_mb() * 1024:.0f} KB")
        return self.k


def knowledge():
    """Everything learned from the web (one colour table) + restored folder knowledge from a 💾 backup + what
    🗜 deleted photos taught, or None."""
    kn = Knowledge.paths()[0]
    x = Knowledge.load().total() if os.path.exists(kn) else None
    for rf in (os.path.join(_dir(), "restored_folder_knowledge.npz"), os.path.join(_dir(), "absorbed_knowledge.npz")):
        if not rf or not os.path.exists(rf):
            continue
        try:
            from .learn_backup import load_learned
            r = load_learned(rf)
        except Exception:       # noqa
            continue
        if x is None:
            x = r
        else:
            for f in ("obj_sum", "obj_n", "skin_sum", "skin_n", "grp"):
                setattr(x, f, getattr(x, f) + getattr(r, f))
            x.photos = (x.photos[0] + r.photos[0], x.photos[1] + r.photos[1])
    return x if x is not None and sum(x.photos) else None


def era_knowledge(era_name):
    """🎞 For a film of this era (era.py name, e.g. "1950s (Technicolor / Eastmancolor)"): what was learned from real
    colour photos of that decade, or None."""
    if not era_name:
        return None
    d = era_name[:5]
    if d not in DECADES:
        return None
    try:
        if not os.path.exists(Knowledge.paths()[0]):
            return None
        return Knowledge.load().decade(d)
    except Exception:       # noqa
        return None


ERA_WEIGHT = 2.0             # a film's own decade counts this much more than the general knowledge


def with_era(learned, era_name, log=print):
    """learned + (ERA_WEIGHT x) the decade's knowledge -> a new table (the original is not changed)."""
    t = era_knowledge(era_name)
    if t is None or learned is None:
        return learned
    from .claude_color import Learned
    m = Learned()
    for f in ("obj_sum", "obj_n", "skin_sum", "skin_n", "grp"):
        setattr(m, f, getattr(learned, f) + ERA_WEIGHT * getattr(t, f))
    m.photos = learned.photos
    log(f"  🎞 + what Claude Colorizer AI learned from {t.photos[1]} real colour photos of the {era_name[:5]}")
    return m


def reset():
    """Forget everything learned from the web."""
    for p in Knowledge.paths() + (os.path.join(_dir(), "restored_folder_knowledge.npz"),):
        if os.path.exists(p):
            os.remove(p)
