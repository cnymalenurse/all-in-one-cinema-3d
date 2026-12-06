# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""🧠 Learning engines for every tab - the program gets better the more each tab is used.

Every tab (🧹 Restore, 🎨 Colorize, 🔍 Upscale, 🔊 Audio, ✨ All-in-One, 🎬 3D, 📦 Final step) has its own engine.
After every job it learns three things, and they are used the next time:
  1. ⏱ SPEED - how fast this PC really is for that tab, model and picture size (honest time estimates; shared per
     graphics card with everyone who opts in, so a new PC knows its speed before its first job).
  2. 🎯 YOUR CHOICES - what 🔍 Smart analyse recommended for the film and what you finally used. When you keep
     changing a setting the same way for the same kind of film (e.g. stronger clean-up on grainy black & white
     films), the recommendation changes with you - only after 3 similar films agree, and it always says why.
     A film you process again in the same tab counts once: your newest choice wins.
  3. ✓ RESULTS - jobs that worked or failed per model on this PC, and how close files came to the size you chose.
And one 🎞 FILM MEMORY shared by all tabs: what every film is (resolution, black & white, grain, animation, sound
...) and what each tab already did to it - also for the files a tab made from it. So the next tab knows the film
was already restored / colorized / upscaled, and says so instead of doing it twice.

Saved in settings\\tab_learning.json (in every learning backup and in the 🧠 brain file). With 🤝 shared learning on,
the speeds and the choice patterns (numbers per kind of film - never film names, never pictures) are shared, and
everyone's come back with the 🌐 community learning (_community_tabs.json)."""
import hashlib
import json
import math
import os
import threading
import time

from .config import FOLDERS

TABS = {"restore": "🧹 Restore", "color": "🎨 Colorize", "upscale": "🔍 Upscale", "audio": "🔊 Audio",
        "allinone": "✨ All-in-One", "3d": "🎬 3D", "finish": "📦 Final step", "photos": "🖼 AI Photos"}
MIN_AGREE = 3             # similar films that must agree before a recommendation changes
AGREE = 2 / 3             # ... and the share of them that must agree
NEAR = 0.6                # how similar a film must be (distance in the film-kind space)
KEEP_CHOICES = 400        # per tab
KEEP_FILMS = 3000
COMMUNITY_MIN = 20        # community: at least this many films of that kind
COMMUNITY_SHARE = 0.5     # community changes are made half as strong as your own
_LOCK = threading.RLock()
_DATA = {}


def _file():
    return os.path.join(FOLDERS["settings"], "tab_learning.json")


def community_file():
    from .claude_color import EX_DIR
    return os.path.join(EX_DIR, "_community_tabs.json")


def load():
    with _LOCK:
        if _DATA.get("_path") == _file():
            return _DATA["d"]
        try:
            with open(_file(), encoding="utf-8") as f:
                d = json.load(f)
        except Exception:       # noqa
            d = {}
        for k in ("speed", "choices", "results", "films", "outputs"):
            d.setdefault(k, {})
        _DATA.update(_path=_file(), d=d)
        return d


def save():
    d = load()
    p = _file()
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with _LOCK:
        tmp = p + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(d, f, separators=(",", ":"))
        os.replace(tmp, p)


def reset_cache():
    with _LOCK:
        _DATA.clear()


# ------------------------------------------------------------------ 🎞 film memory (shared by every tab)
def film_id(path):
    """The same film keeps its id when it is moved or renamed (size + first and last 64 kB)."""
    try:
        st = os.stat(path)
        h = hashlib.sha1(str(st.st_size).encode())
        with open(path, "rb") as f:
            h.update(f.read(65536))
            if st.st_size > 131072:
                f.seek(-65536, 2)
                h.update(f.read(65536))
        return h.hexdigest()[:16]
    except OSError:
        return hashlib.sha1(os.path.basename(str(path)).encode()).hexdigest()[:16]


def kind_of(a):
    """What kind of film this is, as numbers (from 🔍 Smart analyse) - the same for every tab."""
    if not a:
        return {}
    up = a.get("upscale") or {}
    try:
        from .smart import _true_h
        h = float(_true_h(a) or a.get("height") or 0)
    except Exception:       # noqa
        h = float(a.get("height") or 0)
    out = {"h": round(min(2.5, h / 1080.0), 3) if h else 0.0,
           "bw": 1.0 if a.get("bw") else 0.0,
           "anime": 1.0 if up.get("model") == "anime" else 0.0,
           "noisy": 1.0 if float(up.get("denoise") or 0) >= 0.5 else (0.5 if float(up.get("denoise") or 0) >= 0.3
                                                                      else 0.0),
           "shake": round(min(2.0, float(a.get("shake") or 0)), 3),
           "long": round(min(3.0, float(a.get("duration") or 0) / 3600.0), 3),
           "sound": 1.0 if a.get("audio") else 0.0}
    au = a.get("audio") if isinstance(a.get("audio"), dict) else {}
    for k in ("hum", "hiss", "clicks", "clip", "clipping"):
        v = au.get(k)
        if isinstance(v, (int, float)) and math.isfinite(v):
            out["a_" + k] = round(float(min(5.0, max(0.0, v))), 3)
    return out


def bucket(kind):
    """A coarse film kind (for sharing): e.g. 'bw1|an0|no1|h576'."""
    h = kind.get("h", 0) * 1080
    hb = "h480" if h <= 500 else "h576" if h <= 620 else "h720" if h <= 800 else "h1080" if h <= 1200 else "h4k"
    return f"bw{int(kind.get('bw', 0))}|an{int(kind.get('anime', 0))}|no{int(round(kind.get('noisy', 0) * 2))}|{hb}"


def remember_film(path, a=None, tab=None, settings=None, output=None):
    """Write down what the film is and what a tab did to it (and that `output` came from it)."""
    d = load()
    fid = film_id(path)
    fid = d["outputs"].get(fid, {}).get("from", fid) if isinstance(d["outputs"].get(fid), dict) else fid
    f = d["films"].setdefault(fid, {"name": os.path.basename(str(path)), "kind": {}, "tabs": {}, "first": time.time()})
    if a:
        f["kind"] = kind_of(a)
    if tab:
        f["tabs"][tab] = {"when": time.strftime("%Y-%m-%d"), "settings": _small(settings)}
    f["last"] = time.time()
    if output and os.path.exists(output):
        d["outputs"][film_id(output)] = {"from": fid, "tab": tab}
    if len(d["films"]) > KEEP_FILMS:                 # the oldest films are forgotten first
        for k in sorted(d["films"], key=lambda k: d["films"][k].get("last", 0))[:len(d["films"]) - KEEP_FILMS]:
            d["films"].pop(k, None)
    return fid


def film(path):
    """Everything known about this film (also when `path` is a file a tab made from it): kind + done tabs."""
    d = load()
    fid = film_id(path)
    seen, done, kind = set(), {}, {}
    while fid and fid not in seen:
        seen.add(fid)
        f = d["films"].get(fid)
        if f:
            kind = kind or f.get("kind") or {}
            for t, v in f.get("tabs", {}).items():
                done.setdefault(t, v)
        o = d["outputs"].get(fid)
        fid = o.get("from") if isinstance(o, dict) else None
    return {"kind": kind, "done": done}


def _small(settings):
    try:
        s = settings.to_dict() if hasattr(settings, "to_dict") else dict(settings or {})
    except Exception:       # noqa
        return {}
    return {k: v for k, v in s.items() if isinstance(v, (bool, int, float, str)) and not str(k).startswith("_")
            and len(str(v)) <= 60}


# ------------------------------------------------------------------ ⏱ speed
def _sig(tab, settings, height):
    m = settings.get("model", "") if isinstance(settings, dict) else getattr(settings, "model", "")
    m = str(m or "")[:40]
    hb = "h480" if height <= 500 else "h576" if height <= 620 else "h720" if height <= 800 else \
        "h1080" if height <= 1200 else "h4k"
    return f"{tab}|{m}|{hb}"


def gpu_name():
    try:
        from . import hardware
        return str(hardware.detect().name or "")[:60]
    except Exception:       # noqa
        return ""


def eta(tab, settings, film_s, height=1080):
    """Seconds this PC is expected to need (None = not known yet). Own speed first, else everyone's on this card."""
    sp = load()["speed"].get(_sig(tab, settings, height))
    if sp and sp.get("secs", 0) > 0 and sp.get("film_s", 0) > 0:
        return film_s * sp["secs"] / sp["film_s"]
    c = load_community().get("speed", {}).get(gpu_name() + "|" + _sig(tab, settings, height))
    if c and c.get("secs", 0) > 0 and c.get("film_s", 0) > 0:
        return film_s * c["secs"] / c["film_s"]
    return None


# ------------------------------------------------------------------ the engine: after every job
def _get(settings, key, default=None):
    if isinstance(settings, dict):
        return settings.get(key, default)
    return getattr(settings, key, default)


def record_job(tab, source, settings, seconds, ok=True, output="", film_s=0.0, analysis=None, recommended=None,
               quality=None):
    """🧠 One finished (or failed) job of a tab -> speed, choices, results and the film memory. Never fails a job."""
    try:
        d = load()
        a = analysis
        if a is None:
            try:
                from .speedups import cached
                a = cached(source)
            except Exception:       # noqa
                a = None
        kind = kind_of(a) if a else (film(source).get("kind") or {})
        height = float(kind.get("h", 1.0)) * 1080 if kind else 1080.0
        # 1. ⏱ speed
        if ok and seconds > 1 and film_s > 0:
            s = d["speed"].setdefault(_sig(tab, settings, height), {"film_s": 0.0, "secs": 0.0, "n": 0})
            w = 0.8 if s["n"] >= 5 else 1.0                 # newer jobs count more (drivers, updates)
            s["film_s"], s["secs"], s["n"] = s["film_s"] * w + film_s, s["secs"] * w + seconds, s["n"] + 1
        # 2. 🎯 choices: what was recommended for this kind of film and what you used
        if ok and kind:
            rec = recommended
            if rec is None and a:
                try:
                    from .smart import _for_tab
                    rec = _for_tab(_smart_tab(tab), a)[0]
                except Exception:       # noqa
                    rec = None
            used = _small(settings)
            if rec:
                diff = {k: used[k] for k, v in rec.items() if k in used and not str(k).startswith("_")
                        and isinstance(v, (bool, int, float, str)) and _differs(v, used[k])}
                same = [k for k, v in rec.items() if k in used and not _differs(v, used[k])]
                lst = d["choices"].setdefault(tab, [])
                fid = film_id(source)
                lst[:] = [c for c in lst if c.get("film") != fid]      # the same film again: newest choice wins
                lst.append({"film": fid, "kind": kind, "rec": {k: rec[k] for k in diff},
                            "used": diff, "same": same, "t": int(time.time())})
                del lst[:-KEEP_CHOICES]
        # 3. ✓ results
        r = d["results"].setdefault(tab, {})
        m = str(_get(settings, "model", "") or "")[:40] or "-"
        e = r.setdefault(m, {"ok": 0, "failed": 0, "size_n": 0, "size_err": 0.0})
        e["ok" if ok else "failed"] += 1
        if ok and quality is not None:                    # 🎯 e.g. the final step's quality score
            e["q_n"] = e.get("q_n", 0) + 1
            e["q_sum"] = e.get("q_sum", 0.0) + float(quality)
        tgt = _get(settings, "target_size_gb", None)
        if ok and output and tgt and os.path.exists(output):
            got = os.path.getsize(output) / 1e9
            if float(tgt) > 0:
                e["size_n"] += 1
                e["size_err"] += abs(got - float(tgt)) / float(tgt)
        remember_film(source, a, tab if ok else None, settings, output if ok else None)
        save()
        return True
    except Exception as exc:
        raise RuntimeError("Could not record tab learning: {}".format(exc)) from exc


def _smart_tab(tab):
    return {"colorize": "color"}.get(tab, tab)


def _differs(a, b):
    if isinstance(a, bool) or isinstance(b, bool):
        return bool(a) != bool(b)
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(float(a) - float(b)) > max(0.02, 0.02 * abs(float(a)))
    return str(a) != str(b)


def _dist(k1, k2):
    keys = set(k1) | set(k2)
    return math.sqrt(sum((float(k1.get(k, 0)) - float(k2.get(k, 0))) ** 2 for k in keys) / max(1, len(keys)) * 4)


# ------------------------------------------------------------------ the engine: before a job
def adjust(tab, a, o, why, path=None):
    """Change 🔍 Smart analyse's recommendation `o` with what this tab learned (yours first, then everyone's).
    Adds plain-English reasons to `why`. -> list of the settings that were changed."""
    try:
        kind = kind_of(a)
        if not kind:
            return []
        changed = []
        lst = [c for c in load()["choices"].get(tab, []) if _dist(c["kind"], kind) <= NEAR]
        for k, rec in list(o.items()):
            if str(k).startswith("_") or not isinstance(rec, (bool, int, float, str)):
                continue
            votes = [c for c in lst if k in c["used"] or k in c.get("same", [])]
            if len(votes) >= MIN_AGREE:
                new = _agreed(k, rec, votes)
                if new is not None:
                    o[k] = new
                    changed.append(k)
                    why.append(f"🧠 Learned: for films like this you set {_label(k)} to {_fmt(new)} "
                               f"({_n_agree(k, new, votes)} of {len(votes)} similar films) - recommended "
                               f"{_fmt(rec)}.")
                continue
            com = load_community().get("choices", {}).get(f"{tab}|{bucket(kind)}|{k}")
            new = _community(rec, com)
            if new is not None:
                o[k] = new
                changed.append(k)
                why.append(f"🧠 Learned from everyone's films of this kind: {_label(k)} {_fmt(new)} "
                           f"(recommended {_fmt(rec)}).")
        if path:
            done = film(path).get("done", {})
            if tab in done:
                why.append(f"🎞 This film was already done in {TABS.get(tab, tab)} on {done[tab].get('when')} - "
                           "running it again is usually not needed.")
            others = [TABS.get(t, t) for t in done if t != tab]
            if others:
                why.append("🎞 Already done to this film: " + ", ".join(others) + ".")
        return changed
    except Exception:       # noqa  (learning never breaks a recommendation)
        return []


def _agreed(k, rec, votes):
    vals = [c["used"][k] if k in c["used"] else rec for c in votes]
    if isinstance(rec, bool):
        yes = sum(1 for v in vals if bool(v))
        if yes / len(vals) >= AGREE and not rec:
            return True
        if (len(vals) - yes) / len(vals) >= AGREE and rec:
            return False
        return None
    if isinstance(rec, (int, float)) and not isinstance(rec, bool):
        deltas = sorted(float(v) - float(c["rec"].get(k, rec)) if k in c["used"] else 0.0
                        for v, c in zip(vals, votes))
        med = deltas[len(deltas) // 2]
        if abs(med) < max(0.02, 0.02 * abs(float(rec))):
            return None
        same_way = sum(1 for x in deltas if x * med > 0) / len(deltas)
        if same_way < AGREE:
            return None
        new = float(rec) + med
        return int(round(new)) if isinstance(rec, int) else round(new, 3)
    top = max(set(map(str, vals)), key=lambda v: sum(1 for x in vals if str(x) == v))
    if top != str(rec) and sum(1 for x in vals if str(x) == top) / len(vals) >= AGREE:
        return next(x for x in vals if str(x) == top)
    return None


def _n_agree(k, new, votes):
    n = 0
    for c in votes:
        v = c["used"].get(k, c["rec"].get(k))
        if v is None:
            continue
        if isinstance(new, (int, float)) and not isinstance(new, bool):
            n += abs(float(v) - float(new)) <= max(0.05, 0.25 * abs(float(new) - float(c["rec"].get(k, new) or 0)))
        else:
            n += str(v) == str(new)
    return max(n, MIN_AGREE)


def _community(rec, com):
    """Everyone's films of this kind: {"n", "same", "sum", "vals": {value: n}} -> a new value or None."""
    if not com or com.get("n", 0) < COMMUNITY_MIN:
        return None
    n = com["n"]
    if isinstance(rec, bool) or isinstance(rec, str):
        vals = com.get("vals") or {}
        if not vals:
            return None
        top, cnt = max(vals.items(), key=lambda kv: kv[1])
        if top != str(rec) and cnt / n >= 0.7:
            if isinstance(rec, bool):
                return top == "True"
            return top
        return None
    if isinstance(rec, (int, float)):
        changed = n - com.get("same", 0)
        if changed / n < 0.7 or changed < COMMUNITY_MIN:
            return None
        mean = com.get("sum", 0.0) / max(1, changed)
        if abs(mean) < max(0.02, 0.02 * abs(float(rec))):
            return None
        new = float(rec) + mean * COMMUNITY_SHARE
        return int(round(new)) if isinstance(rec, int) else round(new, 3)
    return None


def _label(k):
    return str(k).replace("_", " ")


def _fmt(v):
    if isinstance(v, bool):
        return "on" if v else "off"
    if isinstance(v, float):
        return f"{v:.0%}" if 0 <= v <= 1.0 else f"{v:g}"
    return str(v)


# ------------------------------------------------------------------ 🤝 sharing (numbers only)
def share_tables():
    """What is shared: speeds per graphics card + tab + model + size, and choice patterns per tab + film kind."""
    d = load()
    gpu = gpu_name()
    speed = {f"{gpu}|{k}": {"film_s": round(v["film_s"], 1), "secs": round(v["secs"], 1), "n": int(v["n"])}
             for k, v in d["speed"].items() if v.get("n")}
    choices = {}
    for tab, lst in d["choices"].items():
        for c in lst:
            b = bucket(c["kind"])
            for k in set(c["used"]) | set(c.get("same", [])):
                e = choices.setdefault(f"{tab}|{b}|{k}", {"n": 0, "same": 0, "sum": 0.0, "vals": {}})
                e["n"] += 1
                if k in c["used"]:
                    v, r = c["used"][k], c["rec"].get(k)
                    if isinstance(v, (int, float)) and not isinstance(v, bool) and isinstance(r, (int, float)):
                        e["sum"] += float(v) - float(r)
                    else:
                        e["vals"][str(v)] = e["vals"].get(str(v), 0) + 1
                else:
                    e["same"] += 1
    return {"speed": speed, "choices": choices}


def tables_delta(now, last):
    """Only what is new since the last share (never counted twice)."""
    out = {"speed": {}, "choices": {}}
    ls, lc = (last or {}).get("speed", {}), (last or {}).get("choices", {})
    for k, v in (now or {}).get("speed", {}).items():
        o = ls.get(k, {})
        dn = v["n"] - o.get("n", 0)
        if dn > 0:
            out["speed"][k] = {"film_s": max(0.0, v["film_s"] - o.get("film_s", 0.0)),
                               "secs": max(0.0, v["secs"] - o.get("secs", 0.0)), "n": dn}
    for k, v in (now or {}).get("choices", {}).items():
        o = lc.get(k, {})
        dn = v["n"] - o.get("n", 0)
        if dn > 0:
            vals = {x: c - o.get("vals", {}).get(x, 0) for x, c in v.get("vals", {}).items()}
            out["choices"][k] = {"n": dn, "same": max(0, v["same"] - o.get("same", 0)),
                                 "sum": v["sum"] - o.get("sum", 0.0), "vals": {x: c for x, c in vals.items() if c > 0}}
    return out


def validate_tables(t):
    """A shared table from somebody else: right shape, sane numbers - else ValueError."""
    if not isinstance(t, dict) or set(t) - {"speed", "choices"}:
        raise ValueError("tab learning: not a valid table")
    sp, ch = t.get("speed", {}), t.get("choices", {})
    if not isinstance(sp, dict) or not isinstance(ch, dict) or len(sp) > 2000 or len(ch) > 20000:
        raise ValueError("tab learning: too big")
    for k, v in sp.items():
        if not isinstance(k, str) or len(k) > 160 or not isinstance(v, dict):
            raise ValueError("tab learning: bad speed")
        n, fs, se = v.get("n"), v.get("film_s"), v.get("secs")
        if not (isinstance(n, int) and 0 < n <= 10000 and all(isinstance(x, (int, float)) and math.isfinite(x)
                                                                and 0 <= x <= 1e8 for x in (fs, se))):
            raise ValueError("tab learning: bad speed numbers")
        if se > 0 and fs / se > 1000:
            raise ValueError("tab learning: impossible speed")
    for k, v in ch.items():
        if not isinstance(k, str) or len(k) > 160 or k.count("|") < 2 or not isinstance(v, dict):
            raise ValueError("tab learning: bad choice")
        n, same, s = v.get("n"), v.get("same", 0), v.get("sum", 0.0)
        if not (isinstance(n, int) and 0 < n <= 100000 and isinstance(same, int) and 0 <= same <= n and
                isinstance(s, (int, float)) and math.isfinite(s) and abs(s) <= n * 1e4):
            raise ValueError("tab learning: bad choice numbers")
        vals = v.get("vals", {})
        if not isinstance(vals, dict) or len(vals) > 40 or any(
                not isinstance(x, str) or len(x) > 60 or not isinstance(c, int) or c < 0 or c > n
                for x, c in vals.items()):
            raise ValueError("tab learning: bad choice values")
    return t


def combine_tables(base, add):
    """Everyone's tables added together."""
    base = base or {"speed": {}, "choices": {}}
    for k, v in add.get("speed", {}).items():
        e = base["speed"].setdefault(k, {"film_s": 0.0, "secs": 0.0, "n": 0})
        e["film_s"] += v["film_s"]
        e["secs"] += v["secs"]
        e["n"] += v["n"]
    for k, v in add.get("choices", {}).items():
        e = base["choices"].setdefault(k, {"n": 0, "same": 0, "sum": 0.0, "vals": {}})
        e["n"] += v["n"]
        e["same"] += v.get("same", 0)
        e["sum"] += v.get("sum", 0.0)
        for x, c in v.get("vals", {}).items():
            e["vals"][x] = e["vals"].get(x, 0) + c
    return base


_COM = {}


def load_community():
    p = community_file()
    try:
        mt = os.path.getmtime(p)
    except OSError:
        return {}
    if _COM.get("mt") != (p, mt):
        try:
            with open(p, encoding="utf-8") as f:
                _COM.update(mt=(p, mt), d=validate_tables(json.load(f)))
        except Exception:       # noqa
            _COM.update(mt=(p, mt), d={})
    return _COM.get("d") or {}


def save_community(t):
    p = community_file()
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p + ".tmp", "w", encoding="utf-8") as f:
        json.dump(t, f, separators=(",", ":"))
    os.replace(p + ".tmp", p)
    _COM.clear()


# ------------------------------------------------------------------ for the window
def summary():
    """[(tab, plain words)] - what each tab's engine learned so far."""
    d = load()
    rows = []
    for tab, name in TABS.items():
        jobs = sum(e["ok"] + e["failed"] for e in d["results"].get(tab, {}).values())
        sp = [v for k, v in d["speed"].items() if k.startswith(tab + "|")]
        ch = d["choices"].get(tab, [])
        bits = [f"{jobs} job(s)"]
        if sp:
            fs, se = sum(v["film_s"] for v in sp), sum(v["secs"] for v in sp)
            if se:
                bits.append(f"speed known ({fs / se:.2f}x real time)")
        if ch:
            bits.append(f"{len(ch)} film(s) of your choices")
        rows.append((name, ", ".join(bits) if jobs or ch else "nothing learned yet"))
    rows.append(("🎞 Film memory", f"{len(d['films'])} film(s) known to every tab"))
    return rows
