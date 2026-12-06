# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""🌙 Overnight fine-tuning: DDColor Tiny learns the colours of the films you approved.

DDColor Tiny colours every frame between the key frames in ⚡ Fast mode (inside 🤖 Claude Colorizer AI). Fine-tuning
teaches it the colours of your approved films - the look of all colour models combined, your repairs, your scene
ratings and Claude Colorizer AI's learning - so the in-between frames match the key frames better.

  • Training pictures: when automatic colorizing finishes, 40 good frames (no colour defects) of each approved film
    are kept as 512x512 pictures (models\\colorize\\finetune\\data, at most DATA_MAX - about 80 MB), plus the real
    (not AI) example photos that are in the People / Objects folders at that moment.
  • Training: on the graphics card (NVIDIA, 6 GB+), mixed precision, only DDColor Tiny's colour decoder learns (its
    picture-understanding part stays as it is - safer, and small enough for an 8 GB laptop GPU). Small steps.
  • Safe: 10 % of the pictures are never trained on - they test the result. The fine-tuned model is only used when
    it colours those test pictures clearly better than before AND not paler; otherwise it is thrown away and
    DDColor Tiny stays as it was. One switch turns the fine-tuned model off again at any time.
  • Overnight: with 🌙 switched on, it starts by itself when the PC has been idle for 15 minutes between 11 pm and
    7 am (the program must be open, nothing else running) and stops at 7 am or as soon as you use the PC -
    where it stopped is kept and it carries on the next night. ▶ Fine-tune now starts it at once.
  • DDColor Tiny's trainable weights (220 MB, Apache-2.0) are downloaded once, only when you start fine-tuning -
    never while colorizing."""
import hashlib
import json
import os
import random
import threading
import time

import numpy as np

SIZE = 512
DATA_MAX = 1000                # training pictures kept (newest films first)
PER_FILM = 40
MIN_PICTURES = 120             # fewer: nothing to fine-tune yet
NEW_FOR_RETRAIN = 40           # overnight: only when at least this many new pictures arrived since the last time
MIN_GAIN = 0.03                # the test pictures must be coloured >= 3 % better
MAX_PALER = 0.08               # ... and not more than 8 % paler
NIGHT = (23, 7)
IDLE_MIN = 15
LR = 2e-5
STEPS_PER_RUN = 3000
EVAL_EVERY = 500
MIN_TUNED_BYTES = 1_000_000     # a real fine-tuned DDColor Tiny is ~110 MB
_LOCK = threading.Lock()


def tune_dir():
    from .colorize import COLOR_DIR
    d = os.path.join(COLOR_DIR, "finetune")
    os.makedirs(d, exist_ok=True)
    return d


def data_dir():
    d = os.path.join(tune_dir(), "data")
    os.makedirs(d, exist_ok=True)
    return d


def base_path():
    return os.path.join(tune_dir(), "ddcolor_paper_tiny.pth")


def _dir_no_create():
    from .colorize import COLOR_DIR
    return os.path.join(COLOR_DIR, "finetune")


def tuned_path():
    return os.path.join(_dir_no_create(), "ddcolor_tiny_tuned.pth")


def _work_path():
    return os.path.join(_dir_no_create(), "work.pt")


# ------------------------------------------------------------------ settings / state
def _settings_file():
    from .config import FOLDERS
    return os.path.join(FOLDERS["settings"], "finetune.json")


def settings():
    try:
        with open(_settings_file(), encoding="utf-8") as f:
            d = json.load(f)
    except Exception:       # noqa
        d = {}
    return {"use": bool(d.get("use", True)), "overnight": bool(d.get("overnight", False)),
            "last": d.get("last") or {}, "trained_on": int(d.get("trained_on", 0) or 0),
            "added": int(d.get("added", 0) or 0),
            "history": list(d.get("history") or [])[-20:]}


def set_settings(**kw):
    d = settings()
    d.update(kw)
    os.makedirs(os.path.dirname(_settings_file()), exist_ok=True)
    with open(_settings_file() + ".tmp", "w", encoding="utf-8") as f:
        json.dump(d, f, indent=1)
    os.replace(_settings_file() + ".tmp", _settings_file())


def use_tuned():
    """The fine-tuned DDColor Tiny, if there is one and it is switched on (else None)."""
    p = tuned_path()
    return p if settings()["use"] and os.path.exists(p) and os.path.getsize(p) > MIN_TUNED_BYTES else None


def pictures():
    from .colorize import COLOR_DIR
    d = os.path.join(COLOR_DIR, "finetune", "data")       # (looking creates no folder)
    if not os.path.isdir(d):
        return []
    return sorted(os.path.join(d, f) for f in os.listdir(d) if f.lower().endswith(".jpg"))


def summary():
    s = settings()
    n = len(pictures())
    last = s["last"]
    if os.path.exists(tuned_path()):
        st = "fine-tuned model ready" + (" and in use" if s["use"] else " (switched off)")
    else:
        st = "not fine-tuned yet"
    txt = f"🌙 {n} training picture(s) from your films · {st}"
    if last:
        txt += f" · last run {last.get('date', '')}: {last.get('result', '')}"
    return txt


# ------------------------------------------------------------------ training pictures
def _square(rgb):
    import cv2
    h, w = rgb.shape[:2]
    k = SIZE / min(h, w)
    im = cv2.resize(rgb, (max(SIZE, int(round(w * k))), max(SIZE, int(round(h * k)))), interpolation=cv2.INTER_AREA)
    h, w = im.shape[:2]
    y, x = (h - SIZE) // 2, (w - SIZE) // 2
    return im[y:y + SIZE, x:x + SIZE]


def _write(rgb, name):
    import cv2
    p = os.path.join(data_dir(), name)
    cv2.imwrite(p, cv2.cvtColor(_square(rgb), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
    return p


def _trim():
    """Keep the newest DATA_MAX pictures."""
    ps = pictures()
    if len(ps) <= DATA_MAX:
        return
    ps.sort(key=lambda p: os.path.getmtime(p))
    for p in ps[:len(ps) - DATA_MAX]:
        try:
            os.remove(p)
        except OSError:
            pass


def _colourful(rgb):
    import cv2
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    return float(np.hypot(lab[..., 1] - 128, lab[..., 2] - 128).mean())


def add_picture(rgb, name):
    """🩺 One repaired frame you kept (a lesson where the AI went wrong) as a fine-tuning picture."""
    _write(rgb, name)
    _trim()
    set_settings(added=settings()["added"] + 1)


def collect_from_film(path, report=None, log=print, reader=None):
    """Keep PER_FILM good frames of an approved film (no colour defects, not the titles / credits). -> count"""
    from . import ffmpeg_io as fio
    info = fio.probe(path)
    dur, fps = float(info.duration or 0), float(info.fps or 24.0)
    if dur < 20:
        return 0
    flags = (report or {}).get("flags") or []
    tag = hashlib.sha1(os.path.basename(path).encode("utf-8", "ignore")).hexdigest()[:10]
    n = 0
    for i in range(PER_FILM):
        t = dur * (0.06 + 0.88 * (i + 0.5) / PER_FILM)
        fi = int(t * fps)
        if any(flags[j] for j in range(max(0, fi - 2), min(len(flags), fi + 3))):
            continue                                     # 🩺 a frame that needed a repair: not a good example
        fr = reader(path, t) if reader else fio.read_frame_at(info, t)
        if fr is None or fr.mean() < 18 or fr.mean() > 240 or _colourful(fr) < 3:
            continue                                     # black / white / colourless frames teach nothing
        _write(fr, f"film_{tag}_{i:02d}.jpg")
        n += 1
    _trim()
    if n:
        set_settings(added=settings()["added"] + n)          # 🌙 new pictures since the last fine-tuning
        log(f"🌙 {n} frame(s) of {os.path.basename(path)} kept for overnight fine-tuning.")
    return n


def _real_photos(limit=300):
    """Real (not AI) colour photos of People / Objects as extra training pictures (read, not copied)."""
    try:
        from .ai_examples import is_generated
        from .claude_color import example_photos
        people, objects = example_photos()
        ps = [p for p in people + objects if not is_generated(p)]
        random.Random(7).shuffle(ps)
        return ps[:limit]
    except Exception:       # noqa
        return []


# ------------------------------------------------------------------ the training
def _lab_pair(path):
    """-> (gray rgb input (3,S,S) 0..1, ab target (2,S,S)) like DDColor's own pipeline."""
    import cv2
    im = cv2.imread(path, cv2.IMREAD_COLOR)
    if im is None:
        return None
    rgb = _square(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)).astype(np.float32) / 255.0
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    g = np.concatenate([lab[..., :1], np.zeros_like(lab[..., 1:])], -1)
    gray = cv2.cvtColor(g, cv2.COLOR_LAB2RGB)
    return gray.transpose(2, 0, 1).copy(), lab[..., 1:].transpose(2, 0, 1).copy()


def split(paths):
    """A fixed 10 % test set (by file name) - never trained on."""
    test = [p for p in paths if int(hashlib.md5(os.path.basename(p).encode()).hexdigest(), 16) % 10 == 0]
    tset = set(test)
    return [p for p in paths if p not in tset], test


def evaluate(net, test, device, size=SIZE, half=False):
    """(mean colour error, mean colourfulness) of the net on the test pictures."""
    import torch
    import torch.nn.functional as F
    err, chroma, n = 0.0, 0.0, 0
    net.eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=half):
        for p in test:
            pr = _lab_pair(p)
            if pr is None:
                continue
            x = torch.from_numpy(pr[0])[None].to(device)
            y = torch.from_numpy(pr[1])[None].to(device)
            if size != SIZE:
                x = F.interpolate(x, size=(size, size), mode="area")
                y = F.interpolate(y, size=(size, size), mode="area")
            o = net(x).float()
            err += float((o - y).abs().mean())
            chroma += float(torch.sqrt(o[:, 0] ** 2 + o[:, 1] ** 2).mean())
            n += 1
    return (err / max(n, 1), chroma / max(n, 1))


def ready(log=print):
    """(ok, why not) - can fine-tuning run on this PC now?"""
    n = len(pictures())
    if n < MIN_PICTURES:
        return False, (f"{n} training picture(s) so far - fine-tuning starts from {MIN_PICTURES} "
                       f"(each film colorized with ✨ Auto colorize adds up to {PER_FILM}).")
    try:
        import torch
        if not torch.cuda.is_available():
            return False, "fine-tuning needs an NVIDIA graphics card (it would take weeks on the processor)."
        gb = torch.cuda.get_device_properties(0).total_memory / 2 ** 30
        if gb < 5.5:
            return False, f"fine-tuning needs a graphics card with 6 GB or more (this one has {gb:.0f} GB)."
    except Exception as e:      # noqa
        return False, f"PyTorch is not ready ({type(e).__name__})."
    return True, ""


def get_base(log=print):
    """DDColor Tiny's trainable weights - downloaded once, when fine-tuning starts (never while colorizing)."""
    p = base_path()
    if os.path.exists(p) and os.path.getsize(p) > 100_000_000:
        return p
    from .color_torch import DDCOLOR_TINY
    from .hfget import hf_file
    log(f"🌙 DDColor Tiny's trainable weights (~{DDCOLOR_TINY['size_gb'] * 1000:.0f} MB, Apache-2.0) are "
        "downloaded once…")
    return hf_file(DDCOLOR_TINY["repo"], DDCOLOR_TINY["file"], p, log=log, what="DDColor Tiny (trainable)")


def train(log=print, progress=None, stop=None, until=None, device=None, size=SIZE, steps=STEPS_PER_RUN,
          make_net=None, batch=None):
    """One fine-tuning run. Stops at `until` (time.time()) / `stop` and keeps its place for the next run.
    Returns "better" (the new model is used), "not better" (thrown away), "stopped" (carries on next time)."""
    import torch
    import torch.nn.functional as F
    if not _LOCK.acquire(blocking=False):
        return "busy"
    try:
        tune_dir()                                       # (its folder, for the work / result files)
        stop = stop or threading.Event()
        dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        half = dev.type == "cuda"
        if make_net is None:
            from .color_torch import build, load_weights

            def make_net():
                start = tuned_path() if os.path.exists(tuned_path()) else get_base(log)
                return load_weights(build("convnext-t"), start, "DDColor Tiny")
        net = make_net().float().to(dev)
        for p in net.encoder.parameters():               # the picture-understanding part stays as it is
            p.requires_grad_(False)
        params = [p for p in net.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=LR, weight_decay=1e-4)
        scaler = torch.amp.GradScaler("cuda", enabled=half)
        film = pictures()
        trainp, test = split(film)
        trainp = trainp + _real_photos()
        if batch is None:
            try:
                from . import sysprofile
                vb = float(getattr(sysprofile.get(), "vram_budget", 0) or 0)
            except Exception:       # noqa
                vb = 0.0
            batch = 2 if vb >= 6.5 or not half else 1
        accum = max(1, 4 // batch)
        work = _work_path()
        step, base_err = 0, None
        if os.path.exists(work):                         # 🌙 carry on where the last night stopped
            try:
                ck = torch.load(work, map_location="cpu", weights_only=False)
                old_test = [os.path.join(data_dir(), n) for n in ck.get("test", [])]
                if old_test and all(os.path.exists(p) for p in old_test):     # the same test pictures
                    net.load_state_dict(ck["net"], strict=False)
                    opt.load_state_dict(ck["opt"])
                    step, base_err, test = int(ck["step"]), tuple(ck["base"]), old_test
                    keep = set(old_test)
                    trainp = [p for p in film if p not in keep] + _real_photos()
                    log(f"🌙 Carrying on the fine-tuning from step {step}.")
            except Exception:       # noqa
                step, base_err = 0, None
        if base_err is None:
            base_err = evaluate(net, test, dev, size, half)
            log(f"🌙 Fine-tuning DDColor Tiny on {len(trainp)} pictures ({len(test)} kept apart to test it) - "
                f"colour error before: {base_err[0]:.2f}")
        rng = random.Random(step)
        from .hard_examples import Picker
        picker = Picker(trainp, seed=step)                # 🌙 the pictures it gets wrong are practised more
        if picker.hard_n:
            log(f"🌙 {picker.hard_n} of the benchmark's hardest photos are practised more often.")
        net.train()
        net.encoder.eval()
        t0, done_reason = time.time(), "finished"
        while step < steps:
            if stop.is_set() or (until and time.time() >= until):
                done_reason = "stopped"
                break
            opt.zero_grad(set_to_none=True)
            for _ in range(accum):
                xs, ys, used = [], [], []
                while len(xs) < batch:
                    pth = picker.pick()
                    pr = _lab_pair(pth)
                    if pr is None:
                        continue
                    used.append(pth)
                    x, y = pr
                    if rng.random() < 0.5:
                        x, y = x[:, :, ::-1].copy(), y[:, :, ::-1].copy()
                    xs.append(x)
                    ys.append(y)
                x = torch.from_numpy(np.stack(xs)).to(dev)
                y = torch.from_numpy(np.stack(ys)).to(dev)
                if size != SIZE:
                    x = F.interpolate(x, size=(size, size), mode="area")
                    y = F.interpolate(y, size=(size, size), mode="area")
                with torch.autocast("cuda", dtype=torch.float16, enabled=half):
                    o = net(x)
                per = (o.float() - y).abs().mean(dim=tuple(range(1, y.dim())))
                for pth, v in zip(used, per.detach().cpu().tolist()):
                    picker.report(pth, v)
                loss = per.mean() / accum
                scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt)
            scaler.update()
            step += 1
            if progress:
                try:
                    progress(stage="🌙 Fine-tuning DDColor Tiny", fraction=step / steps)
                except InterruptedError:                 # stopped while paused (🛡 too hot): keep the place
                    stop.set()
            if step % EVAL_EVERY == 0 or step == steps:
                torch.save({"net": net.state_dict(), "opt": opt.state_dict(), "step": step, "base": list(base_err),
                            "test": [os.path.basename(p) for p in test]}, work)
                net.train()
                net.encoder.eval()
        if done_reason == "stopped":
            torch.save({"net": net.state_dict(), "opt": opt.state_dict(), "step": step, "base": list(base_err),
                        "test": [os.path.basename(p) for p in test]}, work)
            log(f"🌙 Fine-tuning paused at step {step} of {steps} - it carries on next time.")
            _record("paused", step)
            return "stopped"
        err = evaluate(net, test, dev, size, half)
        gain = 1 - err[0] / max(base_err[0], 1e-6)
        paler = 1 - err[1] / max(base_err[1], 1e-6)
        try:
            os.remove(work)
        except OSError:
            pass
        if gain >= MIN_GAIN and paler <= MAX_PALER:
            sd = {k: (v.half() if v.is_floating_point() else v) for k, v in net.state_dict().items()}
            tmp = tuned_path() + ".tmp"
            torch.save(sd, tmp)
            os.replace(tmp, tuned_path())
            msg = f"better: colour error {base_err[0]:.2f} → {err[0]:.2f} ({gain:.0%} better) - now used"
            log(f"🌙 Fine-tuning done - {msg} for the frames between key frames.")
            _record(msg, step, trained_on=settings()["added"])
            return "better"
        why = (f"only {gain:.0%} better" if gain < MIN_GAIN else f"{paler:.0%} paler colours")
        msg = f"not used ({why}) - DDColor Tiny stays as it was"
        log(f"🌙 Fine-tuning done - {msg}.")
        _record(msg, step, trained_on=settings()["added"])
        return "not better"
    finally:
        _LOCK.release()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:       # noqa
            pass


def _record(result, step, trained_on=None):
    s = settings()
    last = {"date": time.strftime("%Y-%m-%d %H:%M"), "result": result, "step": step}
    kw = {"last": last, "history": (s["history"] + [last])[-20:]}
    if trained_on is not None:
        kw["trained_on"] = trained_on
    set_settings(**kw)


def forget():
    """🗑 The fine-tuned model and its unfinished work are deleted (training pictures stay)."""
    for p in (tuned_path(), _work_path()):
        try:
            os.remove(p)
        except OSError:
            pass


# ------------------------------------------------------------------ overnight
def idle_minutes():
    """Minutes since the last keyboard / mouse use (Windows); elsewhere: a large number."""
    try:
        import ctypes

        class LII(ctypes.Structure):
            _fields_ = [("cbSize", ctypes.c_uint), ("dwTime", ctypes.c_uint)]
        li = LII()
        li.cbSize = ctypes.sizeof(LII)
        if ctypes.windll.user32.GetLastInputInfo(ctypes.byref(li)):
            return (ctypes.windll.kernel32.GetTickCount() - li.dwTime) / 60000.0
    except Exception:       # noqa
        pass
    return 1e9


def is_night(t=None):
    h = time.localtime(t or time.time()).tm_hour
    a, b = NIGHT
    return h >= a or h < b


def night_end(t=None):
    """time.time() of the next 7 am."""
    lt = time.localtime(t or time.time())
    end = time.mktime((lt.tm_year, lt.tm_mon, lt.tm_mday, NIGHT[1], 0, 0, 0, 0, -1))
    if lt.tm_hour >= NIGHT[1]:
        end += 24 * 3600
    return end


def should_start(busy=False, now=None, idle=None):
    """🌙 Overnight: switched on, night, PC idle, nothing else running, enough new pictures."""
    s = settings()
    if not s["overnight"] or busy or _LOCK.locked():
        return False
    if not is_night(now):
        return False
    if (idle if idle is not None else idle_minutes()) < IDLE_MIN:
        return False
    n = len(pictures())
    if n < MIN_PICTURES:
        return False
    if os.path.exists(_work_path()):
        return True                                       # unfinished from an earlier night
    return s["added"] - s["trained_on"] >= NEW_FOR_RETRAIN or not os.path.exists(tuned_path())
