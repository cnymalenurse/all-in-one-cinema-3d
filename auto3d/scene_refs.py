# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""🎬 A colour profile for EVERY scene (automatic colorizing, step 6).

One Reference Image for the whole film steers every scene toward the palette of one frame - a night street,
a sunny garden and a dark interior all get the colours of that one shot, so some scenes look off.
Here every scene gets its own:

  1. each scene (1 s or longer) is looked at in 3 places and its clearest frame is taken
  2. that frame is colorized with YOUR chosen colour model (the one picked in step 5; loaded once) and
     saved as a picture: "<Reference - video> - scenes/scene 012 (3-45.2 s).png" - the pictures are deleted
     when the video has finished successfully (the profiles stay)
  3. a colour profile is learned from it (16 brightness bands, like the Reference Image)
  4. scenes that look the same (shot / reverse-shot of one conversation, a set the film returns to) are
     pulled a little toward each other, so the same room and the same clothes keep the same colours
While the film is colorized with your model and style, each frame is steered toward ITS scene's profile
(blended with the film-wide one at brightnesses the scene's picture hardly has).
Saved as "<Reference - video> - scenes.json" next to the profiles."""
import json
import os
import shutil

import numpy as np
from PIL import Image

from . import color_profiles as cp

MIN_SCENE = 1.0          # seconds - shorter scenes keep the film-wide palette
MAX_REFS = 300           # most scene pictures made (the longest scenes first) - about 0.3-2 s each on a GPU
SAME_LOOK = 0.11         # signature distance below which two scenes count as the same set / shot
NEAR_LOOK = 0.20         # past MAX_REFS: a scene uses the most similar scene's profile if it is this similar
WORK_W = 768             # the frames are colorized at this width (the palette needs no more)
SCENE_WEIGHT = 0.8       # how much a scene's own profile counts against the film-wide one
SHARE = 0.35             # scenes of the same set: this much of the set's average profile


def file_for(profile_name):
    return os.path.join(cp.PROFILE_DIR, profile_name + " - scenes.json")


def signature(frame):
    """Small grey picture + brightness histogram: scenes of the same set / framing are close."""
    y = np.asarray(Image.fromarray(frame).convert("L").resize((32, 18), Image.BILINEAR), np.float32) / 255.0
    hist = np.histogram(y, bins=16, range=(0, 1))[0].astype(np.float32) / y.size
    return np.concatenate([(y - y.mean()).ravel() * 0.6, hist * 4.0, [y.mean() * 2.0]])


def _dist(a, b):
    return float(np.sqrt(((a - b) ** 2).mean()))


def _clearest(frames):
    """Index of the clearest usable frame (sharp, not dark / a fade), or None."""
    best, best_s = None, -1e9
    for i, f in enumerate(frames):
        if f is None:
            continue
        y = f.astype(np.float32).mean(2)
        mean, con = float(y.mean()), float(np.percentile(y, 98) - np.percentile(y, 2))
        sharp = float(np.abs(np.diff(y[::2, ::2], axis=1)).mean())
        s = sharp + con / 40.0 - abs(mean - 120) / 60.0 - (8 if mean < 25 or con < 30 else 0)
        if s > best_s:
            best, best_s = i, s
    return best


def _small(frame):
    h, w = frame.shape[:2]
    if w <= WORK_W:
        return frame
    return np.asarray(Image.fromarray(frame).resize((WORK_W, max(2, int(h * WORK_W / w) // 2 * 2)), Image.LANCZOS))


def model_key(settings):
    """What the scene pictures were coloured with - they are made again when you choose another model."""
    return str(getattr(settings, "model", "") or "") if settings is not None else ""


def engine(settings, log=print):
    """-> colour(gray_rgb) with YOUR chosen colour model, loaded once for every scene picture.
    The colours come out neutral (no style) - your style is applied on top while the film is colorized."""
    import copy
    import torch
    from .colorize import ColorSettings, Colorizer
    from .colorspace import DEFAULT_STYLE
    if settings is None:
        from .claude_color import NAME
        s = ColorSettings(model=NAME)
    else:
        s = copy.copy(settings)
    s.style, s.profile, s.scene_refs, s.scene_tweaks = DEFAULT_STYLE, "", "", []
    s.time_offset, s.force_gray, s.hdr = 0.0, True, 0
    if hasattr(s, "claude_fast"):
        s.claude_fast = False                 # one frame: the full model
    c = Colorizer(s, log=log)

    def colour(gray_rgb):
        x = torch.from_numpy(np.ascontiguousarray(gray_rgb)).to(c.device).permute(2, 0, 1)[None].float() / 255.0
        x = x.mean(1, keepdim=True).expand(-1, 3, -1, -1)
        c.reset()
        y = c.colorize_batch(x, [True])
        return (y[0].clamp(0, 1) * 255 + 0.5).to(torch.uint8).permute(1, 2, 0).cpu().numpy()
    return colour


def plan(scenes, frames):
    """scenes [(a,b)], frames [clearest frame or None] ->
    (own: scene indices that get their own picture - the longest MAX_REFS,
     use: {scene: scene whose profile it uses} for the rest (only when it looks like it),
     sets: [[scene indices of the same set]] among `own`)"""
    sigs = [signature(f) if f is not None else None for f in frames]
    order = [i for i in sorted(range(len(scenes)), key=lambda i: -(scenes[i][1] - scenes[i][0]))
             if sigs[i] is not None]
    own, rest = sorted(order[:MAX_REFS]), order[MAX_REFS:]
    use = {}
    for i in rest:
        d = [_dist(sigs[i], sigs[j]) for j in own]
        if d and min(d) < NEAR_LOOK:
            use[i] = own[int(np.argmin(d))]
    sets, done = [], set()
    for i in own:
        if i in done:
            continue
        grp = [i] + [j for j in own if j not in done and j != i and _dist(sigs[i], sigs[j]) < SAME_LOOK]
        done.update(grp)
        sets.append(grp)
    return own, use, sets


def _share(pals, sets):
    """The same set keeps the same colours: each profile is pulled SHARE toward its set's average."""
    for grp in sets:
        have = [k for k in grp if pals.get(k) is not None]
        if len(have) < 2:
            continue
        avg = np.mean([np.asarray(pals[k]["mean"], np.float32) for k in have], 0)
        for k in have:
            m = np.asarray(pals[k]["mean"], np.float32)
            pals[k]["mean"] = (m * (1 - SHARE) + avg * SHARE).tolist()


def folder_for(profile_name):
    return os.path.join(cp.PROFILE_DIR, profile_name + " - scenes")


def existing(profile_name, settings=None):
    """The scene profiles of this video if they were made with the same colour model, else ""."""
    fn = file_for(profile_name)
    try:
        with open(fn, encoding="utf-8") as fh:
            ok = json.load(fh).get("model", "") == model_key(settings)
        return fn if ok else ""
    except (OSError, ValueError):
        return ""


def build(path, scenes, profile_name, settings=None, log=print, status=None, stop=None, colour=None, read=None,
          sdxl=None, alternatives=None):
    """Colorize one picture of EVERY scene with your model (5: and RealVisXL, if switched on; 6: weak ones again
    with other models), keep the most natural one and learn a colour profile from each.
    Returns the .json file ("" when nothing was made).
    colour(gray_rgb) -> rgb overrides the model, sdxl(gray_rgb) -> rgb the RealVisXL step, alternatives
    [(name, make() -> colour fn)] the other models (tests); read(times) -> frames overrides ffmpeg."""
    from . import ffmpeg_io as fio
    say = status or (lambda t: None)
    scenes = [(float(a), float(b)) for a, b in scenes or [] if float(b) - float(a) >= MIN_SCENE]
    if len(scenes) < 2:
        log("🎬 Scene profiles: fewer than 2 scenes - the film-wide Reference Image is used.")
        return ""
    if read is None:
        info = fio.probe(path)
        read = lambda ts: fio.read_frames_at(info, ts, workers=6)       # noqa: E731
    # 1. the clearest of 3 frames in each scene
    say(f"Looking at {len(scenes)} scenes…")
    times = []
    for a, b in scenes:
        times += [a + (b - a) * f for f in (0.3, 0.5, 0.7)]
    frames = []
    for k in range(0, len(times), 60):
        if stop is not None and stop.is_set():
            return ""
        frames += read(times[k:k + 60])
        say(f"Looking at the scenes… {min(len(times), k + 60) * 100 // len(times)}%")
    best = []
    for i in range(len(scenes)):
        trio = frames[3 * i:3 * i + 3]
        j = _clearest(trio)
        best.append(None if j is None else _small(trio[j]))
    own, use, sets = plan(scenes, best)
    if not own:
        return ""
    model = model_key(settings) or "Claude Colorizer AI"
    log(f"🎬 Scene profiles: colorizing a picture of each of {len(own)} scenes with {model}"
        + (f" ({len(scenes) - len(own)} short scenes use the most similar scene's profile)" if use else "") + "…")
    # 2. colorize one picture per scene with your model
    colour = colour or engine(settings, log)
    pics = folder_for(profile_name)
    shutil.rmtree(pics, ignore_errors=True)
    os.makedirs(pics, exist_ok=True)
    grays, cands = {}, {}
    for n, i in enumerate(own, 1):
        if stop is not None and stop.is_set():
            return ""
        a, b = scenes[i]
        say(f"Colorizing scene {n} of {len(own)}  ({_t(a)} - {_t(b)})…")
        grays[i] = best[i].astype(np.float32).mean(2, keepdims=True).repeat(3, 2).astype(np.uint8)
        try:
            cands[i] = [(model, np.asarray(colour(grays[i]), np.uint8))]
        except Exception as e:      # noqa - e.g. a picture with no usable colour: film-wide profile there
            log(f"  scene {i + 1}: skipped ({e})")
            cands[i] = []
    colour = None
    _release()
    # 5. 🎨 RealVisXL scene pictures (best quality, slower): colours from the photo-realistic image model, laid
    #    onto the film's own brightness
    if getattr(settings, "realvis_refs", False) or sdxl is not None:
        mk = sdxl or _sdxl_engine(log)
        if mk is not None:
            for n, i in enumerate(own, 1):
                if stop is not None and stop.is_set():
                    return ""
                say(f"🎨 RealVisXL colouring scene {n} of {len(own)}…")
                try:
                    cands[i].append(("RealVisXL", np.asarray(mk(grays[i]), np.uint8)))
                except Exception as e:      # noqa
                    log(f"  🎨 RealVisXL scene pictures stopped ({type(e).__name__}: {str(e)[:80]})")
                    break
            _release(sdxl_too=True)
    # 6. weak scenes are coloured again with other models - the most natural-looking picture is kept
    if getattr(settings, "redo_weak", True) or alternatives is not None:
        weak = [i for i in own if cands[i] and _score(cands[i]) > WEAK]
        if weak:
            log(f"🔁 {len(weak)} scene picture(s) look less natural than they should - trying other colour models…")
            for name, mk in (alternatives if alternatives is not None else _alternatives(settings, log)):
                if stop is not None and stop.is_set():
                    return ""
                try:
                    fn = mk()
                except Exception as e:      # noqa
                    log(f"  {name}: not used ({type(e).__name__})")
                    continue
                for i in weak:
                    try:
                        cands[i].append((name, np.asarray(fn(grays[i]), np.uint8)))
                    except Exception:      # noqa
                        pass
                fn = None
                _release()
    # 3. the chosen picture of each scene: saved and a colour profile learned from it
    pals, chosen = {}, {}
    for i in own:
        if not cands[i]:
            pals[i] = None
            continue
        name, col = pick(cands[i])
        chosen[i] = name
        a, b = scenes[i]
        try:
            prof = cp.learn(col)
        except Exception as e:      # noqa
            log(f"  scene {i + 1}: skipped ({e})")
            pals[i] = None
            continue
        try:
            Image.fromarray(col).save(os.path.join(pics, f"scene {i + 1:03d} ({_t(a)} - {_t(b)}).png".replace(":", ".")))
        except OSError:
            pass
        pals[i] = dict(mean=prof["mean"], std=prof["std"], count=prof["count"])
    other = sum(1 for v in chosen.values() if v != model)
    if other:
        log(f"  ✓ {other} scene(s) use a more natural picture from another model ("
            + ", ".join(sorted({v for v in chosen.values() if v != model})) + ")")
    _share(pals, sets)                                 # 4. the same set keeps the same colours
    out, plist, slot = [], [], {}
    for i, (a, b) in enumerate(scenes):
        src = i if i in pals else use.get(i)
        if src is None or pals.get(src) is None:
            continue
        if src not in slot:
            slot[src] = len(plist)
            plist.append(pals[src])
        out.append([round(a, 3), round(b, 3), slot[src]])
    if not out:
        return ""
    out.sort()
    fn = file_for(profile_name)
    with open(fn, "w", encoding="utf-8") as fh:
        json.dump({"video": os.path.abspath(path), "model": model_key(settings), "scenes": out,
                   "palettes": plist}, fh)
    _CACHE.clear()
    log(f"✓ {len(plist)} scene colour profiles made ({len(out)} scenes) - pictures saved to {pics}")
    return fn


def delete_pictures(fn):
    """Delete the colorized scene pictures belonging to a scene-profile file. -> number of pictures deleted."""
    if not fn.endswith(" - scenes.json"):
        return 0
    pics = fn[:-len(".json")]
    if not os.path.isdir(pics):
        return 0
    n = sum(1 for f in os.listdir(pics) if f.lower().endswith(".png"))
    from .diskspace import remove_job_files
    remove_job_files(pics, log=lambda m: None)
    return n


# ------------------------------------------------------------------ 5 + 6: better and redone scene pictures
WEAK = 2.6               # naturalness score above which a scene picture counts as weak (lower = more natural)
PREFER = 0.35            # your chosen model is kept unless another one is at least this much more natural
REF_PROMPT = ("realistic color photograph, natural true-to-life colours, natural skin tones, film still, "
              "detailed, sharp")
REF_NEGATIVE = ("black and white, monochrome, sepia, desaturated, oversaturated, painting, illustration, cartoon, "
                "cgi, text, watermark")


def _score(cs):
    from .autocolor import naturalness
    return naturalness(cs[0][1])[0]


def pick(cands):
    """[(name, rgb)] (your model first) -> the most natural-looking (name, rgb); your model wins near-ties."""
    from .autocolor import naturalness
    scored = [(naturalness(rgb)[0], k, name, rgb) for k, (name, rgb) in enumerate(cands)]
    mine = scored[0]
    best = min(scored, key=lambda x: x[0])
    if best[1] != 0 and best[0] < mine[0] - PREFER:
        return best[2], best[3]
    return mine[2], mine[3]


def _release(sdxl_too=False):
    try:
        from .colorize import release_gpu
        release_gpu()
    except Exception:
        pass
    if sdxl_too:
        try:
            from .ai_examples import unload
            unload()
        except Exception:
            pass


def chroma_transfer(gray_rgb, gen_rgb):
    """Colours of a generated picture laid onto the ORIGINAL brightness. Where the generated picture's shapes
    moved (its brightness no longer matches), its colour counts less."""
    import cv2
    from PIL import Image as _I
    from .colorspace import lab_to_rgb, rgb_to_lab
    g = np.asarray(gray_rgb, np.float32) / 255.0
    gen = np.asarray(_I.fromarray(np.asarray(gen_rgb, np.uint8)).resize((g.shape[1], g.shape[0]), _I.LANCZOS),
                     np.float32) / 255.0
    lo = rgb_to_lab(np.ascontiguousarray(g.transpose(2, 0, 1))[None])[0]
    lg = rgb_to_lab(np.ascontiguousarray(gen.transpose(2, 0, 1))[None])[0]
    diff = cv2.GaussianBlur(np.abs(lo[0] - lg[0]).astype(np.float32), (0, 0), 3)
    w = np.exp(-(diff / 12.0) ** 2)
    out = np.stack([lo[0], lg[1] * w, lg[2] * w])
    rgb = lab_to_rgb(out[None])[0].transpose(1, 2, 0)
    return np.clip(rgb * 255 + 0.5, 0, 255).astype(np.uint8)


_SDXL = {}


def _sdxl_engine(log):
    """-> colour(gray_rgb) with RealVisXL (img2img on the black & white frame), or None when not possible."""
    try:
        from . import ai_examples as ai
        if not ai.is_downloaded():
            log("  🎨 RealVisXL scene pictures: RealVisXL is not installed (download_models.bat) - skipped")
            return None
        ai.check_pc()
        from diffusers import StableDiffusionXLImg2ImgPipeline
        import torch
        base = ai._pipe(log)
        pipe = StableDiffusionXLImg2ImgPipeline.from_pipe(base)
    except Exception as e:      # noqa
        log(f"  🎨 RealVisXL scene pictures not possible here ({type(e).__name__}: {str(e)[:80]})")
        return None
    from PIL import Image as _I

    def colour(gray_rgb):
        h, w = gray_rgb.shape[:2]
        sc = min(1.0, 1024 / max(h, w))
        W, H = max(64, int(w * sc) // 64 * 64), max(64, int(h * sc) // 64 * 64)
        im = _I.fromarray(gray_rgb).resize((W, H), _I.LANCZOS)
        with torch.inference_mode():
            out = pipe(prompt=REF_PROMPT, negative_prompt=REF_NEGATIVE, image=im, strength=0.5, guidance_scale=4.5,
                       num_inference_steps=24, generator=torch.Generator("cpu").manual_seed(1234)).images[0]
        return chroma_transfer(gray_rgb, np.asarray(out.convert("RGB")))
    log("  🎨 RealVisXL colours each scene's picture (best quality, about 10-20 s a scene)")
    return colour


def _alternatives(settings, log):
    """Other installed colour models to try on weak scenes: [(name, make() -> colour fn)]."""
    import copy
    from . import colorize as cz
    from .claude_color import NAME
    mine = model_key(settings)
    names = [NAME] + [n for n in cz.COLOR_MODELS if n.startswith(("DDColor-L", "DDColor Artistic", "DeOldify Stable"))]
    out = []
    for n in names:
        if n == mine:
            continue
        try:
            if n != NAME and cz.model_path(n, download=False) is None:
                continue
        except Exception:      # noqa
            continue
        s2 = copy.copy(settings) if settings is not None else cz.ColorSettings()
        s2.model = n
        out.append((n, lambda s2=s2: engine(s2, log)))
    return out[:3]


def _t(sec):
    sec = float(sec)
    return f"{int(sec // 60)}:{sec % 60:04.1f}"


# ------------------------------------------------------------------ used while colorizing
_CACHE = {}


def load(fn, base=None):
    """-> (starts np.array, ends, palette index per scene, [profile dicts]) with each palette blended with the
    film-wide one (base, a color_profiles.load dict) band by band where the scene had few pixels."""
    key = (fn, id(base))
    if key in _CACHE:
        return _CACHE[key]
    with open(fn, encoding="utf-8") as fh:
        d = json.load(fh)
    pals = []
    for p in d["palettes"]:
        if p is None:
            pals.append(None)
            continue
        mean, std = np.asarray(p["mean"], np.float32), np.asarray(p["std"], np.float32)
        cnt = np.asarray(p.get("count", [1e6] * len(mean)), np.float32)
        if base is not None:
            w = (SCENE_WEIGHT * np.clip(cnt / 400.0, 0, 1))[:, None]
            mean = mean * w + base["mean"] * (1 - w)
            std = std * w + base["std"] * (1 - w)
        pals.append(dict(mean=mean.astype(np.float32), std=std.astype(np.float32), bands=len(mean)))
    sc = d["scenes"]
    res = (np.array([s[0] for s in sc], np.float64), np.array([s[1] for s in sc], np.float64),
           [int(s[2]) for s in sc], pals)
    _CACHE.clear()
    _CACHE[key] = res
    return res


def palette_at(table, t):
    """The palette dict for film time t (seconds), or None (-> the film-wide one)."""
    starts, ends, idx, pals = table
    k = int(np.searchsorted(starts, t, side="right")) - 1
    if 0 <= k < len(starts) and t < ends[k]:
        return pals[idx[k]]
    return None
