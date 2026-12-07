# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""🔍 Smart analyse: look at a video once and choose the best settings for EVERY tab.

One analysis (cached per file) measures:
  picture  - real resolution, grain/noise, compression blocks, contrast, animation vs live action,
             black & white or colour, interlacing, frame rate, camera shake
  sound    - mains hum, hiss, clicks, clipping, number of channels
From that each tab gets its own recommendation (see for_tab), always with plain-English reasons."""
import importlib.util
import os
import threading

from . import ffmpeg_io as fio

_CACHE, _LOCK = {}, threading.Lock()
SHAKY = 0.45      # % of frame width; below this a shot is treated as steady (moving objects aren't shake)


def analyse(path, log=None, fresh=False):
    key = (path, os.path.getmtime(path), os.path.getsize(path))
    with _LOCK:
        if not fresh and key in _CACHE:
            return _CACHE[key]
    try:                                        # ⚡ analysed before (also in an earlier session): no new analysis
        from .speedups import cached
        a = None if fresh else cached(path)
    except Exception:       # noqa
        a = None
    if a and a.get("summary"):
        if log:
            log(f"🔍 {os.path.basename(path)}: {a['summary']} (saved analysis)")
        with _LOCK:
            _CACHE[key] = a
        return a
    info = fio.probe(path)
    a = dict(path=path, width=info.width, height=info.height, fps=float(info.fps), duration=info.duration,
             interlaced=bool(info.interlaced), hdr=bool(info.hdr), has_audio=bool(info.has_audio))
    from .upscale_auto import recommend
    a["upscale"] = recommend(path)                                   # resolution, grain, blocks, cartoon …
    try:
        from .colorize import is_black_and_white
        a["bw"] = bool(is_black_and_white(path))
    except Exception as exc:
        if fresh:
            raise RuntimeError(f"Automatic color analysis failed: {exc}") from exc
        a["bw"] = False
    try:
        from .stabilize import measure_shake
        a["shake"] = float(measure_shake(info, lambda m: None, clips=6, length=40))
    except Exception as exc:
        if fresh:
            raise RuntimeError(f"Automatic camera-shake analysis failed: {exc}") from exc
        a["shake"] = 0.0
    a["channels"], a["audio"] = 0, None
    if info.has_audio:
        try:
            from .audio import analyse as audio_analyse, audio_channels
            a["channels"] = audio_channels(path)
            a["audio"] = audio_analyse(path, info.duration, clips=6, seconds=5.0)
        except Exception as exc:
            if fresh:
                raise RuntimeError(f"Automatic sound analysis failed: {exc}") from exc
            pass
    try:        # 🎨 which colour-correction preset suits this video
        from .colorfix import suggest
        a["color_fix"], a["color_why"] = suggest(path)
    except Exception as exc:
        if fresh:
            raise RuntimeError(f"Automatic color-correction analysis failed: {exc}") from exc
        a["color_fix"], a["color_why"] = "Off", ""
    a["summary"] = summary(a)
    a["tips"] = tips(a)
    if log:
        log(f"🔍 {os.path.basename(path)}: {a['summary']}")
    with _LOCK:
        _CACHE[key] = a
    try:
        from .speedups import remember
        remember(path, a)
    except Exception:       # noqa
        pass
    return a


def _true_h(a):
    for r in a["upscale"]["reasons"]:
        if r.startswith("Real detail ≈ "):
            try:
                return int(r.split("≈ ")[1].split("p")[0])
            except ValueError:
                pass
    return a["height"]


def _noisy(a):
    return a["upscale"]["denoise"] >= 0.6


def needs_restore(a):
    """Old / damaged look: grain, blow-up, black & white, interlaced, low bitrate, shake."""
    up = a["upscale"]
    return bool(a["bw"] or _noisy(a) or _true_h(a) < a["height"] * 0.8 or a["interlaced"]
                or up["flags"].get("deblock") or a["shake"] >= SHAKY)


def needs_audio(a):
    au = a.get("audio")
    if not a["has_audio"]:
        return False
    if a["channels"] and a["channels"] < 6:
        return True                       # mono / stereo -> surround
    return bool(au and (au["hum"] or au["floor_db"] > -55 or au["clicks"] > 4))


def summary(a):
    bits = [f"{_true_h(a)}p real detail" + (f" (file {a['height']}p)" if _true_h(a) < a["height"] * 0.8 else "")]
    bits.append("black & white" if a["bw"] else "colour")
    bits.append("animation" if a["upscale"]["model"] == "anime" else "live action")
    bits.append("grainy" if _noisy(a) else "clean")
    if a["interlaced"]:
        bits.append("interlaced")
    if a["shake"] >= SHAKY:
        bits.append(f"shaky ({a['shake']:.2f}%)")
    bits.append(f"{a['fps']:.3f} fps")
    if a["has_audio"]:
        au = a.get("audio") or {}
        ch = {1: "mono", 2: "stereo", 6: "5.1", 8: "7.1"}.get(a["channels"], f"{a['channels']}ch")
        snd = [ch]
        if au.get("hum"):
            snd.append(f"{au['hum']} Hz hum")
        if au and au.get("floor_db", -99) > -55:
            snd.append("hiss")
        bits.append("sound: " + ", ".join(snd))
    return " · ".join(bits)


# ---------------------------------------------------------------- per-tab recommendations
OUT_H = {"HD 720p": 720, "Full HD 1080p": 1080, "2K 1440p": 1440, "4K 2160p": 2160}
GB_PER_HOUR = ((576, 1.6), (720, 2.2), (1080, 3.6), (1440, 5.5), (2160, 8.5))   # H.265, visually clean


def size_gb(out_h, duration, lo, hi):
    """File size that keeps this resolution clean, for this running time, within the tab's limits."""
    rate = next((r for h, r in GB_PER_HOUR if out_h <= h), GB_PER_HOUR[-1][1])
    return round(min(hi, max(lo, rate * max(duration, 600) / 3600.0)), 1)


# 3D layouts: how much more picture there is to store than the 2D movie
LAYOUT_FACTOR = {"full_sbs": 1.7, "full_ou": 1.7, "half_sbs": 1.05, "half_ou": 1.05, "focus_2d": 1.0,
                 "lkg_portrait": 2.4, "lkg_landscape": 2.4}


def recommend_size(a, out_h=None, layout=None):
    """🤖 AI-recommended size of the finished file (GB, 1.5-15) and the reason, from the video's analysis:
    output resolution and running time (H.265 'visually clean' rates), grain / noise (grain needs more data),
    frame rate, codec (AV1 needs ~25% less) and, for 3D, the layout (Full SBS / OU = twice the picture)."""
    from . import ffmpeg_io as fio
    from .config import MAX_SIZE_GB, MIN_SIZE_GB
    h = int(out_h or a.get("height") or 1080)
    dur = max(float(a.get("duration") or 0), 600.0)
    rate = next((r for hh, r in GB_PER_HOUR if h <= hh), GB_PER_HOUR[-1][1])
    why = [f"{h}p", f"{dur / 3600:.1f} h" if dur >= 3600 else f"{dur / 60:.0f} min"]
    f = 1.0
    try:
        den = float(a["upscale"]["denoise"])
    except Exception:
        den = 0.0
    if den >= 0.6:
        f *= 1.0 + 0.4 * min(1.0, den)
        why.append("grainy film")
    fps = float(a.get("fps") or 24)
    if fps > 31:
        f *= (fps / 24.0) ** 0.6
        why.append(f"{fps:.0f} fps")
    if layout:
        lf = LAYOUT_FACTOR.get(layout, 1.0)
        if lf != 1.0:
            f *= lf
            why.append({"full_sbs": "Full SBS 3D", "full_ou": "Full OU 3D", "half_sbs": "Half SBS 3D",
                        "half_ou": "Half OU 3D"}.get(layout, "many 3D views"))
    if getattr(fio, "CODEC", "hevc") == "av1":
        f *= 0.75
        why.append("AV1")
    gb = round(min(MAX_SIZE_GB, max(MIN_SIZE_GB, rate * f * dur / 3600.0)), 1)
    if gb >= MAX_SIZE_GB:
        why.append(f"capped at {MAX_SIZE_GB:.0f} GB")
    return gb, ", ".join(why)


def out_height(tab, s, a):
    """Height of the finished picture for a tab's settings (for the recommended size)."""
    up = getattr(s, "upscale", None)
    if tab in ("upscale", "allinone") and up in OUT_H:
        return OUT_H[up]
    if tab == "upscale" and isinstance(up, str) and up[:1].isdigit() and "x" in up.lower():
        try:
            return int(a["height"] * float(up.lower().split("x")[0]))
        except ValueError:
            pass
    return a.get("height") or 1080


def _old(a):
    return a["bw"] or _true_h(a) <= 576


def for_tab(tab, a, vram_gb=8.0):
    """-> (settings overrides dict, reasons list). Keys are attributes of that tab's settings.
    Every setting that matters for this video is chosen from the analysis; the rest keep your defaults."""
    o, why = _for_tab(tab, a, vram_gb)
    try:                                              # 🧠 what this tab learned from your earlier jobs
        from . import tab_learn, tab_learning_sync
        tab_learning_sync.ensure_initialized(log=why.append)
        tab_learn.adjust(tab, a, o, why, path=a.get("path"))
    except Exception as exc:       # noqa
        why.append("Saved tab learning could not be loaded: {}".format(exc))
    cf = a.get("color_fix")
    if cf and tab in ("restore", "upscale", "allinone", "3d"):
        o["color_fix"] = cf
        why.append(f"🎨 Colour correction: {cf}" + (f" ({a.get('color_why')})." if a.get("color_why") else "."))
    elif tab == "color":
        from .colorfix import DEFAULT
        o["color_fix"] = DEFAULT
    return o, why


def _for_tab(tab, a, vram_gb=8.0):
    up = a["upscale"]
    th = _true_h(a)
    anime = up["model"] == "anime"
    noisy = _noisy(a)
    o, why = {}, []
    faces = 0.0 if anime else 0.4        # 😊 on automatically for live action
    if tab == "restore":
        o.update(auto=True, ai=True, stabilize=a["shake"] >= SHAKY, faces=faces, true_res=True,
                 model="anime" if anime else "general", upscale="Keep original size")
        o["multiframe"] = up.get("multiframe", 1.0)
        o["denoise"] = up["denoise"]
        o["dust"] = 0.6 if _old(a) else 0.3
        o["scratches"] = 0.5 if a["bw"] else 0.25
        o["deflicker"] = 0.6 if a["bw"] else 0.4 if th <= 576 else 0.25
        o["stability"] = 0.7 if (noisy or a["bw"]) else 0.5
        o["sharpen"] = 0.1 if (th < 600 and not noisy) else 0.0
        o["fps_method"] = "rife"
        o["target_size_gb"] = recommend_size(a)[0]
        why.append("Automatic dust/scratch/flicker analysis on; starting strengths "
                   + ("for old film." if _old(a) else "for a fairly clean source."))
        why.append(f"AI clean-up {o['denoise']:.0%} ({'animation' if anime else 'live-action'} model), "
                   f"anti-flicker stability {o['stability']:.0%}.")
        why.append(f"Camera shake {a['shake']:.2f}% → " + ("stabilise." if o["stabilize"] else "steady, no stabilising."))
        if faces:
            why.append("Live action → face restoration 40% (on automatically).")
        why.append(f"🎞 Multi-frame detail {o['multiframe']:.0%}: up to 5 frames either side of the same shot merged "
                   "for real detail, plus a gentle de-blur.")
        why.append(f"File size {o['target_size_gb']} GB for {a['height']}p, {a['duration'] / 60:.0f} min.")
    elif tab == "color":
        from .claude_color import NAME as CLAUDE
        claude = vram_gb >= 6 and not anime         # most realistic: all models combined + realism rules
        artistic = vram_gb >= 8 and not anime and th >= 600
        o.update(style="Natural (AI)", force_gray=True, warmth=0.0, auto_correct=True,
                 model=CLAUDE if claude else
                 "DDColor Artistic (large, richer colours)" if artistic else "DeOldify Stable (calm, fewer glitches)")
        o["saturation"] = 0.9 if noisy else 1.0
        o["stability"] = 0.75 if noisy else 0.6
        o["target_size_gb"] = recommend_size(a)[0]
        why.append("Black & white → colorize." if a["bw"] else "Already in colour - colorizing not needed.")
        why.append("🤖 Claude Colorizer AI - all colour models combined with realism rules and realistic skin."
                   if claude else ("Sharp source + strong GPU → DDColor Artistic (richer colour)." if artistic
                                   else "DeOldify Stable - calm, steady colours for this source."))
        why.append("✓ Automatic colour correction after the AI (neutral greys, natural colour strength).")
        if noisy:
            why.append("Grainy film → slightly calmer colour (90%) and extra colour stability against flicker.")
    elif tab == "upscale":
        o.update(upscale=up["upscale"], model=up["model"], denoise=up["denoise"], sharpen=up["sharpen"],
                 target_fps=up["target_fps"], fps_method=up["fps_method"], true_res=True, faces=faces,
                 multiframe=up.get("multiframe", 1.0))
        o["_flags"], o["_ff_denoise"] = up["flags"], up["ff_denoise"]
        o["target_size_gb"] = recommend_size(a, OUT_H.get(up["upscale"], a["height"]))[0]
        why += up["reasons"]
        why.append(f"File size {o['target_size_gb']} GB for the new resolution.")
    elif tab == "audio":
        au = a.get("audio") or {}
        o.update(auto=True, loudness=True, keep_original=True, declip=bool(au.get("clipped", 0) > 0.0005))
        o["upmix"] = "Keep channels" if a["channels"] >= 6 else "5.1 surround"
        o["method"] = "ai" if importlib.util.find_spec("demucs") else "classic"
        o["hum"] = str(au["hum"]) if au.get("hum") else "off"
        o["hiss"] = round(min(1.0, max(0.0, (au.get("floor_db", -80) + 72) / 28)), 2)
        o["clicks"] = round(min(1.0, max(0.0, au.get("clicks", 0) / 40.0)), 2)
        o["dialogue"] = 0.45 if a["channels"] == 1 or (au and au.get("floor_db", -99) > -55) else 0.3
        o["codec"] = "eac3"
        why.append(f"Sound is {({1: 'mono', 2: 'stereo', 6: '5.1', 8: '7.1'}.get(a['channels'], 'unknown'))} → "
                   + ("kept as surround." if o["upmix"] == "Keep channels" else "upmixed to 5.1."))
        if au.get("hum"):
            why.append(f"{au['hum']} Hz hum found → removed.")
        if au and au.get("floor_db", -99) > -55:
            why.append(f"Hiss (noise floor {au['floor_db']:.0f} dB) → reduced {o['hiss']:.0%}.")
        if o["clicks"] > 0.05:
            why.append(f"Clicks & crackle → {o['clicks']:.0%}.")
        why.append(f"Dialogue clarity {o['dialogue']:.0%}; volume levelled; original track kept as a 2nd track.")
        if not a["has_audio"]:
            why = ["This video has no sound."]
    elif tab == "3d":
        o["depth_resolution"] = 700 if (th >= 1000 and vram_gb >= 10) else 518 if th >= 600 or vram_gb >= 6 else 392
        if vram_gb >= 8:
            from .config import CUSTOM_PREFIX, auto_blend
            o["model"], o["blend"] = CUSTOM_PREFIX + "Smart blend", auto_blend(vram_gb)
            why.append("Steady temporal depth (Video Depth Anything) blended with detail models for your GPU.")
        if anime:
            o["preset"] = "normal"            # (otherwise your own preset choice is kept)
        o["auto_adjust"] = True
        o["strength"] = 0.85 if a["shake"] >= SHAKY else 0.9 if th <= 576 else 1.0
        o["d_guided"] = 0.4 if th >= 700 else 0.25
        o["d_temporal"] = 0.3 if noisy else 0.0
        o["d_detail"] = 0.0 if (anime or noisy) else 0.15 if th >= 700 else 0.0
        o.update(occlusion_fill=True, floating_window=True, subs_3d=True, studio3d=True)
        o["m_scene_sens"] = 1.2 if anime else 1.0
        o["target_size_gb"] = recommend_size(a, layout="full_sbs")[0]      # (the real layout is used at run time)
        why.append(f"Preset {'Normal (gentle - flat cartoon backgrounds stay straight)' if anime else 'Cinema'}, "
                   f"depth strength {o['strength']:.0%}"
                   + (" (shaky camera: less depth, less eye strain)." if a["shake"] >= SHAKY else "."))
        why.append(f"Depth detail {o['depth_resolution']} for {th}p real detail; edge-aware depth "
                   f"{o['d_guided']:.0%}" + ("; extra anti-flicker for grainy film" if o["d_temporal"] else "")
                   + (f"; detail relief {o['d_detail']:.0%}." if o["d_detail"] else "."))
        why.append(f"Clean 3D edges, floating window and 3D subtitles on; {o['target_size_gb']} GB file.")
    elif tab == "allinone":
        o["restore"] = needs_restore(a)
        o["stabilize"] = a["shake"] >= SHAKY
        o["colorize"] = "Auto (only black & white)"
        res = up["upscale"]
        o["upscale"] = res if res in ("Full HD 1080p", "2K 1440p", "4K 2160p") else \
            ("Full HD 1080p" if res == "HD 720p" else "Off")
        o["audio"] = needs_audio(a)
        # the steps inside All-in-One use the same per-video tuning as the separate tabs
        for k, t in (("restore_cfg", "restore"), ("color_cfg", "color"), ("upscale_cfg", "upscale"),
                     ("audio_cfg", "audio")):
            sub, _ = for_tab(t, a, vram_gb)
            sub.pop("color_fix", None)         # done once by All-in-One itself
            sub = {x: v for x, v in sub.items() if not x.startswith("_") and x != "target_size_gb"}
            if k == "upscale_cfg":
                from .filters import build
                try:
                    sub["ff_pre"] = build(up["flags"], up["ff_denoise"])
                except Exception:
                    pass
                sub.update(auto=False, deflicker=0, dust=0, scratches=0, ai=up["model"] != "classic")
                if o["upscale"] != "Off":
                    sub["upscale"] = o["upscale"]
            o[k] = sub
        o["target_size_gb"] = recommend_size(a, OUT_H.get(o["upscale"], a["height"]))[0]
        why.append("Restore: " + ("yes - the film looks old or damaged." if o["restore"] else "not needed - clean source."))
        why.append("Stabilise: " + ("yes." if o["stabilize"] else "no, steady."))
        why.append("Colorize: " + ("yes, black & white." if a["bw"] else "no, already colour."))
        why.append(f"Upscale: {o['upscale']} (real detail {th}p).")
        why.append("Sound: " + ("restore / upmix." if o["audio"] else "already fine."))
        why.append("Every step inside uses this video's own tuned settings; file size "
                   f"{o['target_size_gb']} GB.")
    return o, why


def merge(settings, o, snap=None):
    """Apply analysed best settings `o` to a settings object, in place.
    snap = the settings as they were right after the analysis: anything you changed since then is yours
    and is kept. Nested step settings (All-in-One) are merged per setting, not replaced."""
    import copy
    snap = snap or {}
    for k, v in (o or {}).items():
        if k.startswith("_") or not hasattr(settings, k):
            continue
        cur = getattr(settings, k)
        if isinstance(v, dict) and isinstance(cur, dict):
            sn = snap.get(k) if isinstance(snap.get(k), dict) else {}
            new = dict(cur)
            for x, y in v.items():
                if x in sn and sn[x] != cur.get(x):
                    continue
                new[x] = copy.deepcopy(y)
            setattr(settings, k, new)
            continue
        if k in snap and snap[k] != cur:
            continue                     # you changed this setting yourself after the analysis - yours wins
        setattr(settings, k, copy.deepcopy(v))
    return settings


# ---------------------------------------------------------------- manual improvement tips
def tips(a):
    """Things worth trying by hand (beyond what is set automatically), most useful first."""
    up, th, t = a["upscale"], _true_h(a), []
    au = a.get("audio") or {}
    if a["bw"]:
        t.append("🎨 Black & white film: open 🎨 Compare 12 styles and pick the look you like. For the most "
                 "accurate colours, make a Reference Image profile (option 9) from one clear frame.")
    if th < a["height"] * 0.8:
        t.append(f"⬆ The real detail is only about {th}p: upscaling beyond 1080p mostly adds size, not detail. "
                 "Try 🛡 Titan or 'High fidelity detail' on a 🧪 30 s test first and compare with 'General enhance'.")
    if _noisy(a):
        t.append("🧹 Heavy grain: if faces look waxy after cleaning, lower 'AI grain & noise' to 40-50% or turn "
                 "on 'Add fine film grain' - a little grain looks more natural than none.")
    if up["flags"].get("deblock") or up["flags"].get("deband"):
        t.append("📦 Strong compression (blocks / banding): the 'Compressed / old video repair' preset usually "
                 "gives the cleanest result. If you have a better-quality copy of this video, use that instead.")
    if up["flags"].get("levels"):
        t.append("🌗 Washed-out or faded picture: Auto levels is on - if it now looks too contrasty, switch it "
                 "off and use Colorize style 'Fresh' or 'Realistic' for a gentler fix.")
    if a["interlaced"]:
        t.append("〰 Interlaced (old TV/DVD): keep 'Deinterlace' on in every tab, and convert to 50/60 fps with "
                 "RIFE for the smoothest motion.")
    if a["shake"] >= SHAKY:
        t.append(f"📷 Shaky camera ({a['shake']:.2f}%): stabilise BEFORE 3D - shake in 3D causes eye strain.")
    if a["fps"] < 20:
        t.append(f"🎞 Very low frame rate ({a['fps']:.1f} fps): RIFE to 24 fps is set; also try 'Slow motion 2x' "
                 "only if the film was undercranked (people move too fast).")
    elif a["fps"] >= 49:
        t.append("⏱ High frame rate: 3D conversion will take about twice as long - use ⚡ Turbo or the 🌙 overnight "
                 "queue.")
    if up["model"] == "anime":
        t.append("✏ Animation: use the 'Clean HD / CG / animation' preset and the 3D 'Normal' preset - strong "
                 "depth can bend flat cartoon backgrounds.")
    if a["hdr"]:
        t.append("☀ HDR source: the 3D and restore tools convert it to SDR; keep the original for HDR viewing.")
    if a["has_audio"]:
        if a["channels"] and a["channels"] < 6:
            t.append("🔊 Mono/stereo sound: on the Audio tab choose 'AI separation (Demucs)' for the best 5.1 - "
                     "voices go cleanly to the centre speaker.")
        if au.get("hum") or au.get("floor_db", -99) > -55:
            t.append("🎧 Noisy soundtrack: after 👁 Preview on the Audio tab, use ▶ Before / ▶ After to check "
                     "voices still sound natural; lower 'Hiss & tape noise' if they sound 'underwater'.")
    if a["duration"] > 2 * 3600:
        t.append("🌙 Long film: run it overnight with the 🌙 Queue (Full remaster recipe) and 'Shut down the PC'.")
    t.append("🧪 Always do a 30 s test first: it shows the result of all these settings in a minute or two.")
    return t
