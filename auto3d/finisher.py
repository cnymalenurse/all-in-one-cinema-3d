# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""📦 Final step - make the finished movie ready to keep (like HandBrake, built in, with ffmpeg).

After every job (all tabs, the overnight queue) - or for any movie with 📦 Final step… - it works out what the
movie still needs and asks before each action:
  • 🎯 Device presets: Meta Quest / VR, 3D TV (half side-by-side or top-bottom), AR glasses, Apple Vision Pro
    (3D player apps), red/cyan glasses, a 2D copy, Blu-ray player (M2TS), old players (AVI), web (WebM), editing
    (ProRes) and a lossless archive (FFV1) - one click sets everything below;
  • 📦 Shrink to the size YOU choose for each movie - with a 🤖 recommended size for good quality suggested - or
    🎚 a quality level instead of a size; 2-pass for the most exact size. A movie is never made bigger;
  • 🎞 Save as MP4, MKV, MOV, M2TS, TS, WebM or AVI - just re-packaged when the picture can stay as it is;
  • codecs: Auto (AV1 on graphics cards that make it, else H.265), H.265, H.264, AV1, VP9, MPEG-4 (AVI), ProRes,
    DNxHR, FFV1 lossless; 10-bit (less banding) kept, forced or off;
  • 🕶 3D layout: full / half side-by-side, full / half top-bottom, red/cyan anaglyph or a 2D copy (left eye);
  • 🔊 sound: tracks to keep (your language, no commentary), volume levelling, night mode, stereo for headphones;
  • 💬 subtitles: kept, burned in, or 🕶 3D subtitles drawn on both eyes just in front of the screen;
  • 🌈 HDR kept (with its brightness information) or turned into normal colour for screens without HDR;
  • 📑 chapters kept, or made from the scene changes about every 5 minutes;
  • 📐 the original aspect ratio (eye shape) and 🎬 the original frame rate are always kept;
  • 📁 the finished movie keeps its name and gets its own folder next to it, with a 🖼 contact sheet;
  • 🎯 a quality score against the original and ✅ a "will it play?" check for the chosen device;
  • 🗑 the bigger original goes to the Recycle Bin - only after the new file has been checked, and only if you
    say so."""
import json
import os
import shutil
import subprocess
import tempfile
import threading
import time

from . import ffmpeg_io as fio
from . import finish_plus as FP

DEFAULTS = dict(container="mp4", auto_size=True, codec=FP.AUTO, speed="Balanced", resolution="Keep",
                audio="Keep all tracks", subs="Keep", recycle=True, ask=True, **FP.EXTRA_DEFAULTS)
CODECS = FP.CODECS
CONTAINERS = FP.CONTAINERS
SPEEDS = ("Fast", "Balanced", "Best")
RESOLUTIONS = {"Keep": 0, "2160p (4K)": 2160, "1440p": 1440, "1080p": 1080, "720p": 720}
AUDIO = ("Keep all tracks", "AAC stereo (small)", "AC-3 5.1 (home cinema)", "Opus stereo (smallest)",
         "MP3 stereo (AVI)")
SUBS = FP.SUBS
MARGIN = 0.97                       # aim 3 % under the limit (the encoder is never exact)
MP4_AUDIO = FP.AUDIO_OK["mp4"]
TEXT_SUBS = FP.TEXT_SUBS
NO_WINDOW = 0x08000000 if os.name == "nt" else 0
WORK_KEYS = {"shrink", "container", "layout", "resize", "hdr", "burn", "editing", "sound", "chapters"}


# ------------------------------------------------------------------ settings
def options(app=None):
    o = dict(DEFAULTS)
    try:
        o.update({k: v for k, v in (app.settings_extra.get("finish") or {}).items() if k in DEFAULTS})
    except Exception:       # noqa
        pass
    if o.get("codec") not in CODECS:
        o["codec"] = FP.AUTO
    if o.get("container") not in CONTAINERS:
        o["container"] = "mp4"
    return o


def save_options(app, o):
    try:
        app.settings_extra["finish"] = {k: o[k] for k in DEFAULTS if k in o}
        app._save_settings()
    except Exception:       # noqa
        pass


# ------------------------------------------------------------------ what the movie has
def streams(path):
    r = fio.run([fio.ffprobe_bin(), "-v", "error", "-print_format", "json", "-show_streams", "-show_format",
                 "-show_chapters", path])
    if r.returncode != 0:
        raise RuntimeError((r.stderr or "ffprobe failed").strip()[-200:])
    return json.loads(r.stdout)


def describe(path):
    """Everything the final step needs to know about a movie."""
    info = fio.probe(path)
    d = streams(path)
    v = next((s for s in d["streams"] if s.get("codec_type") == "video"), {})
    sar = v.get("sample_aspect_ratio", "1:1")
    try:
        sn, sd = (int(x) for x in sar.split(":"))
        sar_f = sn / sd if sn and sd else 1.0
    except Exception:       # noqa
        sar_f = 1.0
    w, h = int(v.get("width") or info.width), int(v.get("height") or info.height)   # stored size (probe: as shown)
    tags = {k.lower(): v_ for k, v_ in (v.get("tags") or {}).items()}
    stereo = tags.get("stereo_mode") or next((sd_.get("type") for sd_ in v.get("side_data_list") or []
                                              if sd_.get("side_data_type") == "Stereo 3D"), None)
    stereo = {"side by side": "left_right", "top and bottom": "top_bottom"}.get(stereo, stereo)
    return dict(
        info=info, path=path, size=os.path.getsize(path), width=w, height=h, sar=sar_f,
        aspect=round(w * sar_f / max(h, 1), 3), fps=info.fps_str, fps_f=float(info.fps), duration=info.duration,
        ext=os.path.splitext(path)[1].lower().lstrip("."), vcodec=v.get("codec_name", ""),
        ten_bit="10" in (v.get("pix_fmt") or "") or "p010" in (v.get("pix_fmt") or ""),
        colour={k: v.get(k) for k in ("color_primaries", "color_transfer", "color_space") if v.get(k)
                and v.get(k) != "unknown"},
        audio=[s for s in d["streams"] if s.get("codec_type") == "audio"],
        subs=[s for s in d["streams"] if s.get("codec_type") == "subtitle"],
        chapters=len(d.get("chapters") or []),
        stereo=stereo if stereo in ("left_right", "top_bottom") else None)


def aspect_name(a):
    for v, n in ((1.33, "4:3"), (1.78, "16:9"), (1.85, "1.85:1"), (2.0, "2:1"), (2.35, "2.35:1"), (2.39, "2.39:1"),
                 (3.56, "32:9 / full side-by-side 3D")):
        if abs(a - v) < 0.02:
            return n
    return f"{a:.2f}:1"


def mb(n_bytes):
    return f"{n_bytes / 1024 ** 2:,.0f} MB"


def gb(n_bytes):
    return f"{n_bytes / 1024 ** 3:.2f} GB"


# ------------------------------------------------------------------ the plan
def out_size(desc, o):
    """(width, height) of the finished picture - always the original eye shape (aspect ratio)."""
    w, h, _, _, _ = FP.geometry(desc, o, RESOLUTIONS.get(o.get("resolution", "Keep"), 0))
    return w, h


def layout(desc):
    """The 3D layout of the movie (for the recommended size)."""
    return FP.source_layout(desc)


CODEC_FACTOR = {"H.265": 1.0, "H.264": 1.45, "AV1": 0.75, "VP9 (WebM)": 0.9, "MPEG-4 (old AVI players)": 2.2}


def recommended(desc, o):
    """🤖 (GB, why) - the size for good quality: smart.recommend_size (the same suggestion as on every tab) for the
    finished picture height, running time, frame rate and 3D layout, then the chosen codec."""
    from .config import MAX_SIZE_GB, MIN_SIZE_GB
    from .smart import recommend_size
    codec, _, _ = FP.resolve(desc, o)
    w, h, lay, _, _ = FP.geometry(desc, o, RESOLUTIONS.get(o.get("resolution", "Keep"), 0))
    if codec in FP.EDITING:
        g = FP.editing_bytes(codec, w, h, desc["fps_f"], desc["duration"]) / 1024 ** 3
        return round(max(g, 0.1), 1), f"{codec} - editing / archive copies are big"
    eye_h = h // 2 if lay == "full_ou" else h
    saved = fio.CODEC
    fio.CODEC = "hevc"
    try:
        g, why = recommend_size({"height": eye_h, "duration": desc["duration"], "fps": desc["fps_f"]},
                                out_h=eye_h, layout=lay)
    finally:
        fio.CODEC = saved
    f = CODEC_FACTOR.get(codec, 1.0)
    if f != 1.0:
        g = round(min(MAX_SIZE_GB, max(MIN_SIZE_GB, g * f)), 1)
        why += f", {codec}"
    return g, why


def quality_estimate(desc, o):
    """About how big a 🎚 quality-level encode comes out (GB)."""
    from .smart import GB_PER_HOUR, LAYOUT_FACTOR
    codec, _, _ = FP.resolve(desc, o)
    w, h, lay, _, _ = FP.geometry(desc, o, RESOLUTIONS.get(o.get("resolution", "Keep"), 0))
    eye_h = h // 2 if lay == "full_ou" else h
    rate = next((r for hh, r in GB_PER_HOUR if eye_h <= hh), GB_PER_HOUR[-1][1])
    if eye_h < 576:
        rate *= max(0.15, eye_h / 576) ** 1.5                  # (small pictures need much less)
    fps = desc["fps_f"] or 24
    g = rate * desc["duration"] / 3600 * LAYOUT_FACTOR.get(lay, 1.0) * CODEC_FACTOR.get(codec, 1.0) * (
        (fps / 24.0) ** 0.6 if fps > 31 else 1.0)
    return g * FP.QUALITY_FACTOR.get(o.get("quality", "High"), 1.0)


def target_bitrate(desc, o, target_gb, factor=1.0):
    """Video bitrate that makes the whole file fit the chosen size (sound + subtitles + overhead counted)."""
    limit = float(target_gb) * 1024 ** 3 * MARGIN * factor
    dur = max(desc["duration"], 1.0)
    audio = audio_bytes(desc, o)
    subs = 2_000_000 * len(desc["subs"])
    video = max(limit - audio - subs - limit * 0.005, limit * 0.25)
    return int(min(video * 8 / dur, fio.MAX_VIDEO_BITRATE))


# ---------- 🔊 sound
def audio_tracks_plan(desc, o, cont=None):
    """[dict(src, how='copy'|'enc', codec, br, ch, filter)] for every sound track kept."""
    cont = cont or FP.resolve(desc, o)[1]
    ok = FP.AUDIO_OK.get(cont)
    mode = o.get("audio", AUDIO[0])
    out = []
    for i in FP.pick_audio(desc, o):
        a = desc["audio"][i]
        try:
            ch = int(a.get("channels") or 2)
        except ValueError:
            ch = 2
        filt = FP.audio_filter(o, ch)
        och = 2 if o.get("channels") == "Stereo for headphones" and ch > 2 else ch
        want = {"AAC": ("aac", 192_000, 2), "AC-3": ("ac3", 640_000, None), "Opus": ("libopus", 128_000, 2),
                "MP3": ("libmp3lame", 192_000, 2)}.get(mode.split()[0])
        if want:
            c, br, fch = want
            if ok is not None and c.replace("lib", "").replace("mp3lame", "mp3") not in ok:
                c, br = FP.fallback_audio(cont, fch or och)
            out.append(dict(src=i, how="enc", codec=c, br=br, ch=fch, filter=filt))
        elif filt:
            c, br = FP.fallback_audio(cont, och) if cont not in ("mp4", "mov", "mkv") or och <= 2 else ("eac3", 640_000)
            out.append(dict(src=i, how="enc", codec=c, br=br, ch=None, filter=filt))
        elif ok is None or a.get("codec_name") in ok:
            out.append(dict(src=i, how="copy", codec=a.get("codec_name"), br=None, ch=None, filter=""))
        else:                                    # MP4 can't hold TrueHD / DTS / PCM -> E-AC-3 (or the type's sound)
            c, br = ("eac3", 640_000) if cont in ("mp4", "mov", "mkv") else FP.fallback_audio(cont, ch)
            out.append(dict(src=i, how="enc", codec=c, br=br, ch=None, filter=""))
    return out


def audio_plan(desc, o):
    """ffmpeg sound arguments + a description."""
    if not desc["audio"]:
        return [], "no sound"
    plan = audio_tracks_plan(desc, o)
    args = []
    for j, t in enumerate(plan):
        if t["how"] == "copy":
            args += [f"-c:a:{j}", "copy"]
            continue
        args += [f"-c:a:{j}", t["codec"], f"-b:a:{j}", str(t["br"] // 1000) + "k"]
        if t["ch"]:
            args += [f"-ac:a:{j}", str(t["ch"])]
        filt = t["filter"]
        try:
            och = t["ch"] or (2 if o.get("channels") == "Stereo for headphones" else
                              int(desc["audio"][t["src"]].get("channels") or 2))
        except ValueError:
            och = 2
        if t["codec"] == "libopus" and och > 2:          # Opus surround: its own channel order
            lay = {6: "5.1", 8: "7.1"}.get(och)
            args += [f"-mapping_family:a:{j}", "1"]
            if lay:
                filt = ",".join(x for x in (filt, f"aformat=channel_layouts={lay}") if x)
        if filt:
            args += [f"-filter:a:{j}", filt]
    n, enc = len(plan), [t for t in plan if t["how"] == "enc"]
    if not enc:
        txt = f"all {n} track(s) kept as they are" if n == len(desc["audio"]) else f"{n} track(s) kept as they are"
    else:
        names = sorted({t["codec"].replace("lib", "").upper() for t in enc})
        txt = (f"{n} track(s): {len(enc)} as {'/'.join(names)}"
               + (" (tracks MP4 can't hold become E-AC-3 640 kbps)" if any(not t["filter"] for t in enc) and
                  o.get("audio", AUDIO[0]) == AUDIO[0] else ""))
    if n < len(desc["audio"]):
        txt += f" · {len(desc['audio']) - n} left out"
    return args, txt


def audio_bytes(desc, o):
    dur = desc["duration"]
    total = 0
    for t in audio_tracks_plan(desc, o):
        if t["how"] == "copy":
            a = desc["audio"][t["src"]]
            br = int(a.get("bit_rate") or 0) or _guess_rate(a)
        else:
            br = t["br"]
        total += int(br * dur / 8)
    return total


def _guess_rate(a):
    """A sound track's bitrate when the file doesn't say (MKV often doesn't)."""
    c = a.get("codec_name", "")
    try:
        ch = int(a.get("channels") or 2)
    except ValueError:
        ch = 2
    if c.startswith("pcm"):
        bits = 24 if "24" in c else 32 if "32" in c else 16
        return int(a.get("sample_rate") or 48000) * ch * bits
    return {"aac": 96_000 * max(1, ch // 2 + 1), "mp3": 192_000, "opus": 128_000, "ac3": 448_000,
            "eac3": 640_000, "dts": 1_509_000, "truehd": 3_000_000, "flac": 900_000 * max(1, ch // 2)}.get(c, 640_000)


# ---------- 💬 subtitles
def subs_plan(desc, o, cont=None):
    """(map args, codec args, description)."""
    cont = cont or FP.resolve(desc, o)[1]
    mode = o.get("subs", "Keep")
    if not desc["subs"]:
        return [], ["-sn"], "no subtitles"
    if mode == "None":
        return [], ["-sn"], "none"
    if mode.startswith(("Burn", "3D")):
        return [], ["-sn"], "drawn into the picture"
    if cont == "mkv":                          # (MP4's text subtitles become SRT - MKV can't hold them)
        args = []
        for i, st in enumerate(desc["subs"]):
            args += [f"-c:s:{i}", "srt" if st.get("codec_name") == "mov_text" else "copy"]
        return ["-map", "0:s?"], args, f"all {len(desc['subs'])} kept"
    if cont in ("mp4", "mov", "webm"):
        keep = [i for i, s in enumerate(desc["subs"]) if s.get("codec_name") in TEXT_SUBS]
        codec = ["-c:s", "webvtt" if cont == "webm" else "mov_text"]
    else:                                      # AVI / TS / M2TS: only the picture subtitles of discs
        allowed = {"m2ts": {"hdmv_pgs_subtitle"}, "ts": {"dvb_subtitle"}}.get(cont, set())
        keep = [i for i, s in enumerate(desc["subs"]) if s.get("codec_name") in allowed]
        codec = ["-c:s", "copy"]
    maps = []
    for i in keep:
        maps += ["-map", f"0:s:{i}"]
    lost = len(desc["subs"]) - len(keep)
    note = f"{len(keep)} subtitle(s) kept" + (
        f"; {lost} can't go into {CONTAINERS[cont]} (MKV keeps them, or choose 'Burn in')" if lost else "")
    if cont in ("mp4", "mov") and lost:
        note = f"{len(keep)} text subtitle(s) kept; {lost} picture subtitle(s) need MKV - not kept in MP4"
    return maps, (codec if keep else ["-sn"]), note


def pick_encoder(codec, width):
    return FP.pick_encoder(codec, width)


def masked(o, chosen):
    """Your settings with the actions you switched OFF taken back out."""
    o = dict(o)
    if "layout" not in chosen:
        o["layout"] = "Keep"
    if "resize" not in chosen:
        o["resolution"] = "Keep"
    if "hdr" not in chosen:
        o["hdr"] = "Keep HDR"
    if "burn" not in chosen and str(o.get("subs")).startswith(("Burn", "3D")):
        o["subs"] = "Keep"
    if "sound" not in chosen:
        o.update(loudness="Off", channels="Keep", audio_tracks="All tracks", drop_commentary=False)
    if "chapters" not in chosen and o.get("chapters", "Keep").startswith("Make"):
        o["chapters"] = "Keep"
    if "editing" not in chosen and o.get("codec") in FP.EDITING:
        o["codec"] = FP.AUTO
    return o


def plan(desc, o, target_gb):
    """Everything the final step will do with this movie (with every action switched on)."""
    codec, cont, notes = FP.resolve(desc, o)
    res_limit = RESOLUTIONS.get(o.get("resolution", "Keep"), 0)
    w, h, lay, vf, gnotes = FP.geometry(desc, o, res_limit)
    notes += gnotes
    limit = float(target_gb) * 1024 ** 3
    quality = o.get("size_mode") == "Quality level" and codec not in FP.EDITING
    reasons = {}
    if codec in FP.EDITING:
        if FP.CODEC_STREAM[codec] != desc["vcodec"]:
            reasons["editing"] = True
    elif quality:
        if desc["size"] > quality_estimate(desc, o) * 1024 ** 3 * 1.1:
            reasons["shrink"] = True
    elif desc["size"] > limit * 1.03:
        reasons["shrink"] = True
    src_lay = FP.source_layout(desc)
    if o.get("layout", "Keep") != "Keep" and lay != src_lay:
        reasons["layout"] = True
    elif vf:
        reasons["resize"] = True
    tonemap = FP.is_hdr(desc) and o.get("hdr", "Keep HDR").startswith("Convert")
    if tonemap:
        reasons["hdr"] = True
    burn = FP.pick_sub(desc, o) if str(o.get("subs")).startswith(("Burn", "3D")) else None
    if burn is not None:
        reasons["burn"] = True
    ok_v = FP.REMUX_OK.get(cont, FP.VIDEO_OK.get(cont))
    remux_ok = ok_v is None or desc["vcodec"] in ok_v
    if desc["ext"] != cont:
        reasons["container"] = True
    if any(t["filter"] for t in audio_tracks_plan(desc, o, cont)) or len(FP.pick_audio(desc, o)) < len(desc["audio"]):
        reasons["sound"] = True
    ch_mode = o.get("chapters", "Keep")
    if ch_mode.startswith("Make") and not desc.get("chapters") and cont in FP.CHAPTERS_OK and desc["duration"] > 600:
        reasons["chapters"] = True
    video_encode = bool({"shrink", "layout", "resize", "hdr", "burn", "editing"} & set(reasons)) or (
        "container" in reasons and not remux_ok)
    return dict(codec=codec, cont=cont, notes=notes, width=w, height=h, lay=lay, vf=vf, reasons=reasons,
                quality=quality, tonemap=tonemap, burn=burn, remux_ok=remux_ok, video_encode=video_encode,
                src_lay=src_lay)


def actions(desc, o, target_gb):
    """The actions this movie needs - each one is confirmed by you. [dict(key, title, detail, on, fixed)]"""
    acts = []
    P = plan(desc, o, target_gb)
    R, codec, cont = P["reasons"], P["codec"], P["cont"]
    limit = float(target_gb) * 1024 ** 3
    rec, why = recommended(desc, o)
    if o.get("preset", "").startswith("None") is False and o.get("preset") in FP.PRESETS:
        acts.append(dict(key="preset", on=True, fixed=True, title=f"🎯 Made for: {o['preset']}",
                         detail=FP.PRESET_NOTES.get(o["preset"], "every setting below is set for this device") +
                         " · ✅ checked afterwards: will it play there?"))
    for n in P["notes"]:
        acts.append(dict(key="note", on=True, fixed=True, title="ℹ " + n.split(" - ")[0][:80], detail=n))
    if "shrink" in R:
        if P["quality"]:
            est = quality_estimate(desc, o) * 1024 ** 3
            acts.append(dict(key="shrink", on=True, fixed=False,
                             title=f"🎚 Re-encode at quality '{o.get('quality', 'High')}' - about {gb(est)}",
                             detail=f"{mb(desc['size'])} → about {mb(est)} with {codec} ({o['speed']}) - the size "
                                    f"follows the picture · ⏱ about {_dur(estimate_seconds(desc, True, o))}. If it "
                                    "would come out bigger than now, the original picture is kept."))
        else:
            br = target_bitrate(desc, o, target_gb)
            warn = ""
            need_audio = audio_bytes(desc, o)
            if need_audio > limit * 0.6:
                warn = (f" ⚠ The sound alone needs about {mb(need_audio)} - choose 'AAC stereo' under Sound (More "
                        "settings) or a bigger size.")
            elif target_gb < rec * 0.7:
                warn = (f" ⚠ That is well under the recommended {rec:.1f} GB - the picture gets softer. A lower "
                        "resolution (More settings) or a bigger size keeps it sharper.")
            two = o.get("accuracy", "").startswith("2-pass")
            acts.append(dict(key="shrink", on=True, fixed=False,
                             title=f"📦 Shrink {gb(desc['size'])} → {float(target_gb):.1f} GB",
                             detail=f"{mb(desc['size'])} → about {mb(limit * MARGIN)}: re-encoded with {codec} at "
                                    f"{br / 1e6:.1f} Mbps ({o['speed']}{', 2-pass' if two else ''}), then checked · "
                                    f"⏱ about {_dur(estimate_seconds(desc, True, o))}." + warn))
    if "editing" in R:
        est = FP.editing_bytes(codec, P["width"], P["height"], desc["fps_f"], desc["duration"])
        acts.append(dict(key="editing", on=True, fixed=False, title=f"✂ Make a {codec} copy",
                         detail=f"⚠ about {gb(est)} - editing / archive copies are big (no size limit) · ⏱ about "
                                f"{_dur(estimate_seconds(desc, True, o))}"))
    if "container" in R:
        acts.append(dict(key="container", on=True, fixed=False,
                         title=f"🎞 Save as {CONTAINERS[cont]} (now {desc['ext'].upper()})",
                         detail=("done together with the re-encoding" if P["video_encode"] and P["remux_ok"] else
                                 f"⚠ {CONTAINERS[cont]} can't hold {desc['vcodec']} - the picture is re-encoded with "
                                 f"{codec}" if not P["remux_ok"] else
                                 "only re-packaged - no quality lost · ⏱ about "
                                 f"{_dur(estimate_seconds(desc, False, o))}")
                         + " · " + FP.CONTAINER_TIPS.get(cont, "")))
    if "layout" in R:
        names = {"full_sbs": "full side-by-side", "half_sbs": "half side-by-side", "full_ou": "full top-bottom",
                 "half_ou": "half top-bottom", None: "2D"}
        acts.append(dict(key="layout", on=True, fixed=False,
                         title=f"🕶 3D layout: {names.get(P['src_lay'])} → {o['layout']}",
                         detail=f"{desc['width']}×{desc['height']} → {P['width']}×{P['height']} - each eye keeps its "
                                "shape" + (" · for any screen with red/cyan paper glasses" if "Anaglyph" in
                                           o["layout"] else " · watch on any screen" if "2D" in o["layout"] else "")))
    if "resize" in R:
        acts.append(dict(key="resize", on=True, fixed=False,
                         title=f"📏 Resolution {desc['width']}×{desc['height']} → {P['width']}×{P['height']}",
                         detail="smaller picture, original aspect ratio"))
    if "hdr" in R:
        ok = FP.has_filter("zscale") and FP.has_filter("tonemap")
        acts.append(dict(key="hdr", on=ok, fixed=False, title="🌈 HDR → normal colour (SDR)",
                         detail="for TVs, headsets and screens without HDR - no grey, washed-out picture" if ok else
                         "⚠ this ffmpeg has no 'zscale' filter - can't be done here; HDR is kept"))
    if "burn" in R:
        st = desc["subs"][P["burn"]]
        lang = FP.lang_of(st) or "subtitle"
        three = str(o.get("subs")).startswith("3D") and P["lay"] in ("full_sbs", "half_sbs", "full_ou", "half_ou")
        acts.append(dict(key="burn", on=True, fixed=False,
                         title=("🕶 3D subtitles on both eyes" if three else "💬 Burn the subtitles in") + f" ({lang})",
                         detail=("drawn on each eye, a little in front of the screen - comfortable to read in 3D, "
                                 "and they show on every player" if three else
                                 "always shown - for players that can't show subtitles") +
                         ("" if st.get("codec_name") in FP.TEXT_SUBS | FP.PICTURE_SUBS else " ⚠ unknown type")))
    if "sound" in R:
        _, txt = audio_plan(desc, o)
        what = [x for x in (("volume levelled" if o.get("loudness", "Off").startswith("Level") else ""),
                            ("night mode" if o.get("loudness", "").startswith("Night") else ""),
                            ("stereo for headphones" if o.get("channels") == "Stereo for headphones" else ""))
                if x]
        acts.append(dict(key="sound", on=True, fixed=False, title="🔊 Sound: " + (", ".join(what) or
                                                                                 "tracks chosen"),
                         detail=txt))
    if "chapters" in R:
        acts.append(dict(key="chapters", on=True, fixed=False, title="📑 Make chapters from the scenes",
                         detail="about every 5 minutes, at a scene change - jump through the movie on any player"))
    w, h = P["width"], P["height"]
    if "layout" in R:
        acts.append(dict(key="aspect", on=True, fixed=True, title="📐 Each eye keeps its original shape",
                         detail="never stretched or cropped"))
    else:
        res = f"{desc['width']}×{desc['height']}" + (f" → {w}×{h}" if (w, h) != (desc["width"], desc["height"])
                                                      else "")
        acts.append(dict(key="aspect", on=True, fixed=True, title=f"📐 Original aspect ratio kept: "
                         f"{aspect_name(desc['aspect'])}", detail=f"picture {res} - never stretched or cropped"))
    acts.append(dict(key="fps", on=True, fixed=True, title=f"🎬 Original frame rate kept: {desc['fps_f']:.3f} fps",
                     detail="no frames added or dropped"))
    if set(R) & WORK_KEYS:
        dest = out_path_for(desc["path"], dict(o, container=cont))
        acts.append(dict(key="folder", on=True, fixed=True,
                         title=f"📁 Saved in its own folder: {os.path.basename(os.path.dirname(dest))}\\"
                               f"{os.path.basename(dest)}",
                         detail=f"same name, in {os.path.dirname(dest)}" + (" · with a 🖼 contact sheet" if
                                                                            o.get("contact_sheet") else "")))
        acts.append(dict(key="recycle", on=bool(o.get("recycle", True)), fixed=False,
                         title="🗑 Put the bigger original in the Recycle Bin afterwards",
                         detail="only after the new file has been checked (length, sound, picture). Off = both "
                                "files are kept."))
    return acts


def needs_work(desc, o, target_gb):
    return bool(set(plan(desc, o, target_gb)["reasons"]) & WORK_KEYS)


# ------------------------------------------------------------------ doing it
def out_path_for(path, o, replace=True):
    """📁 The finished movie keeps its name and goes into its own folder (named after the movie) in the same
    directory: D:\\Movies\\Casablanca.mkv -> D:\\Movies\\Casablanca\\Casablanca.mp4"""
    folder, name = os.path.split(os.path.abspath(path))
    base = os.path.splitext(name)[0]
    if os.path.basename(folder) == base:                  # already in its own folder: stays there
        target = folder
    else:
        target = os.path.join(folder, base)
    out = os.path.join(target, base + "." + o["container"])
    if os.path.abspath(out) == os.path.abspath(path):
        return out if replace else os.path.join(target, base + " (small)." + o["container"])
    n = 2
    while os.path.exists(out):
        out = os.path.join(target, f"{base} ({n}).{o['container']}")
        n += 1
    return out


def _video_bitrate_now(desc):
    return max(500_000, desc["size"] * 8 / max(desc["duration"], 1) - sum(
        int(a.get("bit_rate") or 0) or _guess_rate(a) for a in desc["audio"]))


def video_args(desc, o, P, target_gb, factor, encoder=None, shrink=True):
    """(encoder name, codec args, pixel format args)."""
    codec = P["codec"]
    ten = desc["ten_bit"] if o.get("ten_bit", "Auto (keep)").startswith("Auto") else o.get("ten_bit") == \
        "Always 10-bit"
    if P["tonemap"]:
        ten = False
    if codec in FP.EDITING:
        return CODECS[codec][0], FP.editing_args(codec, ten), []
    enc = encoder or FP.pick_encoder(codec, P["width"])
    speed = o.get("speed", "Balanced")
    if P["quality"]:
        args = FP.quality_args(enc, o.get("quality", "High"), speed)
    else:
        br = target_bitrate(desc, o, target_gb, factor)
        if not shrink:                           # re-encoded for another reason: never more than it has now
            px = (P["width"] * P["height"]) / max(desc["width"] * desc["height"], 1)
            br = int(min(br, _video_bitrate_now(desc) * max(0.5, min(1.0, px)) * factor))
        args = FP.rate_args(enc, br, speed)
        if args is None:
            saved = fio.ENC_SPEED
            fio.ENC_SPEED = {"Fast": "Turbo", "Best": "Quality"}.get(speed, "Balanced")
            try:
                args = fio.encoder_args(enc, br)
            finally:
                fio.ENC_SPEED = saved
        if enc.endswith("_nvenc") and o.get("accuracy", "").startswith("2-pass") and "-multipass" in args:
            args[args.index("-multipass") + 1] = "fullres"
    can10 = codec in ("H.265", "AV1", "VP9 (WebM)") and not enc.startswith("h264") and enc != "libx264"
    pix = ("p010le" if FP.hardware(enc) else "yuv420p10le") if ten and can10 else "yuv420p"
    return enc, args, ["-pix_fmt", pix]


def build_cmd(desc, o, out, shrink, target_gb=None, factor=1.0, encoder=None, P=None, work=None, extra_in=None,
              seek=None, seconds=None, pass_no=0, passlog=None):
    """The ffmpeg command. P = plan() (made here when not given)."""
    P = P or plan(desc, o, target_gb if target_gb is not None else desc["size"] / 1024 ** 3 * 2)
    cont = P["cont"]
    cmd = [fio.ffmpeg_bin(), "-hide_banner", "-v", "error", "-y", "-progress", "pipe:1", "-nostats"]
    if seek is not None:
        cmd += ["-ss", f"{seek:.3f}"]
    if seconds is not None:
        cmd += ["-t", f"{seconds:.3f}"]
    cmd += ["-i", desc["path"]]
    n_in = 1
    ch_in = None
    for p in extra_in or []:
        cmd += ["-i", p]
        ch_in = n_in
        n_in += 1
    encode = shrink or P["video_encode"]
    vfilters = (FP.tonemap_filters() if P["tonemap"] else []) + (P["vf"] if encode else [])
    if encode and P["burn"] is not None:
        st = desc["subs"][P["burn"]]
        text = st.get("codec_name") not in FP.PICTURE_SUBS
        lay = P["lay"] if str(o.get("subs")).startswith("3D") else None
        g = [f"[0:v:0]{','.join(vfilters) or 'null'}[vbase]"]
        g += FP.sub_graph("vbase", desc, P["burn"], P["width"], P["height"], lay, desc["fps"] or "24",
                          seconds or desc["duration"], sub_file="sub.ass" if text else None)
        cmd += ["-filter_complex", ";".join(g), "-map", "[vout]"]
    else:
        cmd += ["-map", "0:v:0"]
        if encode and vfilters:
            cmd += ["-vf", ",".join(vfilters)]
    tracks = audio_tracks_plan(desc, o, cont) if desc["audio"] else []
    if pass_no != 1:
        for t in tracks:
            cmd += ["-map", f"0:a:{t['src']}"]
        smap, scodec, _ = subs_plan(desc, o, cont)
        cmd += smap
    else:
        scodec = []
    cmd += ["-map_metadata", "0"]
    ch_mode = o.get("chapters", "Keep")
    if ch_in is not None:
        cmd += ["-map_chapters", str(ch_in)]
    elif ch_mode == "None" or cont not in FP.CHAPTERS_OK:
        cmd += ["-map_chapters", "-1"]
    else:
        cmd += ["-map_chapters", "0"]
    if encode:
        enc, vargs, pix = video_args(desc, o, P, target_gb or 99.0, factor, encoder, shrink)
        if pass_no:
            vargs = list(vargs)
            if enc == "libx265" and "-x265-params" in vargs:
                k = vargs.index("-x265-params")
                vargs[k + 1] = FP.pass_args(enc, pass_no, passlog)[1]
            else:
                vargs += FP.pass_args(enc, pass_no, passlog)
        cmd += vargs + (pix if P["codec"] not in FP.EDITING else [])
        if P["tonemap"]:
            cmd += ["-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709"]
        else:
            for k, flag in (("color_primaries", "-color_primaries"), ("color_transfer", "-color_trc"),
                            ("color_space", "-colorspace")):
                if k in desc["colour"]:
                    cmd += [flag, desc["colour"][k]]
            if FP.is_hdr(desc) and enc == "libx265":
                meta = FP.hdr_meta(desc["path"])
                k = cmd.index("-x265-params") if "-x265-params" in cmd else None
                extra = "hdr10=1:repeat-headers=1" + (":" + meta if meta else "")
                if k is not None:
                    cmd[k + 1] += ":" + extra
                else:
                    cmd += ["-x265-params", extra]
        if cont == "avi" and P["codec"] == "H.264":
            cmd += ["-bf", "0"]                          # AVI can't time B-frames
        if P["codec"] == "H.265" and cont in ("mp4", "mov"):
            cmd += ["-tag:v", "hvc1"]                    # 🍎 Apple players need this name
    else:
        cmd += ["-c:v", "copy"]
        if desc["vcodec"] == "hevc" and cont in ("mp4", "mov"):
            cmd += ["-tag:v", "hvc1"]
    cmd += ["-fps_mode", "passthrough"]                  # 🎬 every frame exactly as it was
    if pass_no == 1:
        return cmd + ["-an", "-sn", "-f", "null", os.devnull]
    a_args = []
    if tracks:
        a_args, _ = audio_plan(desc, o)
    cmd += a_args + scodec
    out_lay = P["lay"] if encode else P["src_lay"]
    if cont in ("mp4", "mov"):
        cmd += ["-movflags", "+faststart"]
        if desc["info"].fps_str:
            cmd += ["-video_track_timescale", str(fio.timescale(desc["info"].fps_str))]
    elif cont == "mkv" and out_lay in FP.STEREO_TAG:
        cmd += ["-metadata:s:v:0", f"stereo_mode={FP.STEREO_TAG[out_lay]}"]
    elif cont == "mkv" and desc.get("stereo"):
        cmd += ["-metadata:s:v:0", "stereo_mode=mono"]   # now 2D / anaglyph: no 3D flag
    elif cont in ("ts", "m2ts"):
        cmd += ["-f", "mpegts"] + (["-mpegts_m2ts_mode", "1"] if cont == "m2ts" else [])
    elif cont == "avi":
        cmd += ["-f", "avi"]
    return cmd + [out]


def _run(cmd, duration, progress, stop, label, cwd=None):
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, creationflags=NO_WINDOW,
                         cwd=cwd)
    err = []
    threading.Thread(target=lambda: err.extend(p.stderr), daemon=True).start()
    try:
        for line in p.stdout:
            if stop is not None and stop.is_set():
                p.kill()
                raise InterruptedError
            if line.startswith("out_time_us=") or line.startswith("out_time_ms="):
                try:
                    t = int(line.split("=")[1]) / 1e6
                    if progress and duration:
                        progress(stage=label, fraction=min(1.0, t / duration))
                except ValueError:
                    pass
        p.wait()
    finally:
        if p.poll() is None:
            p.kill()
    if p.returncode != 0:
        raise RuntimeError("ffmpeg: " + "".join(err).strip()[-400:])


def recycle(path):
    """To the Recycle Bin (Windows) - elsewhere deleted."""
    if os.name == "nt":
        try:
            import ctypes
            from ctypes import wintypes

            class SHFILEOPSTRUCTW(ctypes.Structure):
                _fields_ = [("hwnd", wintypes.HWND), ("wFunc", wintypes.UINT), ("pFrom", wintypes.LPCWSTR),
                            ("pTo", wintypes.LPCWSTR), ("fFlags", ctypes.c_ushort), ("fAnyOperationsAborted",
                            wintypes.BOOL), ("hNameMappings", ctypes.c_void_p), ("lpszProgressTitle",
                            wintypes.LPCWSTR)]
            op = SHFILEOPSTRUCTW(None, 3, os.path.abspath(path) + "\0", None, 0x0040 | 0x0010 | 0x0004 | 0x0400,
                                 False, None, None)          # FO_DELETE, ALLOWUNDO | NOCONFIRMATION | SILENT | NOERRORUI
            if ctypes.windll.shell32.SHFileOperationW(ctypes.byref(op)) == 0 and not os.path.exists(path):
                return True
        except Exception:       # noqa
            pass
    try:
        os.remove(path)
        return True
    except OSError:
        return False


def _prepare(desc, o, P, work, log, stop):
    """Files the command needs in the work folder: the subtitle to draw, the chapters."""
    extra = []
    if P["burn"] is not None and desc["subs"][P["burn"]].get("codec_name") not in FP.PICTURE_SUBS:
        FP.extract_text_sub(desc["path"], P["burn"], work)
    if "chapters" in P["reasons"]:
        log("   📑 finding the scene changes for chapters…")
        starts = FP.make_chapters(desc["duration"], FP.scene_times(desc["path"], stop=stop))
        extra.append(FP.chapters_file(starts, desc["duration"], work))
    return extra


def finish(path, o, chosen, target_gb, log=print, progress=None, stop=None, check=None, encoder=None):
    """Do the confirmed actions (chosen = set of action keys) - shrinking to target_gb. -> the finished movie"""
    desc = describe(path)
    o = masked(o, chosen)
    if "container" not in chosen:
        o["container"] = desc["ext"] if desc["ext"] in CONTAINERS else "mkv"
    P = plan(desc, o, target_gb)
    shrink = "shrink" in chosen and "shrink" in P["reasons"]
    work_keys = (set(P["reasons"]) & WORK_KEYS & (set(chosen) | {"container"})) - ({"shrink"} if not shrink else
                                                                                    set())
    if "container" in work_keys and desc["ext"] == P["cont"]:
        work_keys.discard("container")
    if not work_keys:
        log(f"📦 {os.path.basename(path)}: nothing to do.")
        return path
    o["container"] = P["cont"]
    encode = shrink or P["video_encode"]
    out = out_path_for(path, o, replace="recycle" in chosen)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    tmp = os.path.splitext(out)[0] + ".part." + P["cont"]
    limit = float(target_gb) * 1024 ** 3
    t0 = time.time()
    what = []
    if shrink:
        what.append(f"quality '{o.get('quality')}'" if P["quality"] else f"shrinking to {float(target_gb):.1f} GB")
    what += [{"layout": f"3D layout → {o.get('layout')}", "resize": f"{P['width']}×{P['height']}",
              "hdr": "HDR → normal colour", "burn": "subtitles drawn in", "editing": P["codec"],
              "sound": "sound", "chapters": "chapters"}[k] for k in sorted(work_keys - {"shrink", "container"})]
    if "container" in work_keys or not what:
        what.append(f"saving as {CONTAINERS[P['cont']]}")
    log(f"📦 {os.path.basename(path)}: " + ", ".join(what) + "…")
    work = tempfile.mkdtemp(prefix="aio3d_final_")
    try:
        extra = _prepare(desc, o, P, work, log, stop)
        from .repair_video import Clock
        factor = 1.0
        enc_name = None
        if encode and P["codec"] not in FP.EDITING:
            enc_name = encoder or FP.pick_encoder(P["codec"], P["width"])
        two = (encode and not P["quality"] and o.get("accuracy", "").startswith("2-pass") and enc_name
               and FP.two_pass_ok(enc_name))
        for attempt in range(2):
            label = "📦 Final step: " + ("re-encoding" if encode else "re-packaging")
            if two:
                log("   2-pass: first look through the movie…")
                plog = os.path.join(work, "pass")
                _run(build_cmd(desc, o, tmp, shrink, target_gb, factor, enc_name, P=P, extra_in=extra, pass_no=1,
                               passlog=plog), desc["duration"], Clock(progress), stop, label + " (pass 1 of 2)",
                     cwd=work)
                cmd = build_cmd(desc, o, tmp, shrink, target_gb, factor, enc_name, P=P, extra_in=extra, pass_no=2,
                                passlog=plog)
                label += " (pass 2 of 2)"
            else:
                cmd = build_cmd(desc, o, tmp, shrink, target_gb, factor, enc_name, P=P, extra_in=extra)
            _run(cmd, desc["duration"], Clock(progress), stop, label, cwd=work)
            out_lay = P["lay"] if encode else P["src_lay"]
            if P["cont"] in ("mp4", "mov") and out_lay in FP.STEREO_TAG:        # 🥽 the 3D flag for VR players
                try:
                    from .mp4meta import inject_st3d
                    inject_st3d(tmp, FP.STEREO_TAG[out_lay], log=lambda m: None)
                except Exception:       # noqa
                    pass
            size = os.path.getsize(tmp)
            if not shrink or P["quality"] or size <= limit:
                break
            factor *= 0.92 * limit / size
            log(f"   {mb(size)} - a little too big, once more slightly smaller…")
        else:
            os.remove(tmp)
            raise RuntimeError(f"it could not be made as small as {float(target_gb):.1f} GB - the sound takes too "
                               "much room (choose 'AAC stereo' under Sound in More settings, or a bigger size)")
        if shrink and P["quality"] and os.path.getsize(tmp) >= desc["size"] and not (work_keys - {"shrink",
                                                                                                    "container"}):
            os.remove(tmp)
            log(f"   🎚 at quality '{o.get('quality')}' it would be {mb(os.path.getsize(path))} or more - the original "
                "picture is already smaller: kept as it is.")
            if "container" in work_keys:
                return finish(path, dict(o, size_mode="Size I choose"), set(chosen) - {"shrink"}, 999.0, log,
                              progress, stop, check, encoder)
            return path
        ok, msgs = True, []
        try:                                                 # 🔎 the new file is checked against the original
            if check is None:
                from .outcheck import check as check
            ok, msgs = check(tmp, path)
        except Exception as e:      # noqa
            msgs = [f"(check skipped: {type(e).__name__})"]
        if not ok:
            os.remove(tmp)
            raise RuntimeError("the new file did not pass the check: " + "; ".join(m for m in msgs if "⚠" in m))
        nd = describe(tmp)
        want_aspect = (P["width"] / max(P["height"], 1)) if (encode and "layout" in work_keys) else desc["aspect"]
        if abs(nd["fps_f"] - desc["fps_f"]) > 0.01 or abs(nd["aspect"] - want_aspect) > 0.02:
            os.remove(tmp)
            raise RuntimeError("frame rate or aspect ratio changed - the original is kept")
        score = None
        if encode and o.get("score", True) and not (work_keys & {"layout", "burn", "hdr"}):
            try:                                             # 🎯 how close to the original?
                score, how = FP.quality_score(tmp, path, desc["duration"], ref_size=(desc["width"], desc["height"]),
                                              stop=stop)
                if score is not None:
                    log(f"   🎯 Quality score: {score:.0f}/100 ({how}) - {FP.score_words(score)}.")
            except InterruptedError:
                raise
            except Exception:       # noqa
                pass
        if os.path.abspath(out) == os.path.abspath(path):       # same name: the original makes room first
            if recycle(path):
                log(f"   🗑 the original ({mb(desc['size'])}) is in the Recycle Bin.")
            os.replace(tmp, out)
        else:
            os.replace(tmp, out)
            if "recycle" in chosen and recycle(path):
                log(f"   🗑 the original ({mb(desc['size'])}) is in the Recycle Bin.")
        if o.get("contact_sheet"):
            try:                                             # 🖼 16 moments + the details, next to the movie
                FP.contact_sheet(out, os.path.splitext(out)[0] + " - contact sheet.jpg",
                                 extra=(f"quality {score:.0f}/100" if score is not None else ""))
            except Exception as e:      # noqa
                log(f"   (contact sheet skipped: {type(e).__name__})")
        if o.get("preset") in FP.DEVICE_RULES:
            ok_, m_ = FP.will_it_play(out, o["preset"])     # ✅ right for the chosen device?
            for m in m_:
                log("   " + m)
        log(f"📦 Done: {out} - {mb(os.path.getsize(out))} ({gb(os.path.getsize(out))}), "
            f"{aspect_name(nd['aspect'])}, {desc['fps_f']:.3f} fps - ⏱ took {_dur(time.time() - t0)}.")
        from . import tab_learning_sync
        tab_learning_sync.observe_job(
            "finish", path, dict(o, target_size_gb=target_gb, model=o.get("codec", "")),
            time.time() - t0, True, out, float(desc.get("duration") or 0), quality=score, log=log)
        return out
    finally:
        shutil.rmtree(work, ignore_errors=True)
        try:
            if os.path.exists(tmp):
                os.remove(tmp)
        except OSError:
            pass


def test_encode(path, o, chosen, target_gb, seconds=30.0, log=print, progress=None, stop=None, folder=None):
    """🧪 30 seconds from the middle with exactly these settings -> dict(out, projected (bytes), score, how).
    Play it to judge the picture; the projected size is what the whole movie comes to."""
    desc = describe(path)
    o = masked(o, chosen)
    if "container" not in chosen:
        o["container"] = desc["ext"] if desc["ext"] in CONTAINERS else "mkv"
    o["chapters"] = "Keep"
    P = plan(desc, o, target_gb)
    P["reasons"].pop("chapters", None)
    shrink = "shrink" in chosen and "shrink" in P["reasons"]
    seconds = min(seconds, max(desc["duration"] - 1, 1))
    mid = max(0.0, desc["duration"] / 2 - seconds / 2)
    folder = folder or os.path.join(tempfile.gettempdir(), "All In One Cinema 3D Deluxe - test encodes")
    os.makedirs(folder, exist_ok=True)
    base = os.path.splitext(os.path.basename(path))[0]
    out = os.path.join(folder, f"{base} - {int(seconds)} s test.{P['cont']}")
    work = tempfile.mkdtemp(prefix="aio3d_test_")
    try:
        if P["burn"] is not None and desc["subs"][P["burn"]].get("codec_name") not in FP.PICTURE_SUBS:
            r = fio.run([fio.ffmpeg_bin(), "-v", "error", "-y", "-ss", f"{mid:.3f}", "-i", path,
                         "-map", f"0:s:{P['burn']}", os.path.join(work, "sub.ass")])
            if r.returncode != 0:
                raise RuntimeError("the subtitle could not be read")
        cmd = build_cmd(desc, o, out, shrink, target_gb, 1.0, None, P=P, seek=mid, seconds=seconds)
        from .repair_video import Clock
        _run(cmd, seconds, Clock(progress), stop, "🧪 Test encode", cwd=work)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    size = os.path.getsize(out)
    projected = int(size * desc["duration"] / seconds)
    score, how = None, ""
    if (shrink or P["video_encode"]) and not ({"layout", "burn", "hdr"} & set(P["reasons"])):
        try:
            n = 3
            pieces = [(seconds * (k + 0.5) / n - 2, mid + seconds * (k + 0.5) / n - 2) for k in range(n)]
            score, how = FP.quality_score(out, path, desc["duration"], ref_size=(desc["width"], desc["height"]),
                                          pairs=pieces, seconds=4.0, stop=stop)
        except InterruptedError:
            raise
        except Exception:       # noqa
            pass
    log(f"🧪 Test of {os.path.basename(path)}: {mb(size)} for {seconds:.0f} s → the whole movie about "
        f"{gb(projected)}" + (f" · 🎯 quality {score:.0f}/100 ({how}) - {FP.score_words(score)}" if score is not None
                              else "") + f" · {out}")
    return dict(out=out, projected=projected, score=score, how=how)


def _dur(sec):
    from .repair_video import fmt_dur
    return fmt_dur(sec)


def estimate_seconds(desc, shrink, o=None):
    """⏱ About how long the final step takes for a movie: re-packaging ~ reading the file; shrinking ~ an encode
    (hardware encoders ~6x, CPU ~1x real time for 1080p; slower for bigger pictures / Best / 2-pass)."""
    if not shrink:
        return 20 + desc["size"] / (200 * 1024 ** 2)        # ~200 MB/s
    o = o or DEFAULTS
    px = desc["width"] * desc["height"] / (1920 * 1080)
    codec = FP.resolve(desc, o)[0]
    if codec in FP.EDITING:
        return 20 + desc["duration"] * max(0.3, px) / 3.0
    enc = FP.pick_encoder(codec, desc["width"])
    rt = 6.0 if FP.hardware(enc) else 0.4 if enc in ("libvpx-vp9", "libsvtav1") else 1.0
    rt *= {"Fast": 1.5, "Best": 0.6}.get(o.get("speed"), 1.0)
    t = 20 + desc["duration"] * max(0.3, px) / rt
    if o.get("accuracy", "").startswith("2-pass") and FP.two_pass_ok(enc):
        t *= 1.6
    return t
