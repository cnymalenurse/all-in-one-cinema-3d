# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""📦 Final step - the extras (version 1.3.0): device presets, more file types and codecs, quality mode, 2-pass,
3D layouts (side-by-side / top-bottom / anaglyph / 2D), sound levelling + night mode + track choice + headphone
downmix, 3D-aware and burned-in subtitles, HDR kept or turned into normal colour, chapters made from the scenes,
a 30-second test, a quality score, a contact sheet and a "will it play?" check for the chosen device.

Everything here only PLANS ffmpeg arguments or checks files - finisher.py runs it."""
import json
import os
import subprocess
import tempfile

from . import ffmpeg_io as fio

NO_WINDOW = 0x08000000 if os.name == "nt" else 0

# ------------------------------------------------------------------ device presets
AUTO = "Auto (best for this PC)"
PRESETS = {
    "None - my own settings": {},
    "🥽 Meta Quest / VR headset": dict(container="mp4", codec="H.265", layout="Full side-by-side",
                                       audio="AAC stereo (small)", ten_bit="Auto (keep)"),
    "📺 3D TV - half side-by-side": dict(container="mp4", codec="H.264", layout="Half side-by-side",
                                        resolution="1080p", audio="AC-3 5.1 (home cinema)", ten_bit="8-bit"),
    "📺 3D TV - top-bottom": dict(container="mp4", codec="H.264", layout="Half top-bottom", resolution="1080p",
                                 audio="AC-3 5.1 (home cinema)", ten_bit="8-bit"),
    "🕶 AR glasses (XREAL, VITURE…)": dict(container="mp4", codec="H.265", layout="Full side-by-side",
                                          resolution="1080p", audio="AAC stereo (small)"),
    "🍎 Apple Vision Pro (3D player apps)": dict(container="mp4", codec="H.265", layout="Full side-by-side",
                                                audio="AAC stereo (small)"),
    "🔴🔵 Red/cyan glasses (anaglyph)": dict(container="mp4", codec="H.264", layout="Anaglyph red/cyan",
                                         ten_bit="8-bit"),
    "🖥 2D copy (no 3D needed)": dict(container="mp4", codec="H.265", layout="2D (left eye only)"),
    "💿 Blu-ray player / media box (M2TS)": dict(container="m2ts", codec="H.264", resolution="1080p",
                                                audio="AC-3 5.1 (home cinema)", ten_bit="8-bit"),
    "📼 Old player (AVI)": dict(container="avi", codec="MPEG-4 (old AVI players)", resolution="720p",
                               audio="MP3 stereo (AVI)", subs="None", ten_bit="8-bit"),
    "🌐 Web / browser (WebM)": dict(container="webm", codec="AV1", audio="Opus stereo (smallest)"),
    "✂ Video editing (ProRes)": dict(container="mov", codec="ProRes 422 HQ (editing)", audio="Keep all tracks"),
    "🗄 Lossless archive (FFV1)": dict(container="mkv", codec="FFV1 lossless (archive)", audio="Keep all tracks"),
}
PRESET_NOTES = {
    "🍎 Apple Vision Pro (3D player apps)":
        "Full side-by-side H.265 - plays in 3D in player apps such as Moon Player or Reality Player. Apple's own "
        "'spatial video' (MV-HEVC) needs Apple's tools on a Mac - ffmpeg can't make it yet.",
    "🥽 Meta Quest / VR headset": "Quest 3 also plays AV1; Quest 2 needs H.265 or H.264.",
    "📺 3D TV - half side-by-side": "Most 3D TVs: press the 3D button and choose Side-by-Side.",
    "📺 3D TV - top-bottom": "Most 3D TVs: press the 3D button and choose Top-Bottom.",
    "📼 Old player (AVI)": "AVI is from the 1990s: no H.265, no 3D flag and no text subtitles - files are bigger.",
}

# ------------------------------------------------------------------ file types and codecs
CONTAINERS = {"mp4": "MP4", "mkv": "MKV", "mov": "MOV", "m2ts": "M2TS", "ts": "TS", "webm": "WebM", "avi": "AVI"}
CONTAINER_TIPS = {"mp4": "plays on every TV, phone and headset", "mkv": "keeps every kind of sound and subtitle",
                  "mov": "Apple devices and video editors", "m2ts": "Blu-ray players and media boxes",
                  "ts": "TVs and media players playing from USB", "webm": "web browsers (AV1 or VP9 + Opus)",
                  "avi": "very old players only (MPEG-4/H.264 + MP3)"}
CODECS = {AUTO: [],
          "H.265": ["hevc_nvenc", "hevc_amf", "hevc_qsv", "libx265"],
          "H.264": ["h264_nvenc", "h264_amf", "h264_qsv", "libx264"],
          "AV1": ["av1_nvenc", "av1_amf", "av1_qsv", "libsvtav1"],
          "VP9 (WebM)": ["vp9_qsv", "libvpx-vp9"],
          "MPEG-4 (old AVI players)": ["libxvid", "mpeg4"],
          "ProRes 422 HQ (editing)": ["prores_ks"],
          "DNxHR HQ (editing)": ["dnxhd"],
          "FFV1 lossless (archive)": ["ffv1"]}
EDITING = {"ProRes 422 HQ (editing)", "DNxHR HQ (editing)", "FFV1 lossless (archive)"}
CODEC_STREAM = {"H.265": "hevc", "H.264": "h264", "AV1": "av1", "VP9 (WebM)": "vp9", "MPEG-4 (old AVI players)": "mpeg4",
                "ProRes 422 HQ (editing)": "prores", "DNxHR HQ (editing)": "dnxhd", "FFV1 lossless (archive)": "ffv1"}
VIDEO_OK = {"mp4": {"h264", "hevc", "av1", "mpeg4", "vp9"},
            "mov": {"h264", "hevc", "prores", "dnxhd", "mpeg4"},
            "m2ts": {"h264", "hevc", "mpeg2video", "vc1"}, "ts": {"h264", "hevc", "mpeg2video"},
            "webm": {"av1", "vp9", "vp8"}, "avi": {"mpeg4", "h264", "msmpeg4v3"}, "mkv": None}   # None = anything
REMUX_OK = {"avi": {"mpeg4", "msmpeg4v3"}}     # H.264 with B-frames gets the wrong timing in AVI: re-encoded
CODEC_FOR = {"webm": ["AV1", "VP9 (WebM)"], "avi": ["MPEG-4 (old AVI players)", "H.264"], "m2ts": ["H.264", "H.265"],
             "ts": ["H.264", "H.265"], "mov": ["H.265", "H.264", "ProRes 422 HQ (editing)", "DNxHR HQ (editing)"],
             "mp4": ["H.265", "H.264", "AV1"], "mkv": list(CODEC_STREAM)}
AUDIO_OK = {"mp4": {"aac", "ac3", "eac3", "mp3", "opus", "alac", "flac"},
            "mov": {"aac", "ac3", "eac3", "alac", "mp3", "pcm_s16le", "pcm_s24le"},
            "m2ts": {"aac", "ac3", "eac3", "mp3", "dts", "truehd", "pcm_bluray"},
            "ts": {"aac", "ac3", "eac3", "mp3", "dts"}, "webm": {"opus", "vorbis"}, "avi": {"mp3", "ac3", "pcm_s16le"},
            "mkv": None}
CHAPTERS_OK = {"mp4", "mkv", "mov"}
TEXT_SUBS = {"subrip", "srt", "ass", "ssa", "mov_text", "webvtt", "text"}
PICTURE_SUBS = {"hdmv_pgs_subtitle", "dvd_subtitle", "dvb_subtitle", "xsub"}

LAYOUTS = ("Keep", "Full side-by-side", "Half side-by-side", "Full top-bottom", "Half top-bottom",
           "Anaglyph red/cyan", "2D (left eye only)")
_S3D_IN = {"full_sbs": "sbsl", "half_sbs": "sbs2l", "full_ou": "abl", "half_ou": "ab2l"}
_S3D_OUT = {"Full side-by-side": ("sbsl", "full_sbs"), "Half side-by-side": ("sbs2l", "half_sbs"),
            "Full top-bottom": ("abl", "full_ou"), "Half top-bottom": ("ab2l", "half_ou"),
            "Anaglyph red/cyan": ("arcd", None), "2D (left eye only)": ("ml", None)}
STEREO_TAG = {"full_sbs": "left_right", "half_sbs": "left_right", "full_ou": "top_bottom", "half_ou": "top_bottom"}

TEN_BIT = ("Auto (keep)", "Always 10-bit", "8-bit")
SIZE_MODES = ("Size I choose", "Quality level")
QUALITY = ("Very high", "High", "Good", "Small")
QUALITY_FACTOR = {"Very high": 1.5, "High": 1.0, "Good": 0.7, "Small": 0.45}
ACCURACY = ("Normal (1 pass)", "2-pass (most exact size, slower)")
AUDIO_TRACKS = ("All tracks", "First track only", "My language only")
LOUDNESS = ("Off", "Level the volume", "Night mode (quiet loud parts)")
CHANNELS = ("Keep", "Stereo for headphones")
SUBS = ("Keep", "None", "Burn in (always shown)", "3D subtitles (both eyes)")
HDR = ("Keep HDR", "Convert to normal colour (SDR)")
CHAPTERS = ("Keep", "Make from the scenes (if none)", "None")
WHEN_DONE = ("Nothing", "Put the PC to sleep")

EXTRA_DEFAULTS = dict(preset="None - my own settings", layout="Keep", ten_bit="Auto (keep)", size_mode="Size I choose",
                      quality="High", accuracy="Normal (1 pass)", audio_tracks="All tracks", audio_lang="eng",
                      drop_commentary=False, loudness="Off", channels="Keep", hdr="Keep HDR", chapters="Keep",
                      contact_sheet=True, score=True, when_done="Nothing")


def apply_preset(o, name):
    """The preset's settings over yours (the rest stays)."""
    o = dict(o)
    o.update(PRESETS.get(name, {}))
    o["preset"] = name
    return o


# ------------------------------------------------------------------ ffmpeg abilities
_FILTERS = {}


def has_filter(name):
    if name not in _FILTERS:
        try:
            r = fio.run([fio.ffmpeg_bin(), "-hide_banner", "-filters"])
            names = {ln.split()[1] for ln in (r.stdout or "").splitlines() if len(ln.split()) > 2 and
                     ln[:1] == " "}
            for n in ("zscale", "tonemap", "libvmaf", "ssim", "subtitles", "loudnorm", "stereo3d", "acompressor"):
                _FILTERS[n] = n in names
        except Exception:       # noqa
            pass
        _FILTERS.setdefault(name, False)
    return _FILTERS[name]


def is_hdr(desc):
    return (desc.get("colour") or {}).get("color_transfer") in ("smpte2084", "arib-std-b67")


# ------------------------------------------------------------------ codec / file type
def hw_av1():
    return any(fio.encoder_works(e) for e in ("av1_nvenc", "av1_amf", "av1_qsv"))


def resolve(desc, o):
    """(codec, container, notes): Auto picks AV1 on graphics cards that make it (RTX 40, RX 7000, Arc), else
    H.265; a codec the file type can't hold is swapped for one it can (and you are told)."""
    notes = []
    cont, codec = o.get("container", "mp4"), o.get("codec", "H.265")
    if codec == AUTO:
        codec = "AV1" if cont in ("mp4", "mkv", "webm") and hw_av1() else "H.265"
        if codec == "AV1":
            notes.append("🤖 Auto: AV1 on your graphics card - the smallest files (plays on PCs, Quest 3, phones from "
                         "about 2021; choose H.265 for older players)")
    if codec in EDITING:
        if cont not in ("mov", "mkv") and codec != "FFV1 lossless (archive)":
            notes.append(f"{codec} needs MOV or MKV - saved as MOV")
            cont = "mov"
        elif codec == "FFV1 lossless (archive)" and cont != "mkv":
            notes.append("FFV1 needs MKV - saved as MKV")
            cont = "mkv"
    ok = VIDEO_OK.get(cont)
    if ok is not None and CODEC_STREAM.get(codec) not in ok:
        new = CODEC_FOR[cont][0]
        if cont == "webm" and new == "AV1" and not (hw_av1() or fio.encoder_works("libsvtav1")):
            new = "VP9 (WebM)"
        notes.append(f"{CONTAINERS[cont]} can't hold {codec} - {new} is used")
        codec = new
    return codec, cont, notes


def pick_encoder(codec, width):
    names = list(CODECS.get(codec) or CODECS["H.265"])
    if width > 4096 and codec == "H.264":                # H.264 can't go past 4096 px wide
        names = CODECS["H.265"]
    if getattr(fio, "FORCE_CPU_ENCODER", False):
        names = [n for n in names if not n.endswith(("_nvenc", "_amf", "_qsv"))] or names
    for n in names:
        if fio.encoder_works(n):
            return n
    for n in CODECS["H.265"] + CODECS["H.264"]:
        if fio.encoder_works(n):
            return n
    return "libx264"


def hardware(enc):
    return enc.endswith(("_nvenc", "_amf", "_qsv"))


# ------------------------------------------------------------------ 3D layout + picture size
def source_layout(desc):
    a = desc["width"] / max(desc["height"], 1)
    if desc.get("stereo") == "top_bottom":
        return "full_ou" if a < 1.2 else "half_ou"
    if desc.get("stereo") == "left_right" or a >= 3.0:
        return "full_sbs" if a >= 3.0 else "half_sbs"
    return None


def geometry(desc, o, res_limit):
    """(width, height, output layout, filters, notes) - eye shapes always kept (never stretched)."""
    src = source_layout(desc)
    want = o.get("layout", "Keep")
    notes = []
    if want != "Keep" and not src:
        notes.append("this movie is 2D - the 3D layout setting is skipped")
        want = "Keep"
    w, h, sar = desc["width"], desc["height"], desc.get("sar", 1.0) or 1.0
    if want == "Keep" or _S3D_OUT[want][1] == src:
        lim = res_limit * 2 if res_limit and src == "full_ou" else res_limit
        if not lim or h <= lim:
            return w, h, src, [], notes
        k = lim / h
        return int(round(w * k / 2)) * 2, lim, src, [f"scale={int(round(w * k / 2)) * 2}:{lim}:flags=lanczos"], notes
    # one eye's real (shown) shape
    ew, eh = {"full_sbs": (w / 2, h), "half_sbs": (w, h), "full_ou": (w, h / 2), "half_ou": (w, h)}[src]
    ew *= sar
    if res_limit and eh > res_limit:
        ew, eh = ew * res_limit / eh, res_limit
    ew, eh = int(round(ew / 2)) * 2, int(round(eh / 2)) * 2
    code, lay = _S3D_OUT[want]
    ow, oh = {"full_sbs": (2 * ew, eh), "half_sbs": (ew, eh), "full_ou": (ew, 2 * eh), "half_ou": (ew, eh),
              None: (ew, eh)}[lay]
    f = [f"stereo3d={_S3D_IN[src]}:{code}", f"scale={ow}:{oh}:flags=lanczos", "setsar=1"]
    return ow, oh, lay, f, notes


def eye_box(w, h, lay):
    """[(x, y, w, h)] of each eye in the stored frame (one box for 2D)."""
    if lay in ("full_sbs", "half_sbs"):
        return [(0, 0, w // 2, h), (w // 2, 0, w // 2, h)]
    if lay in ("full_ou", "half_ou"):
        return [(0, 0, w, h // 2), (0, h // 2, w, h // 2)]
    return [(0, 0, w, h)]


# ------------------------------------------------------------------ the quality level (instead of a size)
_CQ = {"libx265": (18, 21, 24, 28), "libx264": (17, 20, 23, 27), "libsvtav1": (22, 27, 32, 38),
       "hevc_nvenc": (20, 23, 26, 30), "h264_nvenc": (19, 22, 25, 29), "av1_nvenc": (24, 28, 32, 37),
       "libvpx-vp9": (24, 30, 34, 40), "mpeg4": (2, 3, 5, 8), "libxvid": (2, 3, 5, 8)}


def quality_args(enc, level, speed="Balanced"):
    q = QUALITY.index(level) if level in QUALITY else 1
    best, fast = speed == "Best", speed == "Fast"
    if enc.endswith("_nvenc"):
        v = _CQ.get(enc, _CQ["hevc_nvenc"])[q]
        return ["-c:v", enc, "-preset", "p6" if best else "p4" if fast else "p5", "-tune", "hq", "-rc", "vbr",
                "-cq", str(v), "-b:v", "0", "-spatial-aq", "1", "-temporal-aq", "1"]
    if enc.endswith("_amf"):
        v = _CQ["hevc_nvenc"][q]
        return ["-c:v", enc, "-rc", "cqp", "-qp_i", str(v), "-qp_p", str(v + 2), "-qp_b", str(v + 4)]
    if enc.endswith("_qsv"):
        return ["-c:v", enc, "-global_quality", str(_CQ["hevc_nvenc"][q])]
    if enc == "libsvtav1":
        return ["-c:v", enc, "-preset", "6" if best else "10" if fast else "8", "-crf", str(_CQ[enc][q])]
    if enc == "libvpx-vp9":
        return ["-c:v", enc, "-crf", str(_CQ[enc][q]), "-b:v", "0", "-row-mt", "1",
                "-deadline", "good", "-cpu-used", "4" if fast else "1" if best else "2"]
    if enc in ("mpeg4", "libxvid"):
        return ["-c:v", enc, "-q:v", str(_CQ[enc][q])] + (["-vtag", "XVID"] if enc == "mpeg4" else [])
    preset = "slow" if best else "fast" if fast else "medium"
    return ["-c:v", enc, "-preset", preset, "-crf", str(_CQ.get(enc, _CQ["libx264"])[q])] + (
        ["-x265-params", "log-level=error"] if enc == "libx265" else [])


def rate_args(enc, bitrate, speed="Balanced"):
    """Bitrate-targeted settings for the encoders ffmpeg_io doesn't know (VP9, MPEG-4)."""
    b = int(bitrate)
    if enc == "libvpx-vp9":
        return ["-c:v", enc, "-b:v", str(b), "-row-mt", "1", "-deadline", "good",
                "-cpu-used", "4" if speed == "Fast" else "1" if speed == "Best" else "2"]
    if enc in ("mpeg4", "libxvid"):
        return ["-c:v", enc, "-b:v", str(b), "-maxrate", str(b * 2), "-bufsize", str(b * 4)] + (
            ["-vtag", "XVID"] if enc == "mpeg4" else [])
    return None


def editing_args(codec, ten):
    if codec.startswith("ProRes"):
        return ["-c:v", "prores_ks", "-profile:v", "3", "-vendor", "apl0", "-pix_fmt", "yuv422p10le"]
    if codec.startswith("DNxHR"):
        return ["-c:v", "dnxhd", "-profile:v", "dnxhr_hq", "-pix_fmt", "yuv422p"]
    return ["-c:v", "ffv1", "-level", "3", "-slices", "16", "-slicecrc", "1", "-g", "1",
            "-pix_fmt", "yuv420p10le" if ten else "yuv420p"]


def editing_bytes(codec, w, h, fps, dur):
    """About how big an editing / archive copy gets (they don't shrink)."""
    mbps = {"ProRes 422 HQ (editing)": 220, "DNxHR HQ (editing)": 180, "FFV1 lossless (archive)": 300}[codec]
    return int(mbps * 1e6 * (w * h) / (1920 * 1080) * max(fps, 1) / 30 * dur / 8)


def two_pass_ok(enc):
    return enc in ("libx264", "libx265", "libvpx-vp9", "mpeg4", "libxvid")


def pass_args(enc, n, logfile):
    if enc == "libx265":
        return ["-x265-params", f"log-level=error:pass={n}:stats={logfile}.x265"]
    return ["-pass", str(n), "-passlogfile", logfile]


# ------------------------------------------------------------------ HDR
def hdr_meta(path):
    """Mastering display + light levels of an HDR10 movie (from its first frame) for x265."""
    try:
        r = fio.run([fio.ffprobe_bin(), "-v", "error", "-select_streams", "v:0", "-read_intervals", "%+#1",
                     "-show_frames", "-show_entries", "frame=side_data_list", "-of", "json", path])
        sd = (json.loads(r.stdout).get("frames") or [{}])[0].get("side_data_list") or []
    except Exception:       # noqa
        return ""
    out = []

    def n(v):
        a, b = (str(v) + "/1").split("/")[:2]
        return float(a) / float(b or 1)
    for s in sd:
        t = s.get("side_data_type", "")
        try:
            if "Mastering" in t:
                g = lambda k, m: int(round(n(s[k]) * m))       # noqa
                out.append("master-display=G({},{})B({},{})R({},{})WP({},{})L({},{})".format(
                    g("green_x", 50000), g("green_y", 50000), g("blue_x", 50000), g("blue_y", 50000),
                    g("red_x", 50000), g("red_y", 50000), g("white_point_x", 50000), g("white_point_y", 50000),
                    g("max_luminance", 10000), g("min_luminance", 10000)))
            elif "Content light" in t:
                out.append(f"max-cll={int(s.get('max_content', 0))},{int(s.get('max_average', 0))}")
        except Exception:       # noqa
            pass
    return ":".join(out)


def tonemap_filters():
    return ["zscale=t=linear:npl=100", "format=gbrpf32le", "zscale=p=bt709", "tonemap=hable:desat=0",
            "zscale=t=bt709:m=bt709:r=tv", "format=yuv420p"]


# ------------------------------------------------------------------ sound
def lang_of(s):
    return ((s.get("tags") or {}).get("language") or "").lower()


def title_of(s):
    return ((s.get("tags") or {}).get("title") or "").lower()


def pick_audio(desc, o):
    """Indexes (within the movie's sound tracks) of the tracks to keep."""
    tracks = list(range(len(desc["audio"])))
    if o.get("drop_commentary"):
        keep = [i for i in tracks if "comment" not in title_of(desc["audio"][i])]
        tracks = keep or tracks[:1]
    mode = o.get("audio_tracks", "All tracks")
    if mode == "First track only":
        tracks = tracks[:1]
    elif mode == "My language only":
        lang = (o.get("audio_lang") or "eng").strip().lower()
        mine = [i for i in tracks if lang_of(desc["audio"][i]) in (lang, lang[:2])]
        tracks = mine or tracks[:1]
    return tracks


def audio_filter(o, channels):
    f = []
    if o.get("channels") == "Stereo for headphones" and channels > 2:
        f.append("aresample=ochl=stereo:clev=1.0:slev=0.707:lfe_mix_level=0.35")   # dialogue clear, bass kept
    lv = o.get("loudness", "Off")
    if lv.startswith("Level"):
        f += ["loudnorm=I=-18:LRA=11:TP=-1.5", "aresample=48000"]
    elif lv.startswith("Night"):
        f += ["acompressor=threshold=0.05:ratio=4:attack=10:release=300:makeup=2",
              "loudnorm=I=-18:LRA=5:TP=-2", "aresample=48000"]
    return ",".join(f)


def fallback_audio(cont, ch):
    """(codec, bitrate) when a track must be re-encoded for this file type."""
    if cont == "webm":
        return "libopus", 128_000 if ch <= 2 else 384_000
    if cont == "avi":
        return ("libmp3lame", 192_000) if ch <= 2 else ("ac3", 640_000)
    if cont in ("m2ts", "ts"):
        return ("aac", 192_000) if ch <= 2 else ("ac3", 640_000)
    return ("aac", 192_000) if ch <= 2 else ("eac3", 640_000)


# ------------------------------------------------------------------ subtitles
def pick_sub(desc, o):
    """Index (within the movie's subtitles) to burn in / show in 3D: your language first, then the first."""
    subs = desc.get("subs") or []
    if not subs:
        return None
    lang = (o.get("audio_lang") or "eng").strip().lower()
    forced = [i for i, s in enumerate(subs) if (s.get("disposition") or {}).get("forced")]
    mine = [i for i, s in enumerate(subs) if lang_of(s) in (lang, lang[:2])]
    return (forced or mine or [0])[0]


def extract_text_sub(path, idx, folder):
    """The subtitle as an .ass file next to the work (the filter reads it by a plain name - no path escaping)."""
    out = os.path.join(folder, "sub.ass")
    r = fio.run([fio.ffmpeg_bin(), "-v", "error", "-y", "-i", path, "-map", f"0:s:{idx}", out])
    if r.returncode != 0 or not os.path.exists(out):
        raise RuntimeError("the subtitle could not be read: " + (r.stderr or "").strip()[-200:])
    return "sub.ass"


def sub_graph(base_label, desc, idx, w, h, lay, fps, dur, depth=0.008, sub_file=None, input_index=0):
    """filter_complex part that draws the subtitle once on a see-through picture the size of one eye and lays it on
    each eye - 🕶 shifted a little in opposite directions so it floats just in front of the screen."""
    eyes = eye_box(w, h, lay)
    ex, ey, ew, eh = eyes[0]
    squeeze_x = 2 if lay == "half_sbs" else 1
    squeeze_y = 2 if lay == "half_ou" else 1
    full_w, full_h = ew * squeeze_x, eh * squeeze_y                     # the eye as it is shown
    st = desc["subs"][idx]
    g = []
    if st.get("codec_name") in PICTURE_SUBS:
        g.append(f"[{input_index}:s:{idx}]scale={ew}:{eh}[subc]")
    else:
        g.append(f"color=c=black@0.0:s={full_w}x{full_h}:r={fps}:d={dur + 2:.3f},format=rgba,"
                 f"subtitles={sub_file}:alpha=1,scale={ew}:{eh}[subc]")
    d = int(round(depth * ew)) if len(eyes) == 2 else 0
    if len(eyes) == 1:
        g.append(f"[{base_label}][subc]overlay=0:0:eof_action=pass:format=auto[vout]")
        return g
    g.append("[subc]split[sa][sb]")
    (x1, y1, _, _), (x2, y2, _, _) = eyes
    g.append(f"[{base_label}][sa]overlay={x1 + d}:{y1}:eof_action=pass:format=auto[vl]")
    g.append(f"[vl][sb]overlay={x2 - d}:{y2}:eof_action=pass:format=auto[vout]")
    return g


# ------------------------------------------------------------------ chapters
def scene_times(path, log=None, stop=None):
    """Times of the scene changes - only the key frames are looked at, so it is quick."""
    cmd = [fio.ffmpeg_bin(), "-hide_banner", "-nostats", "-skip_frame", "nokey", "-i", path, "-map", "0:v:0",
           "-an", "-sn", "-vf", "scale=160:-2,select='gt(scene\\,0.3)',showinfo", "-fps_mode", "passthrough",
           "-f", "null", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, creationflags=NO_WINDOW)
    t = []
    for line in p.stderr:
        if stop is not None and stop.is_set():
            p.kill()
            raise InterruptedError
        if "pts_time:" in line:
            try:
                t.append(float(line.split("pts_time:")[1].split()[0]))
            except (ValueError, IndexError):
                pass
    p.wait()
    return t


def make_chapters(duration, scenes, every=300.0, window=90.0):
    """Chapter start times: one about every 5 minutes, moved to the nearest scene change."""
    out, k = [0.0], 1
    while k * every < duration - every / 3:
        want = k * every
        near = [s for s in scenes if abs(s - want) <= window and s > out[-1] + 60]
        out.append(min(near, key=lambda s: abs(s - want)) if near else want)
        k += 1
    return out


def chapters_file(starts, duration, folder):
    p = os.path.join(folder, "chapters.txt")
    with open(p, "w", encoding="utf-8") as f:
        f.write(";FFMETADATA1\n")
        for i, s in enumerate(starts):
            e = starts[i + 1] if i + 1 < len(starts) else duration
            f.write(f"[CHAPTER]\nTIMEBASE=1/1000\nSTART={int(s * 1000)}\nEND={int(e * 1000)}\ntitle=Chapter {i + 1}\n")
    return p


# ------------------------------------------------------------------ 🎯 quality score
def quality_score(new, ref, duration, ref_size=None, points=(0.2, 0.5, 0.8), seconds=6.0, stop=None, pairs=None):
    """(score 0-100, how it was measured) comparing short pieces of the new file with the original.
    VMAF when this ffmpeg has it (Netflix's measure: 95+ = can't tell them apart), else SSIM turned into 0-100."""
    use_vmaf = has_filter("libvmaf")
    vals = []
    if pairs is None:
        pairs = [(t, t) for t in (max(0.0, min(duration - seconds, duration * f)) for f in points)]
    for tn, t in pairs:
        if stop is not None and stop.is_set():
            raise InterruptedError
        tn = max(0.0, tn)
        sc = f"scale={ref_size[0]}:{ref_size[1]}:flags=bicubic," if ref_size else ""
        g = (f"[0:v]{sc}setpts=PTS-STARTPTS,format=yuv420p[d];[1:v]setpts=PTS-STARTPTS,format=yuv420p[r];"
             + ("[d][r]libvmaf=n_threads=4" if use_vmaf else "[d][r]ssim"))
        r = fio.run([fio.ffmpeg_bin(), "-hide_banner", "-nostats", "-ss", f"{tn:.3f}", "-t", f"{seconds}", "-i", new,
                     "-ss", f"{t:.3f}", "-t", f"{seconds}", "-i", ref, "-lavfi", g, "-f", "null", "-"])
        txt = r.stderr or ""
        try:
            if use_vmaf:
                vals.append(float(txt.split("VMAF score:")[-1].split()[0]))
            else:
                ssim = float(txt.split("All:")[-1].split()[0])
                vals.append(max(0.0, min(100.0, (ssim - 0.90) / 0.10 * 100)))
        except (ValueError, IndexError):
            pass
    if not vals:
        return None, "not measured"
    return round(sum(vals) / len(vals), 1), ("VMAF" if use_vmaf else "SSIM")


def score_words(score):
    if score is None:
        return ""
    return ("can't tell it from the original" if score >= 95 else "excellent" if score >= 90 else
            "very good" if score >= 80 else "good" if score >= 70 else "softer than the original - choose a bigger "
            "size or a higher quality")


# ------------------------------------------------------------------ 🖼 contact sheet
def contact_sheet(path, out_jpg, desc=None, n=16, cols=4, width=1600, extra=""):
    """A picture with 16 moments of the movie + its details - quick to check what came out."""
    from PIL import Image, ImageDraw, ImageFont
    if desc is None:
        from .finisher import describe
        desc = describe(path)
    dur = max(desc["duration"], 1.0)
    tw = (width - (cols + 1) * 8) // cols
    th = int(tw * desc["height"] / max(desc["width"] * (desc.get("sar") or 1.0), 1))
    rows = (n + cols - 1) // cols
    head = 96
    sheet = Image.new("RGB", (width, head + rows * (th + 8) + 8), (17, 17, 27))
    d = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.truetype("arial.ttf" if os.name == "nt" else "DejaVuSans.ttf", 18)
        small = ImageFont.truetype("arial.ttf" if os.name == "nt" else "DejaVuSans.ttf", 14)
    except Exception:       # noqa
        font = small = ImageFont.load_default()
    from .timefmt import dhms
    a = [s.get("codec_name", "?") for s in desc["audio"]]
    d.text((10, 8), os.path.basename(path), fill=(240, 240, 255), font=font)
    d.text((10, 36), f"{desc['width']}×{desc['height']} · {desc['fps_f']:.3f} fps · {desc['vcodec']} · "
                     f"{desc['size'] / 1024 ** 3:.2f} GB · {dhms(dur)}", fill=(170, 170, 200), font=small)
    d.text((10, 58), (f"sound: {', '.join(a) or 'none'} · subtitles: {len(desc['subs'])}"
                      + (f" · {extra}" if extra else "")), fill=(170, 170, 200), font=small)
    with tempfile.TemporaryDirectory() as tmp:
        for i in range(n):
            t = dur * (i + 0.5) / n
            f = os.path.join(tmp, f"{i}.jpg")
            fio.run([fio.ffmpeg_bin(), "-v", "error", "-y", "-ss", f"{t:.2f}", "-i", path, "-frames:v", "1",
                     "-vf", f"scale={tw}:{max(2, th)}", f])
            x, y = 8 + (i % cols) * (tw + 8), head + (i // cols) * (th + 8)
            try:
                im = Image.open(f).convert("RGB").resize((tw, th))
                sheet.paste(im, (x, y))
            except Exception:       # noqa
                d.rectangle([x, y, x + tw, y + th], outline=(60, 60, 80))
            d.text((x + 6, y + th - 20), dhms(t), fill=(255, 255, 255), font=small)
    sheet.save(out_jpg, quality=88)
    return out_jpg


# ------------------------------------------------------------------ ✅ will it play?
DEVICE_RULES = {
    "🥽 Meta Quest / VR headset": dict(video={"hevc", "h264", "av1"}, audio={"aac", "ac3", "eac3", "opus", "mp3"},
                                       max_w=8192, max_fps=120),
    "📺 3D TV - half side-by-side": dict(video={"h264"}, audio={"aac", "ac3", "eac3", "mp3"}, max_w=1920,
                                        max_h=1080, max_fps=60, eight_bit=True),
    "📺 3D TV - top-bottom": dict(video={"h264"}, audio={"aac", "ac3", "eac3", "mp3"}, max_w=1920, max_h=1080,
                                 max_fps=60, eight_bit=True),
    "🕶 AR glasses (XREAL, VITURE…)": dict(video={"hevc", "h264"}, audio={"aac", "ac3", "eac3", "mp3"}, max_w=3840,
                                          max_fps=60),
    "🍎 Apple Vision Pro (3D player apps)": dict(video={"hevc", "h264"}, audio={"aac", "ac3", "eac3", "alac"},
                                                max_w=8192, hvc1=True),
    "🔴🔵 Red/cyan glasses (anaglyph)": dict(video={"h264", "hevc"}, audio={"aac", "ac3", "eac3", "mp3"},
                                         max_w=3840),
    "🖥 2D copy (no 3D needed)": dict(video={"h264", "hevc", "av1"}, audio={"aac", "ac3", "eac3", "mp3", "opus"},
                                     max_w=3840),
    "💿 Blu-ray player / media box (M2TS)": dict(video={"h264", "hevc"}, audio={"aac", "ac3", "eac3", "dts",
                                                                                "truehd"}, max_w=1920, max_h=1080,
                                                max_fps=60),
    "📼 Old player (AVI)": dict(video={"mpeg4", "h264"}, audio={"mp3", "ac3"}, max_w=1280, max_h=720, max_fps=30,
                               eight_bit=True),
    "🌐 Web / browser (WebM)": dict(video={"av1", "vp9"}, audio={"opus", "vorbis"}, max_w=7680),
}


def will_it_play(path, preset):
    """(ok, [messages]) - is the finished file right for the chosen device?"""
    rules = DEVICE_RULES.get(preset)
    try:
        from .finisher import streams
        d = streams(path)
    except Exception as e:      # noqa
        return False, [f"⚠ the file can't be read ({type(e).__name__})"]
    v = next((s for s in d["streams"] if s.get("codec_type") == "video"), None)
    if v is None:
        return False, ["⚠ no picture in the file"]
    msgs, ok = [], True
    try:                                                 # it must decode from start to end of a short piece
        r = fio.run([fio.ffmpeg_bin(), "-v", "error", "-t", "3", "-i", path, "-f", "null", "-"])
        if r.returncode != 0 or (r.stderr or "").strip():
            ok = False
            msgs.append("⚠ the first seconds don't decode cleanly")
    except Exception:       # noqa
        pass
    if not rules:
        return ok, msgs or ["✓ the file plays (decodes cleanly)"]
    vc = v.get("codec_name")
    if vc not in rules["video"]:
        ok = False
        msgs.append(f"⚠ {vc} picture - this device wants {' / '.join(sorted(rules['video']))}")
    w, h = int(v.get("width") or 0), int(v.get("height") or 0)
    if w > rules.get("max_w", 99999) or h > rules.get("max_h", 99999):
        ok = False
        msgs.append(f"⚠ {w}×{h} is bigger than this device plays")
    try:
        a_, b_ = (v.get("avg_frame_rate") or v.get("r_frame_rate") or "0/1").split("/")
        fps = float(a_) / float(b_ or 1)
        if fps > rules.get("max_fps", 999):
            ok = False
            msgs.append(f"⚠ {fps:.0f} fps - this device plays up to {rules['max_fps']}")
    except (ValueError, ZeroDivisionError):
        pass
    if rules.get("eight_bit") and "10" in (v.get("pix_fmt") or ""):
        ok = False
        msgs.append("⚠ 10-bit picture - this device needs 8-bit")
    if rules.get("hvc1") and vc == "hevc" and v.get("codec_tag_string") != "hvc1":
        msgs.append("⚠ H.265 is not tagged 'hvc1' - Apple players may refuse it")
        ok = False
    for s in d["streams"]:
        if s.get("codec_type") == "audio" and s.get("codec_name") not in rules["audio"]:
            ok = False
            msgs.append(f"⚠ {s.get('codec_name')} sound - this device wants {' / '.join(sorted(rules['audio']))}")
    if ok:
        msgs.insert(0, f"✓ will play on: {preset.split(' ', 1)[-1]}")
    return ok, msgs


# ------------------------------------------------------------------ 💤 when everything is done
def sleep_pc():
    if os.name == "nt":
        subprocess.Popen(["rundll32.exe", "powrprof.dll,SetSuspendState", "0,1,0"], creationflags=NO_WINDOW)
        return True
    return False
