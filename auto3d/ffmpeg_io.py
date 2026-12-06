# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""ffmpeg / ffprobe helpers: probing, raw frame reading, encoding, muxing."""
import json
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

CREATE_NO_WINDOW = 0x08000000 if sys.platform == "win32" else 0
ABOVE_NORMAL = 0x00008000 if sys.platform == "win32" else 0
BOOST = False            # ⚡ set while a job runs: ffmpeg starts with "Above normal" priority


def _flags():
    return CREATE_NO_WINDOW | (ABOVE_NORMAL if BOOST else 0)
HWDEC = False   # set by the Turbo engine: decode input with the GPU's video decoder (falls back to CPU)
ENC_SPEED = "Balanced"   # Quality / Balanced / Turbo -> encoder preset
CODEC = "hevc"           # hevc (most compatible) | av1 (sharper at the same file size; RTX 40 / RX 7000 / Arc)
AV1_HW = {"nvenc": "av1_nvenc", "amf": "av1_amf", "qsv": "av1_qsv"}
HDR_OUT = 0              # 0 = SDR; otherwise peak nits for SDR->HDR10 output (Upscale tab)
FILM_GRAIN = 0           # AV1 film-grain synthesis level (0 = off, 4-15 typical). Needs the SVT-AV1 encoder.


def _find(tool):
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for cand in (os.path.join(here, "ffmpeg", "bin", tool + ".exe"),
                 os.path.join(here, "ffmpeg", tool + ".exe"),
                 os.path.join(here, "ffmpeg", "bin", tool)):
        if os.path.isfile(cand):
            return cand
    found = shutil.which(tool)
    if not found:
        raise FileNotFoundError(
            f"{tool} not found. Run install.bat or put ffmpeg in the 'ffmpeg' folder / PATH.")
    return found


def ffmpeg_bin():
    return _find("ffmpeg")


def ffprobe_bin():
    return _find("ffprobe")


def run(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True,
                          creationflags=_flags(), **kw)


@dataclass
class VideoInfo:
    path: str
    width: int
    height: int
    fps: Fraction
    fps_str: str
    duration: float
    frames: int
    pix_fmt: str
    hdr: bool
    has_audio: bool
    has_subs: bool
    audio_bytes: int = 0
    interlaced: bool = False


STANDARD_FPS = [Fraction(24000, 1001), Fraction(24), Fraction(25), Fraction(30000, 1001), Fraction(30),
                Fraction(48), Fraction(50), Fraction(60000, 1001), Fraction(60), Fraction(120000, 1001),
                Fraction(120), Fraction(15), Fraction(12), Fraction(18), Fraction(16)]


def snap_fps(fps):
    """Container rounding (e.g. MKV millisecond times) can turn 59.94 into 19001/317 - snap to standard."""
    for std in STANDARD_FPS:
        if abs(float(fps) - float(std)) / float(std) < 0.0005:
            return std
    return fps


def probe(path) -> VideoInfo:
    r = run([ffprobe_bin(), "-v", "error", "-print_format", "json",
             "-show_streams", "-show_format", path])
    if r.returncode != 0:
        raise RuntimeError(f"ffprobe failed: {r.stderr.strip()}")
    data = json.loads(r.stdout)
    streams = data.get("streams", [])
    v = next((s for s in streams if s.get("codec_type") == "video"
              and not s.get("disposition", {}).get("attached_pic")), None)
    if v is None:
        raise RuntimeError("No video stream found")
    rate = v.get("avg_frame_rate") or v.get("r_frame_rate") or "24/1"
    if rate in ("0/0", "0/1"):
        rate = v.get("r_frame_rate", "24/1")
    fps = Fraction(rate)
    # MKV stores times in milliseconds, so its *average* rate can come out as e.g. 19001/317;
    # when that is within 0.2% of the stream's nominal rate, use the exact nominal rate
    try:
        nominal = Fraction(v.get("r_frame_rate", "0/1"))
        if nominal > 0 and abs(float(fps - nominal)) / float(nominal) < 0.002:
            fps = nominal
    except (ValueError, ZeroDivisionError):
        pass
    fps = snap_fps(fps)
    dur = float(v.get("duration") or data.get("format", {}).get("duration") or 0)
    frames = int(v.get("nb_frames") or 0)
    if frames <= 0:
        frames = int(round(dur * float(fps)))
    w, h = int(v["width"]), int(v["height"])
    # honour non-square pixels (anamorphic DVDs)
    sar = v.get("sample_aspect_ratio", "1:1")
    if sar and sar not in ("1:1", "0:1"):
        n, d = (int(x) for x in sar.split(":"))
        if n and d:
            w = int(round(w * n / d / 2) * 2)
    trc = v.get("color_transfer", "")
    audio_bits = 0
    for st in streams:
        if st.get("codec_type") != "audio":
            continue
        br = st.get("bit_rate") or st.get("tags", {}).get("BPS-eng") or st.get("tags", {}).get("BPS")
        try:
            br = int(br)
        except (TypeError, ValueError):
            br = 768_000   # unknown (e.g. lossless) -> assume a generous rate
        audio_bits += br * dur
    return VideoInfo(
        path=path, width=w, height=h, fps=fps, fps_str=f"{fps.numerator}/{fps.denominator}",
        duration=dur, frames=frames, pix_fmt=v.get("pix_fmt", ""),
        hdr=trc in ("smpte2084", "arib-std-b67"),
        has_audio=any(s.get("codec_type") == "audio" for s in streams),
        has_subs=any(s.get("codec_type") == "subtitle" for s in streams),
        audio_bytes=int(audio_bits / 8),
        interlaced=v.get("field_order", "progressive") in ("tt", "bb", "tb", "bt"),
    )


def mp4_subtitle_args(path, offset=0):
    """Keep MP4 text subtitles intact; convert other supported text subtitles, never discard bitmaps."""
    r = run([ffprobe_bin(), "-v", "error", "-select_streams", "s", "-show_entries", "stream=codec_name",
             "-of", "json", path])
    if r.returncode != 0:
        raise RuntimeError(f"Could not inspect subtitle tracks: {r.stderr.strip()}")
    streams = json.loads(r.stdout).get("streams", [])
    args = []
    for i, stream in enumerate(streams, offset):
        codec = stream.get("codec_name")
        if codec == "mov_text":
            target = "copy"
        elif codec in ("subrip", "ass", "ssa", "webvtt", "text"):
            target = "mov_text"
        else:
            raise RuntimeError(f"Subtitle format {codec or 'unknown'} cannot be preserved in MP4. "
                               "Choose MKV output to keep the original subtitles.")
        args += [f"-c:s:{i}", target]
    return args


_FILTERS = None


def has_filter(name):
    global _FILTERS
    if _FILTERS is None:
        r = run([ffmpeg_bin(), "-hide_banner", "-filters"])
        _FILTERS = r.stdout if r.returncode == 0 else ""
    return f" {name} " in _FILTERS


def _vf_chain(info: VideoInfo, raw_w, raw_h, pre=None, crop=None):
    filters = []
    if pre:
        filters.append(pre)   # cleaning filters (deinterlace / denoise / deband ...)
    if crop and any(crop):    # ⬛ black bars cut off - the AI only works on the picture
        t, b, l, r = crop
        filters.append(f"crop={info.width - l - r}:{info.height - t - b}:{l}:{t}")
    if info.hdr and not has_filter("zscale"):
        info.hdr = False   # this ffmpeg build can't tone-map; colours will look flatter
    if info.hdr:
        # HDR -> SDR tone-map so colours look right in an SDR 3D output
        filters.append("zscale=t=linear:npl=100,format=gbrpf32le,zscale=p=bt709,"
                       "tonemap=hable:desat=0,zscale=t=bt709:m=bt709:r=tv")
    filters.append(f"scale={raw_w}:{raw_h}:flags=lanczos")
    filters.append("format=rgb24")
    return ",".join(filters)


def letterbox(info: VideoInfo, log=None, samples=16):
    """⬛ Black bars (top, bottom, left, right) in pixels, from frames spread over the whole film - (0,0,0,0) when
    there are none. Bars are only cut when they are there in EVERY sample (subtitles in a bar keep it)."""
    try:
        from .analyzer import detect_letterbox
        times = [info.duration * (0.05 + 0.9 * i / max(samples - 1, 1)) for i in range(samples)]
        frames = [f for f in read_frames_at(info, times, workers=4) if f is not None]
        if len(frames) < 4:
            return 0, 0, 0, 0
        t, b, l, r = detect_letterbox(frames)
        t, b, l, r = (v - v % 2 for v in (t, b, l, r))
        if (t + b) < info.height * 0.04 and (l + r) < info.width * 0.04:
            return 0, 0, 0, 0                    # thin edges are not worth it
        if log:
            share = 1 - ((info.width - l - r) * (info.height - t - b)) / float(info.width * info.height)
            log(f"⬛ Black bars found ({t}+{b} px top/bottom, {l}+{r} px sides) - the AI skips them: "
                f"{share:.0%} fewer pixels to process; they are added back as pure black.")
        return t, b, l, r
    except Exception:       # noqa  - never a reason to fail a job
        return 0, 0, 0, 0


class FrameReader:
    """Reads RGB24 frames from ffmpeg via a pipe."""

    def __init__(self, info: VideoInfo, start_frame=0, num_frames=None, pre=None, size=None, crop=None):
        self.info = info
        crop = crop if crop and any(crop) else None
        if size:
            self.w, self.h = size
        elif crop:
            self.w, self.h = info.width - crop[2] - crop[3], info.height - crop[0] - crop[1]
        else:
            self.w, self.h = info.width, info.height
        self.frame_bytes = self.w * self.h * 3
        cmd = [ffmpeg_bin(), "-v", "error", "-nostdin"]
        if HWDEC:
            cmd += ["-hwaccel", "auto"]
        if start_frame > 0:
            ss = (start_frame - 0.5) / float(info.fps)
            cmd += ["-ss", f"{ss:.6f}"]
        cmd += ["-i", info.path, "-map", "0:v:0", "-an", "-sn",
                "-vf", _vf_chain(info, self.w, self.h, pre, crop), "-fps_mode", "passthrough"]
        if num_frames:
            cmd += ["-frames:v", str(num_frames)]
        cmd += ["-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
        self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                     bufsize=self.frame_bytes * 4,
                                     creationflags=_flags())

    def read(self, n):
        """Return up to n frames as one writable uint8 array (n,H,W,3), or None at EOF.
        Reads straight into a single buffer (no per-frame copies)."""
        buf = bytearray(self.frame_bytes * n)
        view = memoryview(buf)
        got = 0
        while got < len(buf):
            k = self.proc.stdout.readinto(view[got:])
            if not k:
                break
            got += k
        frames = got // self.frame_bytes
        if frames == 0:
            return None
        return np.frombuffer(buf, np.uint8, count=frames * self.frame_bytes).reshape(frames, self.h, self.w, 3)

    def close(self):
        try:
            self.proc.stdout.close()
        except Exception:
            pass
        try:
            self.proc.kill()
            self.proc.wait(timeout=5)
        except Exception:
            pass


def read_frames_at(info: VideoInfo, times, pre=None, workers=4):
    """Read several single frames in parallel (seeking is mostly waiting, so threads help)."""
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(lambda t: read_frame_at(info, t, pre), times))


def read_clips(info: VideoInfo, starts, length, workers=4, pre=None):
    """Read several short clips (start frame, `length` frames) in parallel."""
    from concurrent.futures import ThreadPoolExecutor

    def one(st):
        r = FrameReader(info, st, length, pre=pre)
        try:
            return r.read(length)
        finally:
            r.close()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(one, starts))


def read_frame_at(info: VideoInfo, seconds: float, pre=None):
    cmd = [ffmpeg_bin(), "-v", "error", "-nostdin", "-ss", f"{max(0, seconds):.3f}",
           "-i", info.path, "-map", "0:v:0", "-frames:v", "1",
           "-vf", _vf_chain(info, info.width, info.height, pre),
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    r = subprocess.run(cmd, capture_output=True, creationflags=_flags())
    nb = info.width * info.height * 3
    if len(r.stdout) < nb:
        return None
    return np.frombuffer(r.stdout[:nb], np.uint8).reshape(info.height, info.width, 3).copy()


_ENCODER_CACHE = {}


def encoder_works(name):
    if name in _ENCODER_CACHE:
        return _ENCODER_CACHE[name]
    r = run([ffmpeg_bin(), "-v", "error", "-f", "lavfi", "-i",
             "color=c=black:s=1280x720:d=0.2", "-c:v", name, "-f", "null", "-"])
    _ENCODER_CACHE[name] = r.returncode == 0
    return _ENCODER_CACHE[name]


FORCE_CPU_ENCODER = False   # 🖥 (fixes.py) the graphics card's encoder failed: the processor encodes


def pick_encoder(requested, out_w, preferred=()):
    """Choose the best working encoder; preferred = hardware encoders for the detected GPU."""
    if requested != "auto":
        return requested
    if FORCE_CPU_ENCODER:
        preferred = ()
    if CODEC == "av1" and FILM_GRAIN and encoder_works("libsvtav1"):
        return "libsvtav1"   # only SVT-AV1 can remove the grain and re-create it at playback
    if CODEC == "av1":   # hardware AV1 of this GPU first, then the fast SVT-AV1 CPU encoder
        hw = []
        for e in preferred:
            a = AV1_HW.get(e.rsplit("_", 1)[-1])
            if a and a not in hw:
                hw.append(a)
        for enc in hw + ["av1_nvenc", "av1_amf", "av1_qsv"]:
            if encoder_works(enc):
                return enc
        if encoder_works("libsvtav1"):
            return "libsvtav1"
        # no AV1 encoder at all -> fall through to H.265
    order = list(preferred) + ["libx265", "libx264"]
    if out_w > 4096:   # H.264 can't encode beyond 4096 px (4K Full SBS / Full OU)
        order = [e for e in order if not e.startswith("h264") and e != "libx264"] + ["libx264"]
    for enc in order:
        if encoder_works(enc):
            return enc
    return "libx264"


def encoder_args(enc, bitrate):
    """Bitrate-targeted settings so the finished movie hits the requested file size."""
    b = int(bitrate)
    rate = ["-b:v", str(b), "-maxrate", str(int(b * 2)), "-bufsize", str(int(b * 4))]
    fast = ENC_SPEED == "Turbo"
    best = ENC_SPEED == "Quality"
    if enc.endswith("_nvenc"):
        return ["-c:v", enc, "-preset", "p6" if best else "p4" if fast else "p5", "-tune", "hq", "-rc", "vbr",
                "-multipass", "fullres" if best else "qres", "-spatial-aq", "1", "-temporal-aq", "1",
                "-rc-lookahead", "16" if fast else "32", *rate]
    if enc.endswith("_amf"):
        return ["-c:v", enc, "-quality", "balanced" if fast else "quality", "-rc", "vbr_peak", *rate]
    if enc == "av1_qsv":
        return ["-c:v", enc, "-preset", "medium" if fast else "slow", *rate]
    if enc.endswith("_qsv"):
        return ["-c:v", enc, "-preset", "medium" if fast else "slow", "-look_ahead", "1", *rate]
    if enc == "libsvtav1":   # SVT-AV1: preset 0 (slowest) .. 13 (fastest); VBR to hit the file size
        params = "rc=1:tune=0"
        preset = "6" if best else "10" if fast else "8"
        if FILM_GRAIN:     # denoise before encoding, store a grain model, re-create the grain on playback
            params += f":film-grain={int(FILM_GRAIN)}:film-grain-denoise=1"
            preset = "6" if not fast else "8"
        return ["-c:v", enc, "-preset", preset, "-b:v", str(b), "-svtav1-params", params]
    cpu_preset = "slow" if best else "fast" if fast else "medium"
    if enc == "libx265":
        return ["-c:v", enc, "-preset", cpu_preset, *rate, "-x265-params", "log-level=error"]
    return ["-c:v", enc, "-preset", cpu_preset, *rate]


MAX_VIDEO_BITRATE = 120_000_000


def plan_size(info: VideoInfo, target_gb, min_gb=1.5, max_gb=15.0):
    """Return (video_bitrate, audio_mode) for a final file of ~target_gb (clamped 1.5-15 GB)."""
    target = min(max(target_gb, min_gb), max_gb) * 1024 ** 3
    dur = max(info.duration, 1.0)
    audio_mode, audio_bytes = "copy", info.audio_bytes
    # huge lossless tracks would starve the video -> convert them to high-quality E-AC3/AAC
    if audio_bytes > target * 0.25:
        audio_mode = "compress"
        audio_bytes = int(640_000 * dur / 8)
    overhead = target * 0.01
    video_bytes = max(target - audio_bytes - overhead, target * 0.5)
    # short clips can't sensibly reach the minimum - cap at a bitrate that is already visually lossless
    return min(video_bytes * 8 / dur, MAX_VIDEO_BITRATE), audio_mode


def recompress_to_size(path, info: VideoInfo, encoder, bitrate, tmp_path):
    """Re-encode the 3D video stream at a corrected bitrate, copying everything else."""
    cmd = [ffmpeg_bin(), "-v", "error", "-y", "-i", path, "-map", "0", "-c", "copy",
           *encoder_args(encoder, bitrate), "-pix_fmt", "yuv420p", tmp_path]
    r = run(cmd)
    if r.returncode != 0:
        raise RuntimeError(f"Recompression failed: {r.stderr.strip()[-800:]}")
    os.replace(tmp_path, path)


def timescale(fps_str):
    """MP4 time base that represents every frame time exactly (e.g. 24000 for 23.976 fps)."""
    num, den = (int(x) for x in (fps_str.split("/") + ["1"])[:2])
    if den > 1:
        return num
    return 90000 if 90000 % num == 0 else num * 1000


class FrameWriter:
    """Encodes RGB24 frames fed through a pipe."""

    def __init__(self, path, width, height, fps_str, encoder, bitrate, pad=None):
        """pad = (full width, full height, x, y): ⬛ the black bars cut off before processing are put back."""
        self.path = path
        cmd = [ffmpeg_bin(), "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", f"{width}x{height}", "-r", fps_str, "-i", "-"]
        padf = f"pad={pad[0]}:{pad[1]}:{pad[2]}:{pad[3]}:black" if pad else ""
        if HDR_OUT:
            from .hdr import writer_args
            vf, tags, extra = writer_args(encoder, HDR_OUT)
            if padf and vf:
                vf = [vf[0], padf + "," + vf[1]]
            enc = [a for a in encoder_args(encoder, bitrate)]
            if "-x265-params" in enc:       # merge HDR params into the x265 params
                i = enc.index("-x265-params")
                extra = ["-x265-params", extra[1] + ":" + enc[i + 1]] if extra else []
                del enc[i:i + 2]
            cmd += vf + enc + extra + tags
        else:
            cmd += (["-vf", padf] if padf else []) + [*encoder_args(encoder, bitrate),
                    "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709",
                    "-color_trc", "bt709"]
        if path.lower().endswith((".mp4", ".mov")):
            cmd += ["-video_track_timescale", str(timescale(fps_str))]
        cmd += [path]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE,
                                     creationflags=_flags())

    def write(self, frames: np.ndarray):
        frames = np.ascontiguousarray(frames)          # no-op when already contiguous
        self.proc.stdin.write(memoryview(frames).cast("B"))

    def close(self):
        self.proc.stdin.close()
        with self.proc.stderr:
            err = self.proc.stderr.read().decode(errors="ignore")
        code = self.proc.wait()
        if code != 0:
            raise RuntimeError(f"Encoder failed: {err.strip()[-800:]}")

    def abort(self):
        try:
            self.proc.kill()
        except Exception:
            pass


def memory_depth(depth):
    """🧠 Fewer frames waiting in memory when Windows' virtual memory is low, so the job's working set stays in RAM
    instead of being paged to disk (paging = 'thrashing': everything slows down, or Windows closes the program)."""
    try:
        from . import sysprofile                     # 🖥 lots of RAM -> more frames may wait (smoother)
        if "p" in sysprofile._P:
            depth = max(depth, sysprofile._P["p"].queue_depth)
    except Exception:       # noqa
        pass
    try:
        from .safety_guard import read_commit
        c = read_commit()
        if c and c[0] < 4.0:
            return max(1, min(depth, 2))
    except Exception:       # noqa
        pass
    return depth


class AsyncWriter:
    """FrameWriter with a background thread, so encoding overlaps GPU processing."""

    def __init__(self, *args, depth=4, pad=None):
        import queue
        import threading
        self.w = FrameWriter(*args, pad=pad)
        self.q = queue.Queue(maxsize=memory_depth(depth))
        self.err = None

        def run():
            while True:
                item = self.q.get()
                if item is None:
                    return
                try:
                    if self.err is None:
                        self.w.write(item)
                except Exception as e:  # noqa
                    self.err = e
        self.t = threading.Thread(target=run, daemon=True)
        self.t.start()

    def write(self, frames):
        if self.err:
            raise self.err
        self.q.put(frames)

    def close(self):
        self.q.put(None)
        self.t.join()
        if self.err:
            self.w.abort()
            raise self.err
        self.w.close()

    def abort(self):
        try:
            self.q.put_nowait(None)
        except Exception:
            pass
        self.w.abort()


def mux_final(segment_files, source: VideoInfo, out_path, container, list_path, audio_mode="copy",
              stereo=True):
    """stereo: True / "left_right" (side by side), "top_bottom" (over-under) or False (2D)."""
    with open(list_path, "w", encoding="utf-8") as f:
        for s in segment_files:
            f.write("file '" + s.replace("\\", "/").replace("'", "'\\''") + "'\n")
    cmd = [ffmpeg_bin(), "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", list_path,
           "-i", source.path, "-map", "0:v:0"]
    if source.has_audio:
        cmd += ["-map", "1:a?"]
    if source.has_subs:
        cmd += ["-map", "1:s?"]
    cmd += ["-c", "copy", "-map_metadata", "1", "-map_chapters", "1"]
    if container == "mp4":
        if source.has_subs:
            cmd += mp4_subtitle_args(source.path)
        cmd += ["-video_track_timescale", str(timescale(source.fps_str))]
    if audio_mode == "compress":
        cmd += (["-c:a", "eac3", "-b:a", "640k"] if container == "mkv" else ["-c:a", "aac", "-b:a", "384k"])
    if container == "mkv" and stereo:
        mode = stereo if isinstance(stereo, str) else "left_right"
        cmd += ["-metadata:s:v:0", f"stereo_mode={mode}"]
    else:
        cmd += ["-movflags", "+faststart"]
    cmd += [out_path]
    r = run(cmd)
    if r.returncode != 0 and container == "mp4":
        # some audio codecs (e.g. PCM/TrueHD) can't go in mp4 -> re-encode audio to AAC
        cmd2 = [c for c in cmd]
        i = cmd2.index("-c")
        cmd2[i:i + 2] = ["-c:v", "copy", "-c:a", "aac", "-b:a", "320k"]
        r = run(cmd2)
    if r.returncode != 0:
        raise RuntimeError(f"Final mux failed: {r.stderr.strip()[-800:]}")
    if container == "mp4" and stereo:              # 🥽 standard 3D flag inside the MP4 (st3d box)
        try:
            from .mp4meta import inject_st3d
            inject_st3d(out_path, stereo if isinstance(stereo, str) else "left_right", log=lambda m: None)
        except Exception:
            pass
