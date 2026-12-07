# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""Smart Restore - automatic removal of dust, scratches, flicker and noise (+ optional HD upscale).

Algorithm (designed for All In One Cinema 3D Deluxe):
  0. Analyse   - sample the film and measure noise, dust, line scratches, flicker and resolution,
                 then choose every strength automatically (the user can override).
  1. Deflicker - match each frame's brightness to a running average (reset at scene cuts).
  2. Dust      - a pixel is dust when it differs strongly from BOTH neighbouring frames while those
                 two frames agree with each other (so real motion is never touched); small specks
                 only, replaced by the average of the neighbours with a soft edge.
  3. Scratches - thin vertical lines that stay in the same column across frames are detected from a
                 column profile of the horizontal detail and filled in from the pixels beside them.
  4. AI clean  - Real-ESRGAN general v3 (tiny, fast). Its two official checkpoints (strong / weak
                 denoise) are blended by the measured noise level (deep network interpolation).
                 The model always works at 2x the output size and is then downscaled (super-sampling),
                 which also allows upscaling SD films to HD.
  5. Temporal  - in still areas the result is blended with the previous restored frame so grain
                 does not shimmer.
"""
import os
import queue
import shutil
import threading
import time
import tempfile
import urllib.request
from dataclasses import asdict, dataclass, field

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import ffmpeg_io as fio
from . import hardware
from .analyzer import SceneCutDetector
from .config import FOLDERS, MAX_SIZE_GB, MIN_SIZE_GB
from . import accelerator as acc
from . import detail_guard
from . import multiframe
from .live import LiveFeed, tensor_to_np

RESTORE_DIR = os.path.join(FOLDERS["models"], "restore")
ESRGAN_URLS = {
    "realesr-general-x4v3.pth":
        "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-x4v3.pth",
    "realesr-general-wdn-x4v3.pth":
        "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-wdn-x4v3.pth",
    "realesr-animevideov3.pth":
        "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-animevideov3.pth",
    "RealESRGAN_x4plus.pth":
        "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth",
}
# target frame boxes (width, height); the video is scaled to FIT inside, keeping its own aspect ratio
UPSCALE_CHOICES = {"Keep original size": None, "HD 720p": (1280, 720), "Full HD 1080p": (1920, 1080),
                   "Upscale to HD 1080p": (1920, 1080), "2K 1440p": (2560, 1440), "Upscale to 1440p": (2560, 1440),
                   "4K 2160p": (3840, 2160)}
UPSCALE_MAX_GB = MAX_SIZE_GB   # every tab: 1.5-15 GB


def fit_size(width, height, choice):
    """Output (h, w) that fits the chosen box while keeping the original aspect ratio (even numbers)."""
    box = UPSCALE_CHOICES.get(choice)
    if not box:
        return height - height % 2, width - width % 2
    scale = min(box[0] / width, box[1] / height)
    w = max(2, int(round(width * scale / 2)) * 2)
    h = max(2, int(round(height * scale / 2)) * 2)
    return h, w
AI_MODELS = {
    "Real-ESRGAN General v3 (live action)": "general",
    "Real-ESRGAN x4plus (sharpest detail, slow)": "x4plus",
    "Real-ESRGAN AnimeVideo v3 (cartoons / anime)": "anime",
    "Classic FFmpeg filters only (fastest)": "classic",
}


@dataclass
class RestoreSettings:
    automatic_settings: bool = False
    analysis_tab: str = "restore"
    auto: bool = True            # analyse the film and choose strengths
    detailed_damage_scan: bool = False
    deflicker: float = 0.5       # 0..1
    dust: float = 0.6            # 0..1
    deep_specks: float = 0.0     # 🧹 0..1 repair the larger dust/dirt blobs too (opt-in)
    scratches: float = 0.5       # 0..1
    denoise: float = 0.5         # 0..1 (AI denoise strength)
    ai: bool = True              # use the AI clean-up step
    upscale: str = "Keep original size"
    stability: float = 0.5       # temporal smoothing of the AI result
    model: str = "general"       # general | anime | classic
    sharpen: float = 0.0         # 0..1 post sharpening
    detail_guard: float = 0.7    # 🛡 0..1 compare with the original: undo distortions, give back lost detail
    ff_pre: str = ""             # extra FFmpeg cleaning filters applied while decoding
    color_fix: str = "Off"       # 🎨 auto colour correction preset (colorfix.PRESETS)
    stabilize: bool = False      # automatic camera-shake removal (see stabilize.py)
    target_fps: str = ""         # "" = keep the original frame rate
    fps_method: str = "rife"
    faces: float = 0.4           # face restoration strength (GFPGAN), 0 = off - on by default
    multiframe: float = 1.0      # 🎞 0..1 merge the lined-up neighbouring frames (real detail, less grain)
    mf_window: int = 5           # 🎞 frames either side merged (whole-shot detail build-up, never across a cut)
    deblur: float = 1.0          # 🔍 gentle de-blur of the merged frame before the AI (0 = off)
    logo: list = field(default_factory=list)   # 🚫 [x, y, w, h] logo / watermark box (source pixels), [] = none
    turbo: bool = False          # ⚡ Turbo upscale: compact AI at exactly the final size (about 3-4x faster)
    low_light: float = 0.0       # 🌙 low-light fix strength (dark frames brightened before the AI clean-up)
    hdr: int = 0                 # 0 = SDR; 300/600/1000 = SDR->HDR10 output with that peak brightness
    true_res: bool = True        # detect the REAL resolution (blown-up DVD etc.) and upscale from that
    bitrate_override: float = 0  # used for high-quality intermediate files (All-in-One)
    speed: str = "Balanced"      # Turbo engine mode
    output_format: str = "mp4"
    target_size_gb: float = 5.0      # 1.5-15 GB (🤖 Auto: the recommended size per video)
    encoder: str = "auto"
    device: str = "auto"
    segment_seconds: int = 300
    max_size_gb: float = UPSCALE_MAX_GB
    then_colorize: bool = False
    then_3d: bool = False

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


class Cancelled(Exception):
    pass


# ---------------------------------------------------------------- AI model
class SRVGGNetCompact(nn.Module):
    """Real-ESRGAN 'general v3' network (same layout as the official checkpoints)."""

    def __init__(self, num_feat=64, num_conv=32, upscale=4):
        super().__init__()
        self.upscale = upscale
        body = [nn.Conv2d(3, num_feat, 3, 1, 1), nn.PReLU(num_parameters=num_feat)]
        for _ in range(num_conv):
            body += [nn.Conv2d(num_feat, num_feat, 3, 1, 1), nn.PReLU(num_parameters=num_feat)]
        body.append(nn.Conv2d(num_feat, 3 * upscale * upscale, 3, 1, 1))
        self.body = nn.ModuleList(body)
        self.upsampler = nn.PixelShuffle(upscale)

    def forward(self, x):
        out = x
        for layer in self.body:
            out = layer(out)
        out = self.upsampler(out)
        return out + F.interpolate(x, scale_factor=self.upscale, mode="nearest")


class _RDB(nn.Module):
    def __init__(self, nf=64, gc=32):
        super().__init__()
        self.conv1 = nn.Conv2d(nf, gc, 3, 1, 1)
        self.conv2 = nn.Conv2d(nf + gc, gc, 3, 1, 1)
        self.conv3 = nn.Conv2d(nf + 2 * gc, gc, 3, 1, 1)
        self.conv4 = nn.Conv2d(nf + 3 * gc, gc, 3, 1, 1)
        self.conv5 = nn.Conv2d(nf + 4 * gc, nf, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x):
        x1 = self.lrelu(self.conv1(x))
        x2 = self.lrelu(self.conv2(torch.cat((x, x1), 1)))
        x3 = self.lrelu(self.conv3(torch.cat((x, x1, x2), 1)))
        x4 = self.lrelu(self.conv4(torch.cat((x, x1, x2, x3), 1)))
        x5 = self.conv5(torch.cat((x, x1, x2, x3, x4), 1))
        return x5 * 0.2 + x


class _RRDB(nn.Module):
    def __init__(self, nf=64, gc=32):
        super().__init__()
        self.rdb1, self.rdb2, self.rdb3 = _RDB(nf, gc), _RDB(nf, gc), _RDB(nf, gc)

    def forward(self, x):
        return self.rdb3(self.rdb2(self.rdb1(x))) * 0.2 + x


class RRDBNet(nn.Module):
    """Real-ESRGAN x4plus network (ESRGAN RRDB, 23 blocks) - the sharpest classic Real-ESRGAN."""

    def __init__(self, nf=64, nb=23, gc=32):
        super().__init__()
        self.conv_first = nn.Conv2d(3, nf, 3, 1, 1)
        self.body = nn.Sequential(*[_RRDB(nf, gc) for _ in range(nb)])
        self.conv_body = nn.Conv2d(nf, nf, 3, 1, 1)
        self.conv_up1 = nn.Conv2d(nf, nf, 3, 1, 1)
        self.conv_up2 = nn.Conv2d(nf, nf, 3, 1, 1)
        self.conv_hr = nn.Conv2d(nf, nf, 3, 1, 1)
        self.conv_last = nn.Conv2d(nf, 3, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x):
        feat = self.conv_first(x)
        feat = feat + self.conv_body(self.body(feat))
        feat = self.lrelu(self.conv_up1(F.interpolate(feat, scale_factor=2, mode="nearest")))
        feat = self.lrelu(self.conv_up2(F.interpolate(feat, scale_factor=2, mode="nearest")))
        return self.conv_last(self.lrelu(self.conv_hr(feat)))


_TILE = [None]          # AI upscaling piece size: set from the graphics memory, made smaller if it runs out


def tile_for_vram(vram_gb):
    """Bigger pieces = fewer passes per frame. 12 GB cards (e.g. RTX 4070) take 768 px pieces."""
    v = float(vram_gb or 0)
    return 1024 if v >= 20 else 768 if v >= 10 else 512 if v >= 6 else 384


def _tiled(net, x, tile=None, pad=16, scale=4):
    """Run a 4x network on overlapping tiles; the tile size follows the graphics memory and shrinks
    automatically (down to 256 px) if the memory runs out."""
    import torch
    if tile is None:
        if _TILE[0] is None:
            try:
                vram = torch.cuda.get_device_properties(0).total_memory / 1024 ** 3 if torch.cuda.is_available() else 0
            except Exception:
                vram = 0
            _TILE[0] = tile_for_vram(vram)
        while True:
            try:
                return _tiled_run(net, x, _TILE[0], pad, scale)
            except torch.cuda.OutOfMemoryError:
                if _TILE[0] <= 256:
                    raise
                torch.cuda.empty_cache()
                _TILE[0] = max(256, _TILE[0] // 2)
    return _tiled_run(net, x, tile, pad, scale)


def _tiled_run(net, x, tile, pad, scale):
    b, c, h, w = x.shape
    if h * w <= tile * tile:
        return net(x)
    out = x.new_zeros((b, c, h * scale, w * scale))
    for y0 in range(0, h, tile):
        for x0 in range(0, w, tile):
            y1, x1 = min(y0 + tile, h), min(x0 + tile, w)
            ya, xa = max(y0 - pad, 0), max(x0 - pad, 0)
            yb, xb = min(y1 + pad, h), min(x1 + pad, w)
            r = net(x[:, :, ya:yb, xa:xb])
            out[:, :, y0 * scale:y1 * scale, x0 * scale:x1 * scale] = \
                r[:, :, (y0 - ya) * scale:(y0 - ya + y1 - y0) * scale, (x0 - xa) * scale:(x0 - xa + x1 - x0) * scale]
    return out


def weights_path(name, log=print):
    os.makedirs(RESTORE_DIR, exist_ok=True)
    path = os.path.join(RESTORE_DIR, name)
    if os.path.exists(path) and os.path.getsize(path) > 1_000_000:
        return path
    log(f"Downloading AI restore model {name} ({'64' if 'x4plus' in name else '5'} MB)...")
    tmp = path + ".part"
    req = urllib.request.Request(ESRGAN_URLS[name], headers={"User-Agent": "AllInOneCinema3DDeluxe"})
    with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f)
    os.replace(tmp, path)
    return path


def models_ready():
    return all(os.path.exists(os.path.join(RESTORE_DIR, n)) for n in ESRGAN_URLS)


def download_all(log=print):
    for n in ESRGAN_URLS:
        weights_path(n, log)


def _load_state(path):
    try:
        sd = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:   # older torch
        sd = torch.load(path, map_location="cpu")
    return sd.get("params_ema") or sd.get("params") or sd


_NETS = {}


def build_ai(denoise, device, fp16, log=print, model="general"):
    """Cached: the same model / denoise level is reused across videos and previews."""
    key = (model, round(float(denoise), 2) if model == "general" else 0, str(device), bool(fp16))
    if key not in _NETS:
        _NETS.clear()
        _NETS[key] = _build_ai(denoise, device, fp16, log, model)
        if str(device).startswith("cuda"):
            _NETS[key] = _NETS[key].to(memory_format=torch.channels_last)
    return _NETS[key]


def _build_ai(denoise, device, fp16, log=print, model="general"):
    """general: blend strong-denoise and weak-denoise checkpoints by `denoise` (0..1).
    anime: the official AnimeVideo v3 model (16 layers)."""
    if model == "x4plus":
        net = RRDBNet()
        net.load_state_dict(_load_state(weights_path("RealESRGAN_x4plus.pth", log)), strict=True)
        net = net.eval().to(device)
        return net.half() if fp16 else net
    if model == "anime":
        net = SRVGGNetCompact(num_conv=16)
        net.load_state_dict(_load_state(weights_path("realesr-animevideov3.pth", log)), strict=True)
        net = net.eval().to(device)
        return net.half() if fp16 else net
    strong = _load_state(weights_path("realesr-general-x4v3.pth", log))
    weak = _load_state(weights_path("realesr-general-wdn-x4v3.pth", log))
    d = float(np.clip(denoise, 0, 1))
    blended = {k: strong[k] * d + weak[k] * (1 - d) for k in strong}
    net = SRVGGNetCompact()
    net.load_state_dict(blended, strict=True)
    net = net.eval().to(device)
    return net.half() if fp16 else net


# ---------------------------------------------------------------- classic restoration steps
def _gray(x):
    return (0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3])


def _range_pool(g, k):
    """Local min and max of a (N,1,H,W) map over a k x k window (separable)."""
    p = k // 2
    hi = F.max_pool2d(F.max_pool2d(g, (1, k), 1, (0, p)), (k, 1), 1, (p, 0))
    lo = -F.max_pool2d(F.max_pool2d(-g, (1, k), 1, (0, p)), (k, 1), 1, (p, 0))
    return lo, hi


def shot_window(buf, pos, radius, cut=False):
    """🎞 Neighbours of buf[pos] within `radius` frames, from the same shot only.
    buf: list of (frame, starts_new_shot). Returns [(distance, frame), ...]."""
    nb = []
    for k in range(1, radius + 1):
        if cut or buf[pos][1] or pos - k < 0 or (k > 1 and buf[pos - k + 1][1]):
            break
        nb.append((-k, buf[pos - k][0]))
    for k in range(1, radius + 1):
        if pos + k >= len(buf) or buf[pos + k][1]:
            break
        nb.append((k, buf[pos + k][0]))
    return nb


def remove_dust(prev, cur, nxt, strength):
    """Temporal outlier removal. All (1,3,H,W) 0..1. Returns cleaned cur and mask fraction."""
    if strength <= 0:
        return cur, 0.0
    gp, gc, gn = _gray(prev), _gray(cur), _gray(nxt)
    agree = (gp - gn).abs() < 0.035 + 0.02 * (1 - strength)          # neighbours agree -> static
    dev = gc - 0.5 * (gp + gn)
    thr = 0.16 - 0.09 * strength                                       # stronger = catches fainter dust
    spot = (dev.abs() > thr) & agree
    # dust specks are small: areas where too much changed are real events (moving objects, flashes). Measured
    # on the raw outliers so a moving object is not whittled down into dust-sized pieces first.
    busy = (F.avg_pool2d(spot.float(), 15, stride=1, padding=7) >= 0.35).float()
    busy = F.max_pool2d(busy, 15, stride=1, padding=7)
    # motion-safe: something that moved is still found nearby in the frame before or after; a speck of dust is
    # brighter (or darker) than everything around it in BOTH neighbours
    k = max(9, int(round(gc.shape[-2] / 25)) | 1)
    _, hi = _range_pool(torch.cat((gp, gn), 1).amax(1, keepdim=True), k)
    lo, _ = _range_pool(torch.cat((gp, gn), 1).amin(1, keepdim=True), k)
    margin = 0.5 * thr
    spot = spot & ((gc > hi + margin) | (gc < lo - margin))
    m = spot.float() * (1 - busy)
    found = float(m.mean())
    m = F.max_pool2d(m, 3, stride=1, padding=1)                       # cover the speck's edge
    m = F.avg_pool2d(m, 3, stride=1, padding=1).clamp(0, 1)            # feather
    fill = 0.5 * (prev + nxt)
    return cur * (1 - m) + fill * m, found


def _moved_here(g, neighbours, x, y, w, h, reach):
    """True when the spot's contrast pattern is found again, shifted, in a neighbouring frame: a small object
    moving fast. Dirt is in one frame only, so nothing with its shape and contrast is near it there."""
    H, W = g.shape
    p = 2
    ty0, ty1, tx0, tx1 = max(0, y - p), min(H, y + h + p), max(0, x - p), min(W, x + w + p)
    tpl = np.ascontiguousarray(g[ty0:ty1, tx0:tx1], np.float32)
    amp = float(tpl.std())
    if amp < 1e-3:
        return False
    sy0, sy1 = max(0, ty0 - reach), min(H, ty1 + reach)
    sx0, sx1 = max(0, tx0 - reach), min(W, tx1 + reach)
    th, tw = tpl.shape
    for n in neighbours:
        area = np.ascontiguousarray(n[sy0:sy1, sx0:sx1], np.float32)
        ncc = cv2.matchTemplate(area, tpl, cv2.TM_CCOEFF_NORMED)
        ncc[max(0, ty0 - sy0 - 2):ty0 - sy0 + 3, max(0, tx0 - sx0 - 2):tx0 - sx0 + 3] = -1   # not in place
        by, bx = np.unravel_index(int(ncc.argmax()), ncc.shape)
        if ncc[by, bx] < 0.8:
            continue
        found = float(area[by:by + th, bx:bx + tw].std())
        if 0.5 * amp < found < 2.0 * amp:
            return True
    return False


def repair_specks(prev, cur, nxt, strength):
    """🧹 Deep speck repair: the larger blobs of dust and dirt that remove_dust leaves alone.

    Each candidate is judged as a whole spot: it must be small, compact, brighter or darker than everything
    around it in BOTH neighbouring frames (so it did not move there), and its surroundings must be calm (a
    moving object produces outliers all around it). Accepted spots are filled from the neighbouring frames
    where those agree, otherwise inpainted from the surrounding picture. Returns (cleaned, spots repaired)."""
    if strength <= 0:
        return cur, 0
    H, W = cur.shape[-2:]
    if min(H, W) < 24:
        return cur, 0
    gp, gc, gn = _gray(prev), _gray(cur), _gray(nxt)
    thr = 0.14 - 0.07 * strength
    dev = (gc - 0.5 * (gp + gn)).abs()
    raw = dev > thr
    k = max(9, int(round(H / 25)) | 1)
    _, hi = _range_pool(torch.maximum(gp, gn), k)
    lo, _ = _range_pool(torch.minimum(gp, gn), k)
    margin = 0.5 * thr
    outside = (gc > hi + margin) | (gc < lo - margin)
    cand = (raw & outside)[0, 0].to(torch.uint8).cpu().numpy()
    if not cand.any():
        return cur, 0
    raw_np = raw[0, 0].cpu().numpy()
    agree_np = ((gp - gn).abs() < 0.06)[0, 0].cpu().numpy()
    gc_np = gc[0, 0].cpu().numpy()
    gp_np, gn_np = gp[0, 0].cpu().numpy(), gn[0, 0].cpu().numpy()
    fill_np = (0.5 * (gp + gn))[0, 0].cpu().numpy()
    count, labels, stats, _ = cv2.connectedComponentsWithStats(cand, 8)
    max_area = max(48, int(H * W * (0.0006 + 0.0014 * strength)))
    max_side = max(8, int(H / 10))
    keep = np.zeros((H, W), bool)
    spots = 0
    for i in range(1, count):
        x, y, w, h, area = stats[i]
        if area < 2 or area > max_area or w > max_side or h > max_side or area < 0.3 * w * h:
            continue
        if x < 2 or y < 2 or x + w > W - 2 or y + h > H - 2:
            continue
        # the calm-surroundings test: a ring around the spot with few other outliers
        pad = max(w, h) + 3
        y0, y1, x0, x1 = max(0, y - pad), min(H, y + h + pad), max(0, x - pad), min(W, x + w + pad)
        comp = labels[y0:y1, x0:x1] == i
        ring = ~cv2.dilate(comp.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        if raw_np[y0:y1, x0:x1][ring].mean() > 0.04:
            continue
        # dirt hides what is around it; the repair must look like the spot's own surroundings, otherwise
        # something real was there in this frame only (a flame, a glint) and putting the neighbours in adds a blob
        g = gc_np[y0:y1, x0:x1]
        around = float(np.median(g[ring]))
        spot_dev = abs(float(g[comp].mean()) - around)
        if abs(float(fill_np[y0:y1, x0:x1][comp].mean()) - around) > 0.5 * spot_dev:
            continue
        # a small object moving fast is found again a little further on in the frame before or after; a speck
        # of dirt is in this frame only
        if _moved_here(gc_np, (gp_np, gn_np), x, y, w, h, max(max_side, H // 8)):
            continue
        keep[y0:y1, x0:x1] |= comp
        spots += 1
    if not spots:
        return cur, 0
    grown = cv2.dilate(keep.astype(np.uint8), np.ones((3, 3), np.uint8))
    temporal = torch.from_numpy((grown > 0) & agree_np).to(cur.device).view(1, 1, H, W)
    out = torch.where(temporal, 0.5 * (prev + nxt), cur)
    rest = ((grown > 0) & ~agree_np).astype(np.uint8)
    if rest.any():                                    # neighbours disagree there: inpaint from the frame itself
        img = (out[0].permute(1, 2, 0).clamp(0, 1) * 255).round().to(torch.uint8).cpu().numpy()
        filled = cv2.inpaint(img, rest, 3, cv2.INPAINT_TELEA)
        f = torch.from_numpy(filled).to(cur.device).permute(2, 0, 1)[None].float() / 255.0
        out = torch.where(torch.from_numpy(rest > 0).to(cur.device).view(1, 1, H, W), f, out)
    m = F.avg_pool2d(torch.from_numpy(grown.astype(np.float32)).to(cur.device).view(1, 1, H, W), 3, 1, 1)
    return cur * (1 - m) + out * m, spots


class ScratchTracker:
    """Detects vertical line scratches that persist across frames, then fills them."""

    def __init__(self):
        self.score = None

    def reset(self):
        self.score = None

    def __call__(self, cur, strength):
        if strength <= 0:
            return cur, 0
        g = _gray(cur)
        hp = g - F.avg_pool2d(F.pad(g, (4, 4, 0, 0), mode="replicate"), (1, 9), stride=1)
        rows_hit = (hp.abs() > 0.03).float().mean(dim=2)               # fraction of rows per column
        prof = hp.mean(dim=2).abs() * rows_hit                         # (1,1,W)
        med = prof.median()
        mad = (prof - med).abs().median() + 1e-6
        z = (prof - med) / mad
        self.score = z if self.score is None else 0.7 * self.score + 0.3 * z   # persistence
        thr = 14 - 8 * strength
        cols = (self.score > thr) & (rows_hit > 0.5 - 0.2 * strength)
        cols = F.max_pool1d(cols.float(), 5, stride=1, padding=2) > 0  # include line width
        n = int(cols.sum())
        if n == 0 or n > cur.shape[-1] * 0.02:                         # nothing / implausible
            return cur, 0
        # fill each masked column by linear interpolation from 3 px left/right
        w = cur.shape[-1]
        idx = torch.arange(w, device=cur.device)
        mask = cols[0, 0]
        good = (~mask).nonzero().squeeze(1)
        left = torch.searchsorted(good, idx, right=True) - 1
        right = left + 1
        left = good[left.clamp(0, len(good) - 1)]
        right = good[right.clamp(0, len(good) - 1)]
        span = (right - left).clamp_min(1).float()
        t = ((idx - left).float() / span).clamp(0, 1)
        interp = cur[..., left] * (1 - t) + cur[..., right] * t
        out = torch.where(mask.view(1, 1, 1, w), interp, cur)
        return out, n


class LowLight:
    """🌙 Low-light fix: dark frames get their shadows and mid-tones lifted (an adaptive gamma towards a normal
    brightness), highlights are protected, and the lift is smoothed over time (no pumping; restarts at scene
    cuts). Runs BEFORE the AI clean-up, so the grain that brightening reveals is cleaned up afterwards."""
    TARGET = 0.36            # wanted mean brightness of a dark frame (0..1)
    DARK = 0.30              # frames brighter than this are left alone

    def __init__(self):
        self.reset()

    def reset(self):
        self.g = None

    def __call__(self, cur, strength, cut):
        if strength <= 0:
            return cur
        mean = float(_gray(cur).mean())
        want = 1.0
        if mean < self.DARK:
            want = float(np.clip(np.log(self.TARGET) / np.log(max(mean, 0.02)), 0.5, 1.0))
            want = 1.0 - (1.0 - want) * float(strength)
        self.g = want if (self.g is None or cut) else 0.85 * self.g + 0.15 * want
        if self.g > 0.995:
            return cur
        lifted = cur.clamp(1e-4, 1) ** self.g
        keep = ((cur - 0.75) / 0.25).clamp(0, 1)          # highlights stay as they are
        return lifted * (1 - keep) + cur * keep


class Deflicker:
    def __init__(self):
        self.avg = None

    def reset(self):
        self.avg = None

    def __call__(self, cur, strength, cut):
        if strength <= 0:
            return cur
        m = float(_gray(cur).mean())
        if self.avg is None or cut:
            self.avg = m
            return cur
        self.avg = 0.88 * self.avg + 0.12 * m
        gain = float(np.clip(self.avg / max(m, 1e-3), 0.85, 1.15))
        gain = 1 + (gain - 1) * strength
        return (cur * gain).clamp(0, 1)


# ---------------------------------------------------------------- analysis
def analyse(info, device, log=print, samples=16, progress=None):
    """Measure the film's problems and return recommended strengths."""
    noise, dust, scratch, flick, sat, lum = [], [], [], [], [], []
    tracker = ScratchTracker()
    starts = [max(1, int(info.duration * (0.05 + 0.9 * i / max(samples - 1, 1)) * float(info.fps)))
              for i in range(samples)]
    clips = fio.read_clips(info, starts, 3, workers=6)           # sample spots are read in parallel
    for i, fr in enumerate(clips):
        if fr is None or len(fr) < 3:
            continue
        x = torch.from_numpy(fr).to(device).permute(0, 3, 1, 2).float() / 255.0
        g = _gray(x[1:2])
        lap = g[..., 1:-1, 1:-1] * 4 - g[..., :-2, 1:-1] - g[..., 2:, 1:-1] - g[..., 1:-1, :-2] - g[..., 1:-1, 2:]
        noise.append(float((lap.abs().flatten().median()) / 0.6745))
        _, d = remove_dust(x[0:1], x[1:2], x[2:3], 1.0)
        dust.append(d)
        _, n = tracker(x[1:2], 1.0)
        scratch.append(n)
        m = [float(_gray(x[k:k + 1]).mean()) for k in range(3)]
        flick.append(abs(m[1] - 0.5 * (m[0] + m[2])))
        sat.append(float((x.max(1).values - x.min(1).values).mean()))
        lum.append(m[1])
        if progress:
            progress(stage="Analysing film", fraction=(i + 1) / samples)
    if not noise:
        return {}, {}
    nz, ds, sc, fl, st = (float(np.median(v)) for v in (noise, dust, scratch, flick, sat))
    # the motion-safe detector finds dust in only some sample spots, so the median is often 0 on a dusty film:
    # use how often dust is found as well as how much
    dusty = float(np.mean([d > 0 for d in dust])) if dust else 0.0
    rec = dict(
        denoise=float(np.clip((nz - 0.01) / 0.05, 0.15, 1.0)),
        dust=float(np.clip(max(ds * 4000, 0.4 if dusty >= 0.25 else 0.0), 0.0, 1.0)),
        scratches=0.7 if sc > 0 else 0.0,
        deflicker=float(np.clip(fl * 60, 0.0, 1.0)),
        multiframe=1.0,
    )
    dark = float(np.median(lum)) if lum else 0.5
    if dark < 0.30:                       # 🌙 a dark film: the low-light fix is switched on automatically
        rec["low_light"] = float(np.clip((0.30 - dark) / 0.15, 0.3, 0.8))
    report = dict(noise=nz, dust=ds, scratches=sc, flicker=fl, colour=st, height=info.height,
                  black_and_white=st < 0.04)
    log(f"Film analysis: noise {nz:.3f}, dust {ds * 100:.3f}% of pixels, line scratches "
        f"{'yes' if sc else 'no'}, flicker {fl:.4f}, {'black & white' if st < 0.04 else 'colour'}, "
        f"{info.width}x{info.height}")
    log("Auto restore plan: " + ", ".join(f"{k} {v:.0%}" for k, v in rec.items()))
    return rec, report


# ---------------------------------------------------------------- restorer
class Restorer:
    def __init__(self, settings: RestoreSettings, log=print, progress=None, stop_event=None):
        self.s = settings
        self.log = log
        self.progress = progress or (lambda **k: None)
        self.stop = stop_event or threading.Event()
        self.hw = hardware.detect(settings.device)
        self.device = self.hw.device
        self.net = None
        self.report = {}
        self.colorizer = None     # All-in-One one-pass mode: colour is added between clean-up and upscaling
        cfg = acc.SPEED_MODES.get(settings.speed, acc.SPEED_MODES[acc.DEFAULT_SPEED])
        fio.HWDEC = cfg["hwdec"]
        fio.ENC_SPEED = settings.speed

    def _prepare(self, info):
        s = self.s
        upscale_only = not s.auto and not (s.dust or s.scratches or s.deflicker) and not s.stabilize
        self.stage_name = "Upscaling" if upscale_only else "Restoring"
        if self.colorizer is not None:
            self.stage_name = "All steps at once"
        if s.auto:
            rec, self.report = analyse(info, self.device, self.log, progress=self.progress)
            for k, v in rec.items():
                setattr(s, k, v)
            if s.detailed_damage_scan:
                s.dust = max(s.dust, 0.6)
                s.scratches = max(s.scratches, 0.7)
        self.out_size = fit_size(info.width, info.height, s.upscale)
        self.reader_size = None
        self.true_h = None
        if getattr(s, "true_res", True) and s.ai and s.model != "classic":
            try:
                from .trueres import detect
                tr = detect(info, log=self.log)
                if tr["sure"]:
                    self.true_h = tr["true_h"]
                    self.log(f"  The AI will work from the real {self.true_h}p detail instead of the "
                             f"enlarged {info.height}p pixels (cleaner, sharper result).")
            except Exception as e:      # noqa
                self.log(f"True-resolution check skipped ({type(e).__name__})")
        if getattr(s, "turbo", False) and s.model == "x4plus":
            self.log("⚡ Turbo upscale: the fast compact AI instead of the big x4plus network.")
            s.model = "general"
        if s.ai and s.model != "classic":
            try:
                self.net = build_ai(s.denoise, self.device, self.hw.fp16 and self.hw.backend == "cuda",
                                    self.log, model=s.model)
            except Exception as e:
                if s.model == "general":
                    raise
                self.log(f"{s.model} model could not load ({type(e).__name__}) - using Real-ESRGAN General.")
                s.model = "general"
                self.net = build_ai(s.denoise, self.device, self.hw.fp16 and self.hw.backend == "cuda",
                                    self.log, model="general")
        elif (self.out_size[0], self.out_size[1]) != (info.height, info.width):
            self.reader_size = (self.out_size[1], self.out_size[0])   # FFmpeg Lanczos does the scaling
        if s.ff_pre:
            self.log("FFmpeg cleaning filters: " + s.ff_pre)
        self.deflick, self.scratch, self.lowlight = Deflicker(), ScratchTracker(), LowLight()
        self.prev_out = self.prev_in = None
        self.faces = None
        if getattr(s, "faces", 0) > 0:
            try:
                from .facerestore import FaceRestorer
                self.faces = FaceRestorer(self.hw.vendor, log=self.log)
            except Exception as e:      # noqa
                self.log(f"Face restoration not available ({type(e).__name__}: {str(e)[:120]}) - skipped.")

    def reset(self):
        self.deflick.reset()
        self.scratch.reset()
        if getattr(self, "lowlight", None) is not None:
            self.lowlight.reset()
        self.prev_out = self.prev_in = None
        if self.colorizer is not None:
            self.colorizer.reset()

    def _colourize(self, xs, cuts):
        """One-pass All-in-One: colour the cleaned frames (original size) before the upscaling AI."""
        c = self.colorizer
        if not hasattr(c, "_chunk"):
            c._chunk = max(4, getattr(c, "max_batch", 4))
        x = torch.cat(xs, 0)
        h, w = x.shape[-2:]
        if h % 2 or w % 2:                         # the colorizer works on even sizes
            x = F.pad(x, (0, w % 2, 0, h % 2), mode="replicate")
        y = c.colorize_batch(x, list(cuts))[:, :, :h, :w].clamp(0, 1)
        return [y[i:i + 1] for i in range(y.shape[0])]

    # ---- the restoration is split in three stages so the AI can run on a whole batch
    def _pre(self, prev, cur, nxt, cut, detailed=None):
        """Classic repair (sequential: deflicker and scratch tracking keep state)."""
        s = self.s
        x = self.lowlight(cur, getattr(s, "low_light", 0.0), cut) if getattr(self, "lowlight", None) else cur
        x = self.deflick(x, s.deflicker, cut)
        self._toned = x                       # 🛡 reference for the detail guard (before dust/scratch repair)
        if detailed is None:
            x, _ = remove_dust(prev, x, nxt, s.dust)
            x, _ = repair_specks(prev, x, nxt, getattr(s, "deep_specks", 0.0))
            x, _ = self.scratch(x, s.scratches)
        else:
            mask, replacement, columns = detailed
            before_dust = x
            x, _ = remove_dust(prev, x, nxt, s.dust)
            if mask is not None and s.dust > 0:
                m = torch.from_numpy(mask > 0).to(x.device).view(1, 1, *mask.shape)
                fill = torch.from_numpy(replacement).to(x.device).permute(2, 0, 1).unsqueeze(0).float() / 255.0
                x = torch.where(m, (before_dust + fill - cur).clamp(0, 1), x)
            x, _ = repair_specks(prev, x, nxt, getattr(s, "deep_specks", 0.0))
            x, _ = self.scratch(x, s.scratches)
            if s.scratches > 0 and np.any(columns):
                mask_cols = torch.from_numpy(columns > 0).to(x.device)
                good = (~mask_cols).nonzero().squeeze(1)
                idx = torch.arange(len(columns), device=x.device)
                left = torch.searchsorted(good, idx, right=True) - 1
                left = good[left.clamp(0, len(good) - 1)]
                right = good[(torch.searchsorted(good, idx, right=True)).clamp(0, len(good) - 1)]
                blend = ((idx - left).float() / (right - left).clamp_min(1)).clamp(0, 1)
                replacement = x[..., left] * (1 - blend) + x[..., right] * blend
                x = torch.where(mask_cols.view(1, 1, 1, -1), replacement, x)
        return x

    def _ai_size(self, x):
        H, W = self.out_size
        ih = min(x.shape[-2], max(64, -(-H // 2)))   # model output = 4x input ~ 2x target (super-sampling)
        if getattr(self.s, "turbo", False):           # ⚡ Turbo: output = exactly the target (4x fewer pixels)
            ih = min(x.shape[-2], max(64, -(-H // 4)))
        if getattr(self, "true_h", None):           # blown-up source: feed the AI its real resolution
            ih = min(ih, max(64, int(self.true_h)))
        iw = max(16, int(round(x.shape[-1] * ih / x.shape[-2])))
        return ih, iw

    def _ai(self, xs):
        """xs: list of (1,3,h,w) -> list of (1,3,H,W). AI runs in batches sized to fit the GPU."""
        H, W = self.out_size
        if self.net is None:
            return [F.interpolate(x, size=(H, W), mode="bicubic", align_corners=False).clamp(0, 1)
                    if (H, W) != tuple(x.shape[-2:]) else x for x in xs]
        ih, iw = self._ai_size(xs[0])
        per = max(1, min(8, int(2.2e6 // max(ih * iw, 1))))      # ~2 Mpixel of input per AI call
        if isinstance(self.net, RRDBNet):        # big network: one frame at a time, in tiles
            per = 1
        half = next(self.net.parameters()).dtype == torch.float16
        out = []
        for i in range(0, len(xs), per):
            chunk = torch.cat(xs[i:i + per], 0)
            if ih < chunk.shape[-2]:
                chunk = F.interpolate(chunk, size=(ih, iw), mode="area")
            chunk = chunk.half() if half else chunk
            if chunk.is_cuda:
                chunk = chunk.contiguous(memory_format=torch.channels_last)
            y = (_tiled(self.net, chunk) if isinstance(self.net, RRDBNet) else self.net(chunk)).float().clamp(0, 1)
            y = F.interpolate(y, size=(H, W), mode="area")
            out += [y[j:j + 1] for j in range(y.shape[0])]
        return out

    def _post(self, x, y, cut, guard_ref=None):
        """Temporal stabilisation + detail guard + sharpening (sequential)."""
        s = self.s
        H, W = self.out_size
        gi = _gray(x)
        if gi.shape[-2:] != (H, W):
            gi = F.interpolate(gi, size=(H, W), mode="area")
        if self.prev_out is not None and not cut and s.stability > 0:
            still = torch.exp(-(gi - self.prev_in).abs() / 0.02)
            still = F.avg_pool2d(still, 5, stride=1, padding=2) * float(s.stability) * 0.8
            y = y * (1 - still) + self.prev_out * still
        if guard_ref is not None:
            ref, prev, nxt, damage = guard_ref
            y, frac = detail_guard.guard(y, ref, prev, nxt, damage, float(getattr(s, "detail_guard", 0) or 0))
            self.guard_frames = getattr(self, "guard_frames", 0) + 1
            if frac > 0.002:
                self.guard_repaired = getattr(self, "guard_repaired", 0) + 1
        self.prev_out, self.prev_in = y, gi
        mf = float(getattr(s, "multiframe", 0) or 0)
        if mf > 0 and self.net is not None:     # the film's own fine texture instead of the AI's
            y = multiframe.texture(y, x, 0.6 * mf)
        if s.sharpen > 0:   # unsharp mask
            blur = F.avg_pool2d(F.pad(y, (2, 2, 2, 2), mode="replicate"), 5, stride=1)
            y = (y + float(s.sharpen) * 1.2 * (y - blur)).clamp(0, 1)
        return y

    @torch.inference_mode()
    def restore_batch(self, jobs):
        """jobs: list of (prev, cur, nxt, cut). Returns restored frames in order."""
        strength = float(getattr(self.s, "detail_guard", 0) or 0)
        xs, refs = [], []
        for j in jobs:
            x = self._pre(*j)
            xs.append(x)
            if strength > 0:
                toned = getattr(self, "_toned", None)
                toned = j[1] if toned is None or toned.shape != x.shape else toned
                prev = None if j[0] is j[1] else j[0]
                nxt = None if j[2] is j[1] else j[2]
                refs.append((toned, prev, nxt, detail_guard.damage_mask(x, toned)))
            else:
                refs.append(None)
        mf = float(getattr(self.s, "multiframe", 0) or 0)
        if mf > 0:      # after the damage map, so the merge is not mistaken for a dust repair
            wide = getattr(self, "_wide", None) or {}
            db = float(getattr(self.s, "deblur", 0) or 0) * min(1.0, mf)
            if getattr(self.s, "model", "") == "anime":
                db = 0.0                           # clean line art would only get halos
            out = []
            for x, j in zip(xs, jobs):
                nb = wide.get(id(j[1]))
                if nb is None:
                    nb = [(-1, None if j[0] is j[1] else j[0]), (1, None if j[2] is j[1] else j[2])]
                f = multiframe.fuse_many(x, nb, mf)
                if db > 0 and f is not x:          # only a merged (grain-cleaned) frame is de-blurred
                    f = multiframe.deblur(f, db)
                out.append(f)
            xs = out
        if self.colorizer is not None:
            xs = self._colourize(xs, [j[3] for j in jobs])
        ys = self._ai(xs)
        return [self._post(x, y, j[3], r) for x, y, j, r in zip(xs, ys, jobs, refs)]

    def restore_frame(self, prev, cur, nxt, cut):
        return self.restore_batch([(prev, cur, nxt, cut)])[0]

    def _segment(self, info, start, count, *rest):
        """⬛ With black bars: the AI works on the picture only (smaller frames), the bars are added back as
        pure black when the frames are saved."""
        crop = getattr(self, "_crop", None)
        if not crop or not any(crop):
            self._pad, self._crop_now = None, None
            return self._segment_run(info, start, count, *rest)
        t, b, l, r = crop
        H, W = self.out_size
        sy, sx = H / float(info.height), W / float(info.width)
        ch = int(round((info.height - t - b) * sy)); ch -= ch % 2
        cw = int(round((info.width - l - r) * sx)); cw -= cw % 2
        y0 = min(H - ch, int(round(t * sy))); y0 -= y0 % 2
        x0 = min(W - cw, int(round(l * sx))); x0 -= x0 % 2
        full = (self.out_size, self.reader_size)
        self.out_size = (ch, cw)
        if self.reader_size:
            self.reader_size = (cw, ch)
        self._pad, self._crop_now = (W, H, x0, y0), crop
        try:
            return self._segment_run(info, start, count, *rest)
        finally:
            self.out_size, self.reader_size = full
            self._pad = self._crop_now = None

    def _segment_run(self, info, start, count, out_path, encoder, bitrate, done_before, total, t0):
        H, W = self.out_size
        writer = fio.AsyncWriter(out_path, W, H, info.fps_str, encoder, bitrate,      # encodes in background
                                 pad=getattr(self, "_pad", None))
        reader = fio.FrameReader(info, start, count, pre=self.s.ff_pre or None, size=self.reader_size,
                                 crop=getattr(self, "_crop_now", None))
        det = SceneCutDetector()
        live = LiveFeed(self.progress)
        gate = acc.FrameGate(self.s.speed)
        gate.cfg = dict(gate.cfg, reuse=0.0)     # restoration detail is per frame: only skip true repeats
        last_y = None
        face_pool, face_jobs = None, []
        self.reset()
        damage_map = None
        if getattr(self, "_damage_database", None):
            from .damage_scan import DamageMap
            damage_map = DamageMap(self._damage_database)
        rq, errors = queue.Queue(maxsize=4), []

        def rd():
            try:
                while not self.stop.is_set():
                    b = reader.read(8)
                    rq.put(b)
                    if b is None:
                        return
            except Exception as e:  # noqa
                errors.append(e)
                rq.put(None)
        threading.Thread(target=rd, daemon=True).start()
        buf, pos, written, eof = [], 0, 0, False   # buf[pos] = next frame to restore
        R = 1
        if float(getattr(self.s, "multiframe", 0) or 0) > 0:
            R = max(1, min(8, int(getattr(self.s, "mf_window", 1) or 1)))
            if getattr(self.s, "turbo", False):
                R = min(R, 2)                      # ⚡ Turbo: a smaller window keeps it fast
        thumbs = {}
        try:
            while True:
                if self.stop.is_set():
                    raise Cancelled()
                if errors:
                    raise errors[0]
                if not eof:
                    try:
                        b = rq.get(timeout=0.5)
                    except queue.Empty:
                        continue
                    if b is None:
                        eof = True
                    else:
                        from .gpu_upload import upload     # ⚡ pinned-memory copy to the graphics card
                        tb = upload(np.ascontiguousarray(b), self.device).permute(0, 3, 1, 2).float().div_(255.0)
                        sm = acc.small_batch(tb)              # one GPU->CPU copy per batch
                        for k in range(tb.shape[0]):
                            t = tb[k:k + 1]
                            thumbs[id(t)] = sm[k]
                            buf.append((t, det.is_cut_small(sm[k])))
                outs = []
                jobs, slots = [], []          # frames needing restoration this round
                self._wide = {}
                # a frame can be restored once its next neighbours are known (or at the end)
                while pos < len(buf) and (pos + R < len(buf) or eof):
                    c, cut = buf[pos]
                    first = pos == 0 and written == 0 and not outs
                    cut = cut or first
                    prev = c if (cut or pos == 0) else buf[pos - 1][0]   # never across a cut
                    if pos + 1 < len(buf):
                        n, ncut = buf[pos + 1]
                        nxt = c if ncut else n
                    else:
                        nxt = c
                    if R > 1:                 # 🎞 whole-shot window: the same shot only
                        self._wide[id(c)] = shot_window(buf, pos, R, cut)
                    if damage_map is None and gate.decide(acc.gray_np(thumbs[id(c)]), cut) == acc.DUP and (last_y is not None or jobs):
                        outs.append(None)                # repeated frame -> reuse the previous result
                    else:
                        slots.append(len(outs))
                        outs.append("job")
                        if damage_map is not None:
                            rgb = (c[0].permute(1, 2, 0).mul(255).round().to(torch.uint8).cpu().numpy())
                            details = damage_map.read(start + written + len(outs) - 1, rgb)
                            jobs.append((prev, c, nxt, cut, details))
                        else:
                            jobs.append((prev, c, nxt, cut))
                    pos += 1
                if jobs:
                    for k, y in zip(slots, self.restore_batch(jobs)):
                        outs[k] = y
                self._wide = None
                for k in range(len(outs)):            # fill repeats with the frame before them
                    if outs[k] is None:
                        outs[k] = outs[k - 1] if k > 0 else last_y
                if outs:
                    last_y = outs[-1]
                    src = buf[pos - 1][0]
                    live(lambda: tensor_to_np(src), lambda: tensor_to_np(last_y),
                         frame=start + written + len(outs))
                if pos > R:                       # keep R frames of history (one without the wide merge)
                    for t, _ in buf[:pos - R]:
                        thumbs.pop(id(t), None)
                    buf = buf[pos - R:]
                    pos = R
                if outs:
                    y = torch.cat(outs, 0)
                    arr = (y.clamp(0, 1) * 255 + 0.5).to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
                    if self.faces is not None:            # sharper, natural faces (GFPGAN)
                        # runs on a worker thread, in order, so the GPU can already restore the next batch
                        if face_pool is None:
                            from concurrent.futures import ThreadPoolExecutor
                            face_pool = ThreadPoolExecutor(1, thread_name_prefix="faces")
                        face_jobs.append(face_pool.submit(
                            lambda a=arr: np.stack([self.faces(fr_, float(self.s.faces)) for fr_ in a])))
                        while len(face_jobs) > 2:
                            writer.write(face_jobs.pop(0).result())
                    else:
                        writer.write(arr)
                    written += arr.shape[0]
                    el = time.time() - t0
                    fps = (done_before + written - self._resume) / max(el, 1e-3)
                    self.progress(stage=self.stage_name, fraction=(done_before + written) / max(total, 1), fps=fps,
                                  eta=(total - done_before - written) / max(fps, 1e-3),
                                  frame=done_before + written, total=total)
                if eof and pos >= len(buf):
                    break
            while face_jobs:
                writer.write(face_jobs.pop(0).result())
            if damage_map is not None and written != self._damage_count:
                raise RuntimeError("The restored video frame count does not match the detailed damage scan.")
            writer.close()
            if gate.report():
                self.log(gate.report().replace("AI ran", "restoration ran"))
        except BaseException:
            writer.abort()
            raise
        finally:
            reader.close()
            if damage_map is not None:
                damage_map.close()
            if face_pool is not None:
                face_pool.shutdown(wait=False, cancel_futures=True)
        return written

    def convert(self, input_path, output_path):
        """HDR10 output is switched on only while the FINAL file is written (not for temp files)."""
        self._detailed_work = None
        try:
            from .automatic_settings import prepare
            self.s = prepare(self.s, self.s.analysis_tab, input_path, self.log, self.progress, self.stop)
            return self._convert(input_path, output_path)
        finally:
            fio.HDR_OUT = 0
            if self._detailed_work and os.path.exists(self._detailed_work):
                from .diskspace import remove_job_files
                remove_job_files(self._detailed_work, log=self.log)

    def _color_fix(self, input_path):
        """🎨 auto colour correction: added to the decoding filters (once per video)."""
        from .colorfix import combine, filter_for
        if not hasattr(self, "_ff_base"):
            self._ff_base = self.s.ff_pre
        dl = ""
        if getattr(self.s, "logo", None):          # 🚫 logo / watermark filled from its surroundings, first
            from .logo import delogo_filter
            try:
                src = fio.probe(input_path)
                dl = delogo_filter(self.s.logo, src.width, src.height)
            except Exception:
                dl = delogo_filter(self.s.logo)
            if dl:
                self.log(f"🚫 Removing the logo / watermark at {self.s.logo}")
        self.s.ff_pre = combine(dl, self._ff_base, filter_for(input_path, getattr(self.s, "color_fix", "Off"), self.log))

    def _convert(self, input_path, output_path):
        self._color_fix(input_path)
        s = self.s
        source = fio.probe(input_path)
        self.log(f"Restoring {os.path.basename(input_path)}  {source.width}x{source.height} "
                 f"@ {float(source.fps):.3f} fps, {source.frames} frames")
        safe = "".join(c if c.isalnum() or c in " ._-()" else "_"
                       for c in os.path.splitext(os.path.basename(output_path))[0]).strip()
        parts = os.path.join(FOLDERS["temp"], "restore_" + (safe or "job"))
        if s.detailed_damage_scan:
            os.makedirs(FOLDERS["temp"], exist_ok=True)
            parts = tempfile.mkdtemp(prefix="restore_detailed_", dir=FOLDERS["temp"])
            self._detailed_work = parts
        os.makedirs(parts, exist_ok=True)
        info = source
        if s.stabilize:
            from .stabilize import StabilizeCancelled, stabilize_file
            enc0 = fio.pick_encoder(s.encoder, source.width, self.hw.encoders)
            try:
                stab = stabilize_file(source, parts, enc0, log=self.log, progress=self.progress, stop=self.stop)
            except StabilizeCancelled:
                raise Cancelled()
            if stab:
                info = fio.probe(stab)
                info.fps, info.fps_str, info.frames = source.fps, source.fps_str, source.frames
        if s.target_fps:
            from .framerate import convert_fps
            from .stabilize import StabilizeCancelled
            enc0 = fio.pick_encoder(s.encoder, info.width, self.hw.encoders)
            try:
                conv = convert_fps(info, parts, enc0, s.target_fps, s.fps_method, log=self.log,
                                   progress=self.progress, stop=self.stop)
            except StabilizeCancelled:
                raise Cancelled()
            from .framerate import slow_factor
            if conv and slow_factor(s.target_fps):
                info = fio.probe(conv)          # same frame rate, k x longer
                info.fps, info.fps_str = source.fps, source.fps_str
                info.frames = max(1, int(round(info.duration * float(source.fps))))
                conv = None
            if conv:
                from .framerate import parse_fps
                dst = parse_fps(s.target_fps)
                info = fio.probe(conv)
                # use the exact rate (containers sometimes report e.g. 59.94 as 19001/317)
                info.fps, info.fps_str = dst, f"{dst.numerator}/{dst.denominator}"
                info.frames = max(1, int(round(info.duration * float(dst))))
        self.log(f"Frame rate: {float(info.fps):.3f} fps ({info.fps_str})"
                 + ("" if info.fps == source.fps else f" - changed from {float(source.fps):.3f}"))
        self._prepare(info)
        self._crop = fio.letterbox(info, self.log) if getattr(s, "skip_bars", True) else None   # ⬛ bars skipped
        self._damage_database = None
        if s.detailed_damage_scan:
            from .damage_scan import scan
            self._damage_database = os.path.join(parts, "damage-map.sqlite")
            scan_size = self.reader_size
            if self._crop and any(self._crop) and scan_size:
                t, b, l, r = self._crop
                H, W = self.out_size
                ch = int(round((info.height - t - b) * H / float(info.height)))
                cw = int(round((info.width - l - r) * W / float(info.width)))
                scan_size = (cw - cw % 2, ch - ch % 2)
            self.log("Detailed damage scan: mapping all frames before restoration.")
            try:
                self._damage_count = scan(info, self._damage_database, s.dust, s.scratches, self.progress,
                                          self.stop, pre=s.ff_pre or None, size=scan_size, crop=self._crop,
                                          device=self.device, log=self.log)
            except InterruptedError as exc:
                raise Cancelled(str(exc)) from exc
            self.log(f"Detailed damage scan: {self._damage_count} frames mapped.")
        H, W = self.out_size
        encoder = fio.pick_encoder(s.encoder, W, self.hw.encoders)
        bitrate, audio_mode = fio.plan_size(source, s.target_size_gb, MIN_SIZE_GB, min(s.max_size_gb, MAX_SIZE_GB))
        if s.bitrate_override:
            bitrate, audio_mode = s.bitrate_override, "copy"
        self.log(f"Output {W}x{H} (aspect ratio kept, {W / H:.3f}:1), encoder {encoder}, {bitrate / 1e6:.1f} Mbps")
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        seg = max(1, int(round(s.segment_seconds * float(info.fps))))
        segs = [(st, min(seg, info.frames - st)) for st in range(0, info.frames, seg)]
        if self._damage_database:
            segs = [(0, self._damage_count)]
        files, done, t0, self._resume = [], 0, time.time(), 0
        if getattr(s, "hdr", 0) and not source.hdr and not getattr(s, "bitrate_override", 0):
            fio.HDR_OUT = int(s.hdr)          # final output blocks are written as HDR10
            self.log(f"SDR → HDR10 output, peak {int(s.hdr)} nits (inverse tone mapping).")
        for k, (st, cnt) in enumerate(segs):
            part = os.path.join(parts, f"part_{k:04d}.mp4")
            files.append(part)
            if os.path.exists(part + ".done") and os.path.exists(part):
                done += cnt
                self._resume, t0 = done, time.time()
                continue
            n = None if k == len(segs) - 1 else cnt
            done += self._segment(info, st, n, part, encoder, bitrate, done, info.frames, t0)
            open(part + ".done", "w").close()
        self.progress(stage="Finishing", fraction=1.0)
        if getattr(self, "guard_frames", 0):
            self.log(f"🛡 Detail guard: {getattr(self, 'guard_repaired', 0)} of {self.guard_frames} frames had "
                     f"distorted areas put back from the original (dust and scratch repairs kept).")
        fio.mux_final(files, source, output_path, s.output_format, os.path.join(parts, "list.txt"),
                      audio_mode, stereo=False)   # audio/subtitles always from the original
        from .framerate import slow_factor
        k = slow_factor(s.target_fps)
        if k and source.has_audio:              # slow the sound down too (pitch kept), drop subtitles
            tmp = os.path.splitext(output_path)[0] + ".slow" + os.path.splitext(output_path)[1]
            tempo = ",".join(["atempo=0.5"] * (k // 2))
            r = fio.run([fio.ffmpeg_bin(), "-v", "error", "-y", "-i", output_path, "-map", "0:v", "-map", "0:a?",
                         "-c:v", "copy", "-af", tempo, "-c:a", "aac", "-b:a", "256k", tmp])
            if r.returncode == 0:
                os.replace(tmp, output_path)
                self.log(f"Slow motion {k}x: sound slowed to match (pitch kept).")
        from .diskspace import remove_job_files
        remove_job_files(parts, log=self.log)
        self.log(f"Restored: {output_path} ({os.path.getsize(output_path) / 1024 ** 3:.2f} GB)")
        return output_path

    def preview(self, input_path, seconds):
        self._color_fix(input_path)
        info = fio.probe(input_path)
        self._prepare(info)
        start = max(1, int(seconds * float(info.fps)))
        r = fio.FrameReader(info, start - 1, 3, pre=self.s.ff_pre or None, size=self.reader_size)
        fr = r.read(3)
        r.close()
        if fr is None or len(fr) < 3:
            raise RuntimeError("Could not read frames at that time")
        x = torch.from_numpy(fr).to(self.device).permute(0, 3, 1, 2).float() / 255.0
        y = self.restore_frame(x[0:1], x[1:2], x[2:3], True)
        H, W = self.out_size
        raw = fio.FrameReader(info, start, 1)
        o = raw.read(1)
        raw.close()
        src = torch.from_numpy(o).to(self.device).permute(0, 3, 1, 2).float() / 255.0 if o is not None else x[1:2]
        orig = F.interpolate(src, size=(H, W), mode="bicubic", align_corners=False).clamp(0, 1)
        to_np = lambda t: (t[0] * 255 + 0.5).to(torch.uint8).permute(1, 2, 0).cpu().numpy()
        after = to_np(y)
        if self.faces is not None:
            after = self.faces(after, float(self.s.faces))
        return to_np(orig), after
