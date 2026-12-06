# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""RIFE AI frame interpolation (Practical-RIFE 4.2x, MIT licence) for the Upscale frame-rate option.

FFmpeg's minterpolate guesses motion with block matching and often leaves warped "halos" around
moving objects. RIFE is a neural network trained to synthesise the in-between frame, so it is
far cleaner - and on a GPU it is also much faster.

The network (IFNet HDv3) is rebuilt from the tensor shapes stored in the checkpoint, so the
4.2x family (4.22, 4.25, 4.26) loads without version-specific code. A self-test runs at load:
if anything does not add up the caller falls back to FFmpeg interpolation."""
import io
import os
import zipfile

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import FOLDERS

RIFE_DIR = os.path.join(FOLDERS["models"], "rife")
WEIGHTS = os.path.join(RIFE_DIR, "flownet.pkl")
# Hugging Face mirrors of the official Practical-RIFE weights (Google-Drive-only upstream)
ZIP_MIRRORS = [("Bash2X/RIFE-Models", "RIFE_v4.25.zip"), ("anon0077/RIFE-Models", "RIFE_v4.25.zip"),
               ("Bash2X/RIFE-Models", "RIFE_v4.26.zip")]
REPO_MIRRORS = ["daydreamlive/RIFE"]


# ---------------------------------------------------------------- download
def is_downloaded():
    return os.path.exists(WEIGHTS) and os.path.getsize(WEIGHTS) > 1_000_000


def download(log=print):
    if is_downloaded():
        return WEIGHTS
    from huggingface_hub import HfApi, hf_hub_download
    os.makedirs(RIFE_DIR, exist_ok=True)
    errors = []
    for repo, fname in ZIP_MIRRORS:
        try:
            log(f"Downloading RIFE model ({repo}/{fname}) ...")
            z = hf_hub_download(repo, fname)
            with zipfile.ZipFile(z) as zf:   # read only the weights member (no extracting paths)
                member = next(n for n in zf.namelist() if n.replace("\\", "/").endswith("flownet.pkl"))
                data = zf.read(member)
            _save(data)
            return WEIGHTS
        except Exception as e:      # noqa
            errors.append(f"{repo}: {e}")
    for repo in REPO_MIRRORS:
        try:
            files = HfApi().list_repo_files(repo)
            pick = next(f for f in files if f.endswith((".pkl", ".pth", ".safetensors")))
            log(f"Downloading RIFE model ({repo}/{pick}) ...")
            p = hf_hub_download(repo, pick)
            if pick.endswith(".safetensors"):
                from safetensors.torch import load_file
                buf = io.BytesIO()
                torch.save(load_file(p), buf)
                _save(buf.getvalue())
            else:
                with open(p, "rb") as f:
                    _save(f.read())
            return WEIGHTS
        except Exception as e:      # noqa
            errors.append(f"{repo}: {e}")
    raise RuntimeError("RIFE model could not be downloaded: " + " | ".join(errors))


def _save(data):
    tmp = WEIGHTS + ".part"
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, WEIGHTS)


# ---------------------------------------------------------------- network
_GRID = {}


def warp(img, flow):
    key = (str(flow.device), flow.dtype, tuple(flow.shape))
    if key not in _GRID:
        b, _, h, w = flow.shape
        hor = torch.linspace(-1.0, 1.0, w, device=flow.device, dtype=flow.dtype).view(1, 1, 1, w).expand(b, -1, h, -1)
        ver = torch.linspace(-1.0, 1.0, h, device=flow.device, dtype=flow.dtype).view(1, 1, h, 1).expand(b, -1, -1, w)
        if len(_GRID) > 8:
            _GRID.clear()
        _GRID[key] = torch.cat([hor, ver], 1)
    flow = torch.cat([flow[:, 0:1] / ((img.shape[3] - 1.0) / 2.0), flow[:, 1:2] / ((img.shape[2] - 1.0) / 2.0)], 1)
    g = (_GRID[key] + flow).permute(0, 2, 3, 1)
    return F.grid_sample(img, g, mode="bilinear", padding_mode="border", align_corners=True)


def _conv(i, o, k=3, s=1, p=1):
    return nn.Sequential(nn.Conv2d(i, o, k, s, p, bias=True), nn.LeakyReLU(0.2, True))


class Head(nn.Module):
    def __init__(self, c, out):
        super().__init__()
        self.cnn0 = nn.Conv2d(3, c, 3, 2, 1)
        self.cnn1 = nn.Conv2d(c, c, 3, 1, 1)
        self.cnn2 = nn.Conv2d(c, c, 3, 1, 1)
        self.cnn3 = nn.ConvTranspose2d(c, out, 4, 2, 1)
        self.relu = nn.LeakyReLU(0.2, True)

    def forward(self, x):
        x = self.relu(self.cnn0(x))
        x = self.relu(self.cnn1(x))
        x = self.relu(self.cnn2(x))
        return self.cnn3(x)


class ResConv(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.conv = nn.Conv2d(c, c, 3, 1, 1)
        self.beta = nn.Parameter(torch.ones((1, c, 1, 1)))
        self.relu = nn.LeakyReLU(0.2, True)

    def forward(self, x):
        return self.relu(self.conv(x) * self.beta + x)


class IFBlock(nn.Module):
    def __init__(self, in_planes, c, n_res, out_ch):
        super().__init__()
        self.conv0 = nn.Sequential(_conv(in_planes, c // 2, 3, 2, 1), _conv(c // 2, c, 3, 2, 1))
        self.convblock = nn.Sequential(*[ResConv(c) for _ in range(n_res)])
        self.lastconv = nn.Sequential(nn.ConvTranspose2d(c, 4 * out_ch, 4, 2, 1), nn.PixelShuffle(2))

    def forward(self, x, flow=None, scale=1.0):
        x = F.interpolate(x, scale_factor=1.0 / scale, mode="bilinear", align_corners=False)
        if flow is not None:
            flow = F.interpolate(flow, scale_factor=1.0 / scale, mode="bilinear", align_corners=False) / scale
            x = torch.cat((x, flow), 1)
        feat = self.convblock(self.conv0(x))
        tmp = F.interpolate(self.lastconv(feat), scale_factor=scale, mode="bilinear", align_corners=False)
        return tmp[:, :4] * scale, tmp[:, 4:5], tmp[:, 5:]


class IFNet(nn.Module):
    """IFNet HDv3 rebuilt from a checkpoint's shapes (blocks, widths, feature channels)."""

    def __init__(self, sd):
        super().__init__()
        self.feat_ch = sd["encode.cnn3.weight"].shape[1] if "encode.cnn3.weight" in sd else 0
        if self.feat_ch:
            self.encode = Head(sd["encode.cnn0.weight"].shape[0], self.feat_ch)
        nb = 0
        while f"block{nb}.conv0.0.0.weight" in sd:
            nb += 1
        if nb < 3:
            raise RuntimeError("not a RIFE IFNet checkpoint")
        blocks = []
        for i in range(nb):
            w0 = sd[f"block{i}.conv0.0.0.weight"]
            c = sd[f"block{i}.conv0.1.0.weight"].shape[0]
            n_res = len({k.split(".")[2] for k in sd if k.startswith(f"block{i}.convblock.")})
            out_ch = sd[f"block{i}.lastconv.0.weight"].shape[1] // 4
            blocks.append(IFBlock(w0.shape[1], c, n_res, out_ch))
        self.blocks = nn.ModuleList(blocks)
        f2 = 2 * self.feat_ch
        extra = blocks[0].lastconv[0].out_channels // 4 - 5
        if blocks[0].conv0[0][0].in_channels != 7 + f2:
            raise RuntimeError("unsupported RIFE layout (first block)")
        for b in blocks[1:]:
            if b.conv0[0][0].in_channels != 7 + f2 + 1 + extra + 4:
                raise RuntimeError("unsupported RIFE layout (refine block)")
        self.extra = extra

    def load(self, sd):
        mapped = {}
        for k, v in sd.items():
            if k.startswith("block"):
                i, rest = k[5:].split(".", 1)
                k = f"blocks.{i}.{rest}"
            mapped[k] = v
        self.load_state_dict(mapped, strict=True)

    def forward(self, img0, img1, t, scale=1.0):
        """img0/img1 (B,3,H,W) 0..1 padded; t (B,1,1,1) in 0..1 -> middle frame."""
        b, _, h, w = img0.shape
        t = t.expand(b, 1, h, w).to(img0.dtype)
        f0 = self.encode(img0) if self.feat_ch else img0[:, :0]
        f1 = self.encode(img1) if self.feat_ch else img1[:, :0]
        n = len(self.blocks)
        scales = [2 ** (n - 1 - i) / scale for i in range(n)]
        flow = mask = feat = None
        w0, w1 = img0, img1
        for i, blk in enumerate(self.blocks):
            if flow is None:
                flow, mask, feat = blk(torch.cat((img0, img1, f0, f1, t), 1), None, scale=scales[i])
            else:
                wf0, wf1 = warp(f0, flow[:, :2]), warp(f1, flow[:, 2:4])
                fd, mask, feat = blk(torch.cat((w0, w1, wf0, wf1, t, mask, feat), 1), flow, scale=scales[i])
                flow = flow + fd
            w0, w1 = warp(img0, flow[:, :2]), warp(img1, flow[:, 2:4])
        m = torch.sigmoid(mask)
        return w0 * m + w1 * (1 - m)


# ---------------------------------------------------------------- interpolator
class Rife:
    def __init__(self, device, fp16=True, backend="cuda", log=print):
        path = download(log)
        sd = torch.load(path, map_location="cpu", weights_only=True)   # tensors only - safe to load
        if isinstance(sd, dict) and "state_dict" in sd:
            sd = sd["state_dict"]
        sd = {k[7:] if k.startswith("module.") else k: v for k, v in sd.items()}
        net = IFNet(sd)
        net.load(sd)
        self.device = device
        self.half = bool(fp16 and backend == "cuda")
        self.net = net.eval().to(device)
        if self.half:
            self.net = self.net.half()
        self._selftest()
        log(f"RIFE AI interpolation ready ({len(net.blocks)} blocks, {'fp16' if self.half else 'fp32'}).")

    @torch.inference_mode()
    def _selftest(self):
        g = torch.linspace(0, 1, 192, device=self.device)
        a = torch.stack([g.view(1, -1).expand(128, -1), g.view(-1, 1).expand(-1, 192)[:128],
                         (g.view(1, -1).expand(128, -1) * 0.5 + 0.25)]).unsqueeze(0)
        out = self.interpolate(a, a, torch.tensor([0.5]))
        err = (out - a).abs().mean().item()
        if not (err == err) or err > 0.03:
            raise RuntimeError(f"RIFE self-test failed (error {err:.3f})")

    @torch.inference_mode()
    def interpolate(self, a, b, t, scale=None):
        """a,b (B,3,H,W) 0..1 float on device, t (B,) times -> (B,3,H,W)."""
        _, _, h, w = a.shape
        if scale is None:
            scale = 0.5 if h * w > 2_500_000 else 1.0      # 4K: estimate motion at half size
        m = max(128, int(128 / scale))
        ph, pw = ((h - 1) // m + 1) * m, ((w - 1) // m + 1) * m
        pad = (0, pw - w, 0, ph - h)
        dt = torch.float16 if self.half else torch.float32
        x0 = F.pad(a, pad, mode="replicate").to(dt)
        x1 = F.pad(b, pad, mode="replicate").to(dt)
        tt = t.to(self.device, dt).view(-1, 1, 1, 1)
        out = self.net(x0, x1, tt, scale=scale)
        return out[:, :, :h, :w].float().clamp(0, 1)


def convert(info, dst, out, encoder, log=print, progress=None, stop=None, prof=None, play_fps=None):
    """Write `out` at frame rate `dst` (Fraction) with RIFE in-between frames.
    Exact output frame count = round(duration * dst), so audio stays in sync."""
    import time

    import numpy as np

    from . import ffmpeg_io as fio
    from . import hardware
    from .stabilize import StabilizeCancelled
    prof = prof or hardware.detect("auto")
    rife = Rife(prof.device, fp16=prof.fp16, backend=prof.backend, log=log)
    src_fps, dst_f = float(info.fps), float(dst)
    total = max(1, int(round(info.duration * dst_f)))
    w, h = info.width, info.height
    bitrate = int(min(max(w * h * dst_f * 0.35, 30e6), 150e6))      # high-quality intermediate
    pf = play_fps or dst          # slow motion: the new frames are PLAYED at the original rate
    writer = fio.FrameWriter(out, w, h, f"{pf.numerator}/{pf.denominator}", encoder, bitrate)
    reader = fio.FrameReader(info, 0, None)
    bs = 8 if prof.vram_gb >= 12 else 4 if prof.vram_gb >= 6 else 2
    if h * w > 2_500_000:
        bs = max(1, bs // 2)
    frames = {}                  # source index -> uint8 HxWx3
    next_src = 0
    eof = False
    t0 = time.time()

    def get(i):
        nonlocal next_src, eof
        while i >= next_src and not eof:
            batch = reader.read(16)
            if batch is None:
                eof = True
                break
            for fr in batch:
                frames[next_src] = fr
                next_src += 1
        return frames.get(min(i, next_src - 1))

    try:
        j = 0
        while j < total:
            if stop is not None and stop.is_set():
                raise StabilizeCancelled()
            jobs, outs = [], []
            for jj in range(j, min(total, j + bs * 2)):
                p = jj * src_fps / dst_f
                i0 = int(p)
                frac = p - i0
                a = get(i0)
                if a is None:
                    break
                if frac < 0.02 or get(i0 + 1) is None or i0 + 1 >= next_src:
                    outs.append(("copy", a))
                elif frac > 0.98:
                    outs.append(("copy", get(i0 + 1)))
                else:
                    outs.append(("ai", len(jobs)))
                    jobs.append((a, get(i0 + 1), frac))
            if not outs:
                break
            made = []
            for k in range(0, len(jobs), bs):
                part = jobs[k:k + bs]
                A = torch.from_numpy(np.stack([p[0] for p in part])).to(prof.device).permute(0, 3, 1, 2).float() / 255
                B = torch.from_numpy(np.stack([p[1] for p in part])).to(prof.device).permute(0, 3, 1, 2).float() / 255
                T = torch.tensor([p[2] for p in part])
                r = rife.interpolate(A, B, T)
                made.extend(list((r * 255 + 0.5).to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()))
            batch = np.stack([v if kind == "copy" else made[v] for kind, v in outs])
            writer.write(batch)
            j += len(outs)
            lo = int(j * src_fps / dst_f) - 2
            for key in [k for k in frames if k < lo]:
                del frames[key]
            if progress:
                el = time.time() - t0
                fps = j / max(el, 1e-3)
                progress(stage="Changing frame rate (RIFE AI)", fraction=j / total, fps=fps, frame=j,
                         total=total, eta=(total - j) / max(fps, 1e-3))
        if j < total:          # source ended early: clone the last frame to keep the exact count
            last = frames[max(frames)] if frames else None
            if last is not None:
                writer.write(np.stack([last] * (total - j)))
        writer.close()
    except BaseException:
        writer.abort()
        raise
    finally:
        reader.close()
    return out
