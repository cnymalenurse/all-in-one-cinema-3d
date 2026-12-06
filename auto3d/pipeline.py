# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""Conversion pipeline: analyse -> depth -> self-adjusting stereo render -> encode -> mux."""
import hashlib
import json
import os
import queue
import threading
import time
from collections import deque

import numpy as np
import torch
import torch.nn.functional as F

from . import ffmpeg_io as fio
from .analyzer import (MovieProfile, SceneCutDetector, compute_params, detect_letterbox,
                       frame_stats, frame_stats_batch)
from . import hardware
from .config import FOLDERS
from .config import FORMATS, layout_size
from .config import AUTO, DEPTH_MODELS, MAX_SIZE_GB, MIN_SIZE_GB, PRESETS, JobSettings, Preset
from .config import CUSTOM_PREFIX, FLAT_FORMATS, MULTIVIEW
from .depth import BlendEstimator, DepthEstimator, make_estimator
from . import accelerator as acc
from .live import LiveFeed, tensor_to_np
from .stereo import detail_boost, guided_filter, render_stereo

WINDOW_RADIUS = 12          # frames on each side used to smooth per-scene settings
ANALYSIS_SAMPLES = 48        # more sample frames = steadier automatic 3D settings


class Cancelled(Exception):
    pass


_ESTIMATOR_CACHE = {}


def resolve_settings(settings: JobSettings, prof):
    """Fill in every 'auto' value with the best choice for the detected GPU."""
    s = JobSettings.from_dict(settings.to_dict())
    if s.model.startswith(CUSTOM_PREFIX) and len([b for b in s.blend if float(b[1]) > 0]) >= 1:
        pass   # custom blended model
    elif s.model == AUTO or s.model not in DEPTH_MODELS:
        s.model = prof.model
        s.blend = []
    if not s.batch_size:
        s.batch_size = prof.batch_size
    if not s.depth_resolution:
        s.depth_resolution = prof.depth_resolution
    if s.blend and s.model.startswith(CUSTOM_PREFIX) and not settings.batch_size:
        # each extra model costs memory and time -> smaller batches
        s.batch_size = max(1, s.batch_size // len(s.blend))
    return s


def get_estimator(settings: JobSettings, prof, log):
    blend = tuple((str(n), float(w)) for n, w in settings.blend) if settings.model.startswith(CUSTOM_PREFIX) else ()
    key = (settings.model, blend, settings.depth_resolution, prof.backend)
    if key not in _ESTIMATOR_CACHE:
        _ESTIMATOR_CACHE.clear()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if blend:
            _ESTIMATOR_CACHE[key] = BlendEstimator(list(blend), prof.device, fp16=prof.fp16,
                                                   input_height=settings.depth_resolution,
                                                   backend=prof.backend, log=log)
        else:
            _ESTIMATOR_CACHE[key] = make_estimator(settings.model, prof.device, fp16=prof.fp16,
                                                   input_height=settings.depth_resolution,
                                                   backend=prof.backend, log=log)
    return _ESTIMATOR_CACHE[key]


def _is_oom(e):
    return isinstance(e, getattr(torch.cuda, "OutOfMemoryError", ())) or \
        "out of memory" in str(e).lower() or "not enough gpu memory" in str(e).lower()


def _resume_parts_dir(input_path, output_path, settings, profile, hw, encoder, bitrate, studio):
    source = os.stat(input_path)
    render_settings = settings.to_dict()
    render_settings.pop("batch_size", None)  # OOM retries can safely resume at a smaller batch size.
    studio_state = None
    if studio is not None:
        studio_state = dict(start_scale=studio.start_scale, alpha=studio.alpha, guided=studio.guided,
                            seg_base=studio.seg_base, haze=studio.haze,
                            segmentation=studio.seg is not None, painting=studio.painter is not None,
                            matting=studio.matter is not None)
    signature = dict(
        version=1, source=os.path.normcase(os.path.realpath(input_path)),
        source_size=source.st_size, source_mtime_ns=source.st_mtime_ns,
        source_device=source.st_dev, source_inode=source.st_ino,
        output=os.path.normcase(os.path.realpath(output_path)), settings=render_settings,
        profile=dict(crop=profile.crop, spread=profile.spread, std=profile.std, boost=profile.boost),
        hardware=dict(backend=hw.backend, device=str(hw.device), name=hw.name, fp16=hw.fp16),
        encoder=encoder, bitrate=bitrate, studio=studio_state)
    digest = hashlib.sha256(json.dumps(signature, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    name = os.path.splitext(os.path.basename(output_path))[0]
    safe = "".join(c if c.isalnum() or c in " ._-()" else "_" for c in name).strip()
    return os.path.join(FOLDERS["temp"], f"{(safe or 'job')[:80]}-{digest[:24]}")


def _to_u8(frames_u8, device, crop):
    """numpy (B,H,W,3) uint8 -> cropped (B,3,h,w) uint8 tensor on the device (4x smaller than float)."""
    from .gpu_upload import upload                     # ⚡ pinned-memory copy to the graphics card
    t = upload(np.ascontiguousarray(frames_u8), device).permute(0, 3, 1, 2)
    top, bottom, left, right = crop
    h, w = t.shape[-2:]
    return t[:, :, top:h - bottom, left:w - right]


def _to_tensor(frames_u8, device, crop):
    return _to_u8(frames_u8, device, crop).float().div_(255.0)


class Converter:
    def __init__(self, settings: JobSettings, log=print, progress=None, stop_event=None):
        self.log = log
        self.progress = progress or (lambda *a, **k: None)
        self.stop = stop_event or threading.Event()
        self.hw = hardware.detect(settings.device)
        self.device = self.hw.device
        self.s = resolve_settings(settings, self.hw)
        self.preset = PRESETS[settings.preset]
        self.window = WINDOW_RADIUS
        self.manual_conv = None
        self.edge, self.smooth, self.scene_sens = 2, 2, 1.0
        from . import stereo
        stereo.OCCLUSION_FILL = bool(self.s.occlusion_fill)
        from . import stereo as _stereo
        _stereo.OCCLUSION_FILL = bool(getattr(self.s, "occlusion_fill", True))
        self.studio = None                     # 🎬 Studio 3D (made in convert / preview)
        self.speed = acc.SPEED_MODES.get(settings.speed, acc.SPEED_MODES[acc.DEFAULT_SPEED])
        self.auto_batch = not settings.batch_size
        fio.HWDEC = self.speed["hwdec"]
        fio.ENC_SPEED = settings.speed
        if self.s.manual:   # expert mode: user values replace the preset
            m = self.s
            self.preset = Preset(key=m.preset, name="Manual", tagline="",
                                 depth_budget_pct=m.m_depth_pct, subject_offset=0.0,
                                 popout_limit_pct=m.m_popout_pct, background_limit_pct=m.m_background_pct,
                                 gamma=m.m_gamma)
            self.manual_conv = m.m_convergence
            self.window = int(m.m_window)
            self.edge, self.smooth, self.scene_sens = int(m.m_edge), int(m.m_smooth), m.m_scene_sens

    # ------------------------------------------------------------ analysis
    def analyse(self, info, est):
        self.log("Analysing movie (black bars, depth character)...")
        n = ANALYSIS_SAMPLES
        times = [info.duration * (0.04 + 0.92 * i / max(n - 1, 1)) for i in range(n)]
        samples = []
        for i in range(0, n, 6):            # read in parallel groups (seeking is mostly waiting)
            if self.stop.is_set():
                raise Cancelled()
            samples += [f for f in fio.read_frames_at(info, times[i:i + 6], workers=6) if f is not None]
            self.progress(stage="Analysing", fraction=min(i + 6, n) / n * 0.5)
        crop = detect_letterbox(samples)
        self._samples = samples
        stats = []
        bs = max(1, min(8, self.s.batch_size or 4))
        for i in range(0, len(samples), bs):          # depth on the samples in batches
            if self.stop.is_set():
                raise Cancelled()
            x = _to_tensor(np.stack(samples[i:i + bs]), self.device, crop)
            stats += frame_stats_batch(est(x))
            self.progress(stage="Analysing", fraction=0.5 + min(i + bs, len(samples)) / len(samples) * 0.5)
        profile = MovieProfile(stats, crop)
        self.log("Movie profile: " + profile.describe())
        return profile

    _TUNED = {}

    def _autotune(self, est, profile):
        """Turbo engine: find the fastest depth batch size on real frames of this movie."""
        self._batch_key = None
        if not (self.speed["autotune"] and self.auto_batch and self.device.type == "cuda"):
            return
        samples = getattr(self, "_samples", [])
        if len(samples) < 2:
            return
        from . import learn3d
        blend = "+".join(f"{n}:{float(w):g}" for n, w in self.s.blend) if self.s.blend else ""
        self._batch_key = (f"{self.hw.name}|{self.s.model}|{blend}|{self.s.depth_resolution}|"
                           f"{samples[0].shape[0]}x{samples[0].shape[1]}|{self.s.speed}")
        key = self._batch_key
        if key not in self._TUNED:
            b = learn3d.batch_get(self._batch_key)
            if b:
                self._TUNED[key] = b
                self.log(f"📚 Turbo engine: batch size {b} remembered from an earlier movie - measuring skipped")
        if key not in self._TUNED:
            self.log("Turbo engine: finding the fastest batch size for your GPU...")
            base = max(1, self.s.batch_size)
            cands = sorted({max(1, base // 2), base, base * 2, base * 3} & set(range(1, 17)))
            frames = [samples[i % len(samples)] for i in range(max(cands))]

            def run(b):
                return float(est(_to_tensor(np.stack(b), self.device, profile.crop)).sum())
            self._TUNED[key] = acc.autotune_batch(run, frames, cands, self.log)
            learn3d.batch_put(self._batch_key, self._TUNED[key])
            torch.cuda.empty_cache()
        if self._TUNED[key] != self.s.batch_size:
            self.log(f"Turbo engine: batch size {self.s.batch_size} -> {self._TUNED[key]}")
        self.s.batch_size = self._TUNED[key]

    def _learn_batch(self, b):
        """📚 the graphics memory ran out: remember the smaller batch for this job from now on."""
        k = getattr(self, "_batch_key", None)
        if k:
            from . import learn3d
            learn3d.batch_put(k, b)
            self._TUNED[k] = min(self._TUNED.get(k, b), b)

    # ------------------------------------------------------------ rendering
    def _render_batch(self, recs, all_stats, scene_ids, profile, out_w, out_h, info):
        crop = profile.crop
        frames = torch.stack([r["frame"] for r in recs])
        if frames.dtype == torch.uint8:
            frames = frames.float().div_(255.0)
        depth = torch.stack([r["depth"] for r in recs])
        plist = []
        for r in recs:
            i = r["idx"]
            sid = scene_ids[i]
            lo_i, hi_i = max(0, i - self.window), min(len(all_stats), i + self.window + 1)
            win = [all_stats[j] for j in range(lo_i, hi_i) if scene_ids[j] == sid]
            plist.append(compute_params(win, self.preset, profile, frames.shape[-1],
                                        auto=self.s.auto_adjust, strength=self.s.strength,
                                        floating=self.s.floating_window,
                                        manual_convergence=self.manual_conv,
                                        cine_pop=float(getattr(self.s, "cine_pop", 0.0))))
        if self.s.scene_depth:      # per-scene overrides from the Scene depth editor
            from .scenes import factor_at
            fps = float(info.fps)
            for r, p in zip(recs, plist):
                f = factor_at(self.s.scene_depth, (getattr(self, "_seg_start", 0) + r["idx"]) / fps)
                if f != 1.0:
                    for k in ("budget_px", "pop_px", "bg_px", "fw_left", "fw_right"):
                        p[k] = p[k] * f
        lo = torch.tensor([p["lo"] for p in plist], device=self.device).view(-1, 1, 1, 1)
        sp = torch.tensor([p["spread"] for p in plist], device=self.device).view(-1, 1, 1, 1)
        norm = ((depth - lo) / sp).clamp(0, 1)
        norm = self._depth_filters(norm, frames, [scene_ids[r["idx"]] for r in recs])
        sids = [scene_ids[r["idx"]] for r in recs]
        studio = self.studio
        if studio is not None:                 # 🎬 1 rotoscoping + 2 depth per object (motion, edge refinement)
            norm = studio.refine(norm, frames, sids, keys=[r["depth"] for r in recs])
            studio.bridge(sids, plist)         # shot-by-shot: ease the depth across cuts
            for sid, p in zip(sids, plist):    # the director's correction for this scene
                f = studio.scale(sid)
                if f != 1.0:
                    for k in ("budget_px", "pop_px", "bg_px", "fw_left", "fw_right"):
                        p[k] = p[k] * f
        self._track_subtitle_depth(norm, plist, frames.shape[-1], recs)
        params = {k: torch.tensor([p[k] for p in plist], device=self.device, dtype=torch.float32)
                  for k in ("budget_px", "convergence", "gamma", "pop_px", "bg_px",
                            "fw_left", "fw_right")}
        if self.s.output_format in MULTIVIEW:             # 🔮 glasses-free display: many views in one quilt
            return self._render_quilt(frames, norm, params, out_w, out_h)
        if self.s.output_format in FLAT_FORMATS:          # 🎞 2D cinematic focus: one view, lens blur by depth
            from .stereo import refocus
            flat = refocus(frames, norm, params["convergence"], strength=max(0.3, float(self.s.strength)))
            top, bottom, l_, r_ = crop
            if any(crop):
                flat = F.pad(flat, (l_, r_, top, bottom))
            if flat.shape[-1] != out_w or flat.shape[-2] != out_h:
                flat = F.interpolate(flat, size=(out_h, out_w), mode="bilinear", align_corners=False)
            return (flat.clamp(0, 1) * 255.0 + 0.5).to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
        stats = {} if studio is not None else None
        plate = studio.plates(frames, norm, sids) if studio is not None else None   # 🎬 3 painting
        post = (lambda both, inf: studio.post(both, inf, sids)) if studio is not None else None
        left, right = render_stereo(frames, norm, params, edge=self.edge, smooth=self.smooth,
                                    plate=plate, stats=stats, post=post)
        if studio is not None:
            studio.after_render(stats, sids)   # checks the eyes, corrects the next frames
        if self.s.swap_eyes:
            left, right = right, left
        top, bottom, l_, r_ = crop
        if any(crop):
            left = F.pad(left, (l_, r_, top, bottom))
            right = F.pad(right, (l_, r_, top, bottom))
        ou = FORMATS.get(self.s.output_format, FORMATS["full_sbs"])[2]
        eye_h, eye_w = (out_h // 2, out_w) if ou else (out_h, out_w // 2)
        if left.shape[-1] != eye_w or left.shape[-2] != eye_h:
            down = eye_w * eye_h < left.shape[-1] * left.shape[-2]
            left = F.interpolate(left, size=(eye_h, eye_w), mode="area" if down else "bilinear")
            right = F.interpolate(right, size=(eye_h, eye_w), mode="area" if down else "bilinear")
        # side-by-side: left | right   ·   over-under: left on top, right below
        sbs = torch.cat([left, right], dim=-2 if ou else -1)
        sbs = (sbs.clamp(0, 1) * 255.0 + 0.5).to(torch.uint8).permute(0, 2, 3, 1)
        return sbs.cpu().numpy()

    def _render_quilt(self, frames, norm, params, out_w, out_h):
        """🔮 Multi-view: every frame becomes cols x rows views (left-most camera first) in one quilt picture."""
        from .config import view_size
        from .stereo import quilt, render_views
        mv = MULTIVIEW[self.s.output_format]
        vw, vh = view_size(self.s.output_format)
        B, _, H, W = frames.shape
        a = vw / vh
        if W / H > a:                                  # centre crop to the view's shape
            cw = max(2, int(round(H * a)))
            x0 = (W - cw) // 2
            fr = frames[..., x0:x0 + cw]
            dw = norm.shape[-1]
            nx0, ncw = int(round(x0 / W * dw)), max(2, int(round(cw / W * dw)))
            nr = norm[..., nx0:nx0 + ncw]
        else:
            ch = max(2, int(round(W / a)))
            y0 = (H - ch) // 2
            fr = frames[..., y0:y0 + ch, :]
            dh = norm.shape[-2]
            ny0, nch = int(round(y0 / H * dh)), max(2, int(round(ch / H * dh)))
            nr = norm[..., ny0:ny0 + nch, :]
        fr = F.interpolate(fr, size=(vh, vw), mode="area")
        sc = vw / W                                    # parallax keeps its share of the picture width
        out = []
        for k in range(B):
            p = {key: params[key][k:k + 1] * (sc if key in ("budget_px", "pop_px", "bg_px") else 1.0)
                 for key in ("budget_px", "convergence", "gamma", "pop_px", "bg_px")}
            views = render_views(fr[k:k + 1], nr[k:k + 1], p, mv["cols"] * mv["rows"], spread=mv["spread"],
                                 edge=self.edge, smooth=self.smooth)
            q = quilt(views, mv["cols"], mv["rows"])
            if q.shape[-1] != out_w or q.shape[-2] != out_h:
                q = F.interpolate(q[None], size=(out_h, out_w), mode="bilinear", align_corners=False)[0]
            out.append(q)
        q = torch.stack(out)
        return (q.clamp(0, 1) * 255.0 + 0.5).to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()

    def _track_subtitle_depth(self, norm, plist, frame_w, recs):
        """How far the lower part of the picture pops out (fraction of width) - for 3D subtitles."""
        pops = getattr(self, "_pops", None)
        if pops is None:
            return
        h, w = norm.shape[-2:]
        region = norm[:, :, int(h * 0.62):, int(w * 0.1):int(w * 0.9)].flatten(1)[:, ::5]
        near = torch.quantile(region.float(), 0.98, dim=1).cpu().numpy()
        for k, r in enumerate(recs):
            p = plist[k]
            d = (near[k] ** p["gamma"]) if p["gamma"] else near[k]
            px = p["budget_px"] * (d - p["convergence"])
            px = min(px, p["pop_px"]) if p["pop_px"] else px
            pops[r["idx"]] = max(0.0, float(px)) / max(frame_w, 1)

    def _tensorrt(self, est, info, profile):
        """Swap PyTorch depth models for verified TensorRT engines (NVIDIA, when enabled)."""
        from . import trt
        if not trt.ENABLED or self.hw.backend != "cuda":
            return est
        t, b, l, r = profile.crop
        h, w = info.height - t - b, info.width - l - r
        mb = max(1, self.s.batch_size)
        if isinstance(est, BlendEstimator):
            est.members = [(trt.wrap_depth(getattr(e, 'est', e), h, w, mb, self.log), wt) for e, wt in est.members]
            est.ref = est.members[0][0]
            return est
        return trt.wrap_depth(est, h, w, mb, self.log)

    def _depth_filters(self, norm, frames, scenes):
        """Advanced depth filters: edge-aware snapping, relief boost, temporal smoothing."""
        s = self.s
        if getattr(s, "d_guided", 0) > 0:
            norm = guided_filter(norm, frames, radius=4, eps=1e-3, amount=s.d_guided)
        if getattr(s, "d_detail", 0) > 0:
            norm = detail_boost(norm, amount=s.d_detail)
        a = float(getattr(s, "d_temporal", 0))
        if a > 0:
            a = min(a, 0.9)
            gray = F.interpolate(frames.float().mean(dim=1, keepdim=True), size=norm.shape[-2:], mode="area")
            out = []
            for k in range(norm.shape[0]):
                cur = norm[k:k + 1]
                prev = getattr(self, "_ema", None)
                frame = gray[k:k + 1]
                if (prev is not None and prev[0] == scenes[k] and prev[1].shape == cur.shape
                        and prev[2].shape == frame.shape):
                    change = F.max_pool2d((frame - prev[2]).abs(), 5, stride=1, padding=2)
                    weight = a * torch.exp(-((change / 0.035) ** 2))
                    cur = prev[1] * weight + cur * (1 - weight)
                self._ema = (scenes[k], cur, frame)
                out.append(cur)
            norm = torch.cat(out)
        return norm

    def process_segment(self, info, est, profile, start, count, out_path, encoder, bitrate,
                        done_before, total, t0):
        out_w, out_h = layout_size(self.s.output_format, info.width, info.height)
        writer = fio.FrameWriter(out_path, out_w, out_h, info.fps_str, encoder, bitrate)
        reader = fio.FrameReader(info, start, count, pre=self._cfix(info.path) or None)
        bs = max(1, self.s.batch_size)
        temporal = bool(getattr(est, "temporal", False))
        # a temporal model works on windows of consecutive frames -> read bigger batches for it
        read_bs = max(bs, getattr(est, "preferred_batch", bs)) if temporal else bs
        if temporal and hasattr(est, "reset"):
            est.reset()
        self._ema = None
        self._pops = {}
        self._seg_start = start
        if self.studio is not None:
            self.studio.reset(start)

        read_q = queue.Queue(maxsize=3)
        write_q = queue.Queue(maxsize=4)
        errors = []

        def read_worker():
            try:
                while not self.stop.is_set():
                    b = reader.read(read_bs)
                    read_q.put(b)
                    if b is None:
                        break
            except Exception as e:  # noqa
                errors.append(e)
                read_q.put(None)

        def write_worker():
            try:
                while True:
                    item = write_q.get()
                    if item is None:
                        break
                    writer.write(item)
            except Exception as e:  # noqa
                errors.append(e)

        rt = threading.Thread(target=read_worker, daemon=True)
        wt = threading.Thread(target=write_worker, daemon=True)
        rt.start()
        wt.start()

        detector = SceneCutDetector(self.scene_sens)
        live = LiveFeed(self.progress)
        gate = acc.FrameGate(self.s.speed)
        last = None   # (depth, stats) of the last AI keyframe
        all_stats, scene_ids = [], []
        pending = deque()
        scene = 0
        seen = written = 0
        eof = False
        try:
            while True:
                if self.stop.is_set():
                    raise Cancelled()
                if errors:
                    raise errors[0]
                if not eof:
                    try:
                        batch = read_q.get(timeout=0.5)
                    except queue.Empty:
                        continue
                    if batch is None:
                        eof = True
                    else:
                        xu = _to_u8(batch, self.device, profile.crop)
                        x = xu.float().div_(255.0)
                        small = acc.small_batch(x)            # one GPU->CPU copy for the whole batch
                        cuts = [detector.is_cut_small(small[k]) for k in range(x.shape[0])]
                        if temporal:      # temporal model: every frame, in order, cut-aware
                            dec = [acc.COMPUTE] * x.shape[0]
                        else:
                            dec = [gate.decide(acc.gray_np(small[k]), cuts[k]) for k in range(x.shape[0])]
                        if last is None:
                            dec[0] = acc.COMPUTE
                        keys = [k for k, d in enumerate(dec) if d == acc.COMPUTE]
                        if temporal:
                            cut_flags = list(cuts)
                            if seen == 0:
                                cut_flags[0] = True
                            dk = est(x, cuts=cut_flags)
                        else:
                            if keys and getattr(est, "fast", False):  # ⚡ Fast depth decides its own key frames
                                dk = est(x[keys], cuts=[bool(cuts[k]) or (seen == 0 and k == 0) for k in keys])
                            else:
                                dk = est(x[keys]) if keys else None      # depth AI only on keyframes
                        ks = frame_stats_batch(dk) if keys else []
                        for k in range(x.shape[0]):
                            if cuts[k]:
                                scene += 1
                            if dec[k] == acc.COMPUTE:
                                j = keys.index(k)
                                last = (dk[j], ks[j])
                            all_stats.append(last[1])
                            scene_ids.append(scene)
                            pending.append(dict(idx=seen, frame=xu[k], depth=last[0]))
                            seen += 1
                # render frames whose look-ahead window is complete
                ready = []
                while pending and (eof or pending[0]["idx"] + self.window < seen) and len(ready) < bs:
                    ready.append(pending.popleft())
                if ready:
                    out = self._render_batch(ready, all_stats, scene_ids, profile, out_w, out_h, info)
                    live(lambda: tensor_to_np(ready[0]["frame"]), lambda: out[0],
                         frame=start + ready[0]["idx"])
                    while True:   # don't hang if the encoder thread died
                        try:
                            write_q.put(out, timeout=1)
                            break
                        except queue.Full:
                            if errors or self.stop.is_set():
                                raise errors[0] if errors else Cancelled()
                    written += len(ready)
                    elapsed = time.time() - t0
                    fps = (done_before + written - self._resume_offset) / max(elapsed, 1e-3)
                    remain = (total - done_before - written) / max(fps, 1e-3)
                    self.progress(stage="Converting", fraction=(done_before + written) / max(total, 1),
                                  fps=fps, eta=remain, frame=done_before + written, total=total)
                if eof and not pending:
                    break
            write_q.put(None)
            wt.join()
            if errors:
                raise errors[0]
            writer.close()
            if self.studio is not None and self.studio.block_report(start):
                self.log(self.studio.block_report(start))
            if self._pops:          # subtitle depth for this block (kept for resume)
                arr = np.array([self._pops.get(i, np.nan) for i in range(written)], np.float32)
                np.save(out_path + ".pop.npy", arr)
            if gate.report():
                self.log(gate.report())
            if getattr(est, "fast", False) and est.report():
                self.log(est.report())
        except BaseException:
            writer.abort()
            raise
        finally:
            reader.close()
            try:
                write_q.put_nowait(None)
            except queue.Full:
                pass
        return written

    # ------------------------------------------------------------ main entry
    def convert(self, input_path, output_path):
        from .automatic_settings import prepare
        self.s = prepare(self.s, "3d", input_path, self.log, self.progress, self.stop)
        if self.s.automatic_settings:
            self.preset = PRESETS[self.s.preset]
            self.manual_conv = None
            self.window = WINDOW_RADIUS
            self.edge, self.smooth, self.scene_sens = 2, 2, 1.0
        s = self.s
        info = fio.probe(input_path)
        self.log(f"Input: {os.path.basename(input_path)}  {info.width}x{info.height} "
                 f"@ {float(info.fps):.3f} fps, {info.frames} frames"
                 + ("  (HDR -> SDR tone-mapping)" if info.hdr else ""))
        if s.manual:
            self.log(f"Manual 3D: depth {s.m_depth_pct}% | screen plane {s.m_convergence} | "
                     f"pop-out {s.m_popout_pct}% | background {s.m_background_pct}% | gamma {s.m_gamma}")
        self.log(f"Hardware: {self.hw.describe()} | batch {s.batch_size} | "
                 f"{s.model} @ {s.depth_resolution}px")
        est = get_estimator(s, self.hw, self.log)
        profile = self.analyse(info, est)
        est = self._tensorrt(est, info, profile)
        self._autotune(est, profile)
        if getattr(s, "fast_depth", False):        # ⚡ slow depth models only on key frames
            from .depth import make_fast
            est = make_fast(est, self.hw.device, fp16=self.hw.fp16, input_height=s.depth_resolution,
                            backend=self.hw.backend, log=self.log)

        from . import learn3d, studio3d
        hcls = learn3d.size_class(info.height)
        self._learn_studio = f"{self.preset.key}|{hcls}"
        self.studio = studio3d.make(s, self.preset.key, self.device, self.log,
                                    flat=s.output_format in FLAT_FORMATS or s.output_format in MULTIVIEW,
                                    learn_key=self._learn_studio, gpu=self.hw.name)
        blend = "+".join(f"{n}:{float(w):g}" for n, w in s.blend) if s.blend else ""
        self._speed_key = (f"{self.hw.name}|{s.model}|{blend}|{s.depth_resolution}|{s.speed}|"
                           f"studio{int(self.studio is not None)}|fast{int(bool(getattr(s, 'fast_depth', False)))}|"
                           f"{hcls}")
        fps0, nseen = learn3d.speed_get(self._speed_key)
        if fps0:
            self.log(f"📚 Expected time ≈ {learn3d.fmt_time(info.frames / fps0)} ({fps0:.1f} frames/s measured on "
                     f"{nseen} earlier movie(s) with these settings on this PC)")
        self._run_frames, self._run_time = 0, 0.0
        out_w, out_h = layout_size(s.output_format, info.width, info.height)
        encoder = fio.pick_encoder(s.encoder, max(out_w, out_h), self.hw.encoders)
        bitrate, audio_mode = fio.plan_size(info, s.target_size_gb, MIN_SIZE_GB, MAX_SIZE_GB)
        self.log(f"Preset: {self.preset.name} | encoder: {encoder} | "
                 f"{FORMATS.get(s.output_format, FORMATS['full_sbs'])[0]} {out_w}x{out_h} | "
                 f"target {min(max(s.target_size_gb, MIN_SIZE_GB), MAX_SIZE_GB):.1f} GB "
                 f"({bitrate / 1e6:.1f} Mbps video"
                 + (", audio re-encoded to fit" if audio_mode == "compress" else "") + ")")

        # Only the same source and render configuration may share resumable blocks.
        parts_dir = _resume_parts_dir(input_path, output_path, s, profile, self.hw, encoder, bitrate, self.studio)
        os.makedirs(parts_dir, exist_ok=True)
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        seg_frames = max(1, int(round(s.segment_seconds * float(info.fps))))
        segments = [(st, min(seg_frames, info.frames - st)) for st in range(0, info.frames, seg_frames)]
        files = []
        done = 0
        t0 = time.time()
        self._resume_offset = 0
        for k, (st, cnt) in enumerate(segments):
            part = os.path.join(parts_dir, f"part_{k:04d}.mp4")
            marker = part + ".done"
            files.append(part)
            if os.path.exists(marker) and os.path.exists(part):
                done += cnt
                self._resume_offset = done
                t0 = time.time()
                continue
            # the last segment reads to the end so no frame is lost if the count is off
            n = None if k == len(segments) - 1 else cnt
            t_seg = time.time()
            while True:
                try:
                    wrote = self.process_segment(info, est, profile, st, n, part, encoder, bitrate,
                                                 done, info.frames, t0)
                    break
                except Exception as e:
                    if not _is_oom(e) or s.batch_size <= 1:
                        raise
                    s.batch_size = max(1, s.batch_size // 2)
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    self.log(f"GPU memory full - retrying with batch size {s.batch_size}")
                    self._learn_batch(s.batch_size)
            if self.studio is not None and self.studio.wants_redo(st):   # 🎬 polish: convert the block again
                self.log(f"🎬 Studio 3D: block {k + 1} of {len(segments)} needed corrections - converting it "
                         "once more with what was learned (cleaner edges)")
                while True:
                    try:
                        wrote = self.process_segment(info, est, profile, st, n, part, encoder, bitrate,
                                                     done, info.frames, t0)
                        break
                    except Exception as e:
                        if not _is_oom(e) or s.batch_size <= 1:
                            raise
                        s.batch_size = max(1, s.batch_size // 2)
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                        self.log(f"GPU memory full - retrying with batch size {s.batch_size}")
                        self._learn_batch(s.batch_size)
            open(marker, "w").close()
            self._run_frames += wrote
            self._run_time += time.time() - t_seg
            done += wrote
        if self.studio is not None:
            self.log(self.studio.report())
            self.studio.close()
        self._learn_finish()
        self.log("Muxing audio, subtitles and chapters...")
        self.progress(stage="Finishing", fraction=1.0)
        fio.mux_final(files, info, output_path, s.container, os.path.join(parts_dir, "list.txt"),
                      audio_mode, stereo=False if (s.output_format in FLAT_FORMATS or s.output_format in MULTIVIEW) else
                      "top_bottom" if FORMATS.get(s.output_format, FORMATS["full_sbs"])[2] else "left_right")
        self._enforce_size(output_path, info, encoder, bitrate)
        if s.subs_3d and info.has_subs and s.container == "mkv" and s.output_format not in FLAT_FORMATS \
                and s.output_format not in MULTIVIEW:
            try:
                from .subs3d import add_3d_subs
                pops = []
                for f in files:
                    pp = f + ".pop.npy"
                    pops.append(np.load(pp) if os.path.exists(pp) else np.zeros(0, np.float32))
                pop = np.concatenate(pops) if pops else None
                fmt = FORMATS.get(s.output_format, FORMATS["full_sbs"])
                add_3d_subs(output_path, input_path, pop, float(info.fps), out_w, out_h, ou=fmt[2],
                            half=not fmt[3], swap=s.swap_eyes, work=os.path.join(parts_dir, "subs"),
                            log=self.log)
            except Exception as e:      # noqa
                self.log(f"3D subtitles skipped ({type(e).__name__}: {e})")
        if not s.keep_temp:            # 🧹 the movie is finished: its 3D blocks and depth data are not needed
            from .diskspace import remove_job_files
            remove_job_files(parts_dir, log=self.log)
        else:
            self.log(f"Working files kept (Keep temp files is on): {parts_dir}")
        self._quality_check(output_path)
        self._repair_3d(input_path, output_path)
        self.log(f"Done: {output_path} ({os.path.getsize(output_path) / 1024 ** 3:.2f} GB)")
        return output_path

    def _repair_3d(self, input_path, path):
        """🔧 Check the finished 3D movie densely and repair the shots with a problem (repair3d.py) - before it is
        handed over. Never fails the movie: anything wrong -> it stays as it was converted."""
        s = self.s
        from .config import MULTIVIEW
        if getattr(self, "_repair_clip", False) or not getattr(s, "repair_3d", True) \
                or s.output_format in FLAT_FORMATS or s.output_format in MULTIVIEW:
            return
        try:
            from . import repair3d
            try:                                       # ⏱ how long this PC took per second of film (the estimate)
                fps = float(fio.probe(input_path).fps or 24.0)
                s._speed = self._run_time / max(self._run_frames / fps, 1.0) if self._run_frames else None
            except Exception:       # noqa
                s._speed = None
            repair3d.repair(input_path, path, s, log=self.log, progress=self.progress, stop=self.stop,
                            review=getattr(self, "review_3d", None))
        except InterruptedError:
            self.log("🔧 3D repair stopped - the movie stays as it was converted.")
        except Exception as e:      # noqa
            self.log(f"🔧 3D repair skipped ({type(e).__name__}: {str(e)[:200]}) - the movie stays as it was "
                     "converted.")

    def _quality_check(self, path):
        """🩺 stereo QC of the finished file; too strong -> the 📚 memory starts this setting gentler next time."""
        s = self.s
        if getattr(self, "_repair_clip", False):
            return
        if s.output_format in FLAT_FORMATS or not getattr(s, "qc_3d", True):
            return
        try:
            from . import learn3d, stereo_qc
            from .config import MULTIVIEW
            if s.output_format in MULTIVIEW:
                return
            self.progress(stage="3D quality check", fraction=1.0)
            res = stereo_qc.check(path, s.output_format, self.log)
            if res and res.get("measured") and getattr(self, "_learn_studio", None):
                n = res["measured"]
                strong = sum(("pop" in r["problems"]) + ("deep" in r["problems"])
                             for r in res["moments"] if r["score"] is not None) / n
                if strong >= 0.15:
                    learn3d.studio_nudge(self._learn_studio, 0.95)
                    self.log("📚 next movie with this 3D setting starts 5% gentler (this one was strong in places)")
        except Exception as e:      # noqa  the check must never fail a finished movie
            self.log(f"🩺 3D check skipped ({type(e).__name__}: {e})")

    def _learn_finish(self):
        """📚 keep what this movie taught for the next ones (speed, Studio 3D corrections, wasted work)."""
        if getattr(self, "_repair_clip", False):
            return                                     # (a repaired shot is not a movie)
        from . import learn3d
        try:
            if self._run_frames >= 200 and self._run_time > 0:
                learn3d.speed_put(self._speed_key, self._run_frames / self._run_time)
            st = self.studio
            if st is not None and st.totals["frames"] >= 100:
                lr = st.learned()
                learn3d.studio_put(self._learn_studio, lr["scale"], lr["alpha"], lr["guided"])
                if lr["seg"] is not None:
                    learn3d.seg_put(self.hw.name, lr["seg"])
                learn3d.steps_put(self.hw.name, {"studio_ms": lr["studio_ms"], "seg_ms": lr["seg_ms"]})
            learn3d.movie_done()
            self.log(f"📚 Learned from this movie for the next ones ({learn3d.movies()} movie(s) so far)")
        except Exception as e:      # noqa  learning must never fail a finished movie
            self.log(f"📚 learning skipped ({type(e).__name__}: {e})")

    def _enforce_size(self, path, info, encoder, bitrate):
        """Guarantee the 1.5-15 GB window: recompress the video once if the encoder missed it."""
        lo, hi = MIN_SIZE_GB * 1024 ** 3, MAX_SIZE_GB * 1024 ** 3
        for _ in range(2):
            size = os.path.getsize(path)
            if lo <= size <= hi:
                return
            target = min(max(self.s.target_size_gb, MIN_SIZE_GB), MAX_SIZE_GB) * 1024 ** 3
            other = max(size - bitrate * info.duration / 8, 0)       # audio + subs + overhead
            needed = (target - other) * 8 / max(info.duration, 1)
            if needed > fio.MAX_VIDEO_BITRATE and size < lo:
                self.log("Movie is too short to reach 1.5 GB at a sensible bitrate - kept at max quality.")
                return
            bitrate = max(needed, 500_000)
            self.log(f"File is {size / 1024 ** 3:.2f} GB - recompressing to fit {MIN_SIZE_GB:.1f}-{MAX_SIZE_GB:.0f} GB "
                     f"({bitrate / 1e6:.1f} Mbps)...")
            self.progress(stage="Recompressing to size", fraction=1.0)
            fio.recompress_to_size(path, info, encoder, bitrate,
                                   os.path.splitext(path)[0] + ".resize" + os.path.splitext(path)[1])

    # ------------------------------------------------------------ preview
    def _cfix(self, path):
        """🎨 auto colour correction chain for this movie ('' = off)."""
        from .colorfix import filter_for
        if getattr(self, "_cfix_cache", (None,))[0] != path:
            self._cfix_cache = (path, filter_for(path, getattr(self.s, "color_fix", "Off"), self.log))
        return self._cfix_cache[1]

    def preview(self, input_path, seconds):
        """Returns (sbs_rgb, anaglyph_rgb) uint8 numpy images for one frame."""
        info = fio.probe(input_path)
        est = get_estimator(self.s, self.hw, self.log)
        frame = fio.read_frame_at(info, seconds, pre=self._cfix(input_path) or None)
        if frame is None:
            raise RuntimeError("Could not read a frame at that time")
        crop = detect_letterbox([frame])
        profile_stats = []
        x = _to_tensor(frame[None], self.device, crop)
        d = est(x)
        st = frame_stats(d[0])
        profile_stats.append(st)
        profile = MovieProfile(profile_stats, crop)
        out_w, out_h = layout_size(self.s.output_format, info.width, info.height)
        from . import studio3d
        self.studio = studio3d.make(self.s, self.preset.key, self.device, lambda m: None,
                                    flat=self.s.output_format in FLAT_FORMATS)
        try:
            sbs = self._render_batch([dict(idx=0, frame=x[0], depth=d[0])], [st], [0], profile,
                                     out_w, out_h, info)[0]
        finally:
            if self.studio is not None:
                self.studio.close()
            self.studio = None
        if self.s.output_format in FLAT_FORMATS or self.s.output_format in MULTIVIEW:   # no eye pair to split
            return sbs, sbs
        if FORMATS.get(self.s.output_format, FORMATS["full_sbs"])[2]:   # over-under
            half = sbs.shape[0] // 2
            l, r = sbs[:half], sbs[half:2 * half]
        else:
            half = sbs.shape[1] // 2
            l, r = sbs[:, :half], sbs[:, half:2 * half]
        ana = np.stack([l[..., 0], r[..., 1], r[..., 2]], axis=-1)
        return sbs, ana
