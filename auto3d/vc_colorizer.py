# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""Headless adapter: lets All-in-One (and the queue) colorize with the AI Video Colorizer in video_colorizer\\.

Same shape as a pipeline engine: settings object + Colorizer(settings, log, progress, stop_event).convert(src, out).
The colours are plausible estimates, not the film's real original colours."""
import os
import sys
import threading
import time
from dataclasses import asdict, dataclass

VC_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "video_colorizer")
ENGINES = ("DDColor Tiny", "DDColor Large", "DDColor Artistic", "Github AI Colorize")


class Cancelled(Exception):
    pass


@dataclass
class ColorSettings:
    automatic_settings: bool = False
    engine: int = 0                    # 0 Tiny | 1 Large | 2 Artistic | 3 Github AI Colorize
    style: int = 0                     # 0 = Realistic (see the colorizer's style list)
    quality_mode: str = "Balanced"     # Fast | Balanced | Quality
    codec: str = "H.264"
    output_format: str = "mkv"
    target_size_gb: float = 0.0
    bitrate_override: int = 0
    hdr: int = 0
    then_3d: bool = False
    force_gray: bool = False
    ref_video: str = ""
    low_light_enabled: bool = True
    warm_cast_reduction: float = 0.4
    chroma_gain: float = 0.9
    brightness: int = 10
    garment_model_paths: dict = None
    scene_plan: dict = None
    auto_review: bool = False
    repair_incomplete: bool = False
    repair_model_paths: dict = None
    next_process: str = "Completion confirmation"

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        return cls(**{k: v for k, v in (d or {}).items() if k in cls.__dataclass_fields__})


def _load():
    if VC_DIR not in sys.path:
        sys.path.append(VC_DIR)
    from engine import VideoColorizer
    from hardware import data_dirs, scan_hardware
    return VideoColorizer, scan_hardware, data_dirs


def is_black_and_white(path, samples=8):
    """True when sampled frames have (almost) no colour."""
    import cv2
    import numpy as np
    cap = cv2.VideoCapture(path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    sat = []
    for i in range(samples):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(total * (i + 0.5) / samples))
        ok, f = cap.read()
        if ok:
            f = f.astype(np.int16)
            sat.append(float((f.max(2) - f.min(2)).mean()))
    cap.release()
    return bool(sat) and float(np.median(sat)) < 6.0


class Colorizer:
    def __init__(self, settings, log=print, progress=None, stop_event=None):
        self.s, self.log = settings, log
        self.progress = progress or (lambda **k: None)
        self.stop = stop_event or threading.Event()
        self.engine = None
        self.saved_outputs = ()

    def _engine(self):
        if self.engine is None:
            VideoColorizer, scan_hardware, data_dirs = _load()
            from learning_backup import backup_directory
            _, learned = data_dirs()
            os.makedirs(learned, exist_ok=True)
            self.engine = VideoColorizer(
                learned, scan_hardware(), network_allowed=lambda: False,
                recovery_backup_dir=os.path.join(backup_directory(), "Recovery"))
            self.engine.set_low_light_enabled(self.s.low_light_enabled)
            self.engine.warm_cast_reduction = self.s.warm_cast_reduction
            self.engine.chroma_gain = self.s.chroma_gain
            self.engine.brightness = self.s.brightness
        return self.engine

    def _watch(self, eng, done):
        while not done.wait(0.5):
            if self.stop.is_set():
                eng.cancel()
                return

    def convert(self, input_path, output_path):
        from .automatic_settings import prepare
        self.s = prepare(self.s, "color", input_path, self.log, self.progress, self.stop)
        eng = self._engine()
        from engine import colorized_output_paths
        output_path, _ = colorized_output_paths(output_path)
        s = self.s
        rt = eng.neural_runtime_for_model(s.engine)
        if not rt.verify():
            raise RuntimeError(f"{ENGINES[s.engine]} is not installed - run the model installer "
                               "(installer\\download_models.bat) and try again.")
        done = threading.Event()
        threading.Thread(target=self._watch, args=(eng, done), daemon=True).start()
        result = {}
        stage = {"name": "Colorizing", "started": None}

        def prog(n, total):
            frac = n / max(total, 1)
            data = dict(stage=stage["name"], fraction=frac)
            from color_review import repair_stage_details
            details = repair_stage_details(stage["name"], automatic=False)
            if details:
                data.update(activity=details[0], next_stage=details[1])
                if stage["name"] == "Color stabilization complete":
                    data["next_stage"] = s.next_process
            elif stage["name"] == "Processing video frames":
                data["next_stage"] = "Save colorized video"
            if stage["started"] is not None and n > 0:
                fps = n / max(time.monotonic() - stage["started"], 1e-6)
                data.update(fps=fps, frame=n, total=total,
                            eta=max(0, total - n) / fps)
            self.progress(**data)

        try:
            def phase(name):
                stage["name"] = name
                measured = (name == "Processing video frames" or
                            name.startswith(("Reviewing colors", "Fixing colors", "Verifying repaired video")))
                stage["started"] = time.monotonic() if measured else None
                self.log(f"Colorize: {name}")
                prog(0, 0)
            eng.cancelled = False
            plan_source = s.ref_video if s.scene_plan and s.ref_video else input_path
            fps, total, scenes = eng.detect_scenes(plan_source, phase_cb=phase, progress_cb=prog)
            eng.scenes = scenes
            if not scenes:
                raise RuntimeError("No scenes were detected.")
            scene_plan = s.scene_plan
            if scene_plan is None:
                scene_plan = eng.automatic_scene_plan(plan_source, fps, total,
                                                      phase_cb=phase, progress_cb=prog)
            phase("Analyzing scene objects")
            eng.analyze_scene_objects(scenes, progress_cb=prog)
            eng.choose_preview_frame(input_path, total, scenes)
            size_gb = float(s.target_size_gb or 4)
            eng.process_video(input_path, output_path, s.style, s.codec, size_gb, prog,
                              lambda p, err=None: result.update(path=p, error=err),
                              quality_mode=s.quality_mode, phase_cb=phase, model_index=s.engine,
                              scene_plan=scene_plan,
                              scene_plan_source=plan_source, auto_review=False,
                              repair_incomplete=False)
        finally:
            done.set()
        if self.stop.is_set() or getattr(eng, "cancelled", False):
            raise Cancelled("stopped")
        if result.get("error") or not result.get("path"):
            raise RuntimeError(result.get("error") or "Colorizing failed.")
        self.saved_outputs = tuple(eng.last_diagnostics["saved_outputs"])
        for path in self.saved_outputs:
            self.log("Saved colorized output: " + path)
        self.progress(stage="Colorization and inline cleanup complete",
                      fraction=1.0, activity="The colorized result and its report are saved.",
                      next_stage=s.next_process)
        return result["path"]

    def colorize_rgb(self, rgb):
        """Colour one RGB uint8 picture (used for the All-in-One preview)."""
        out = self._preview_frame(rgb[:, :, ::-1].copy())
        return out[:, :, ::-1].copy()

    def _preview_frame(self, frame):
        eng = self._engine()
        color = eng.colorize_neural_frame(frame, self.s.engine)
        return eng.apply_finishing(eng.apply_style(color, self.s.style))

    def preview(self, input_path, seconds):
        """Before / after of one frame (RGB uint8 arrays)."""
        import cv2
        cap = cv2.VideoCapture(input_path)
        cap.set(cv2.CAP_PROP_POS_MSEC, float(seconds) * 1000)
        ok, frame = cap.read()
        cap.release()
        if not ok:
            raise RuntimeError("Could not read a frame for the preview.")
        after = self._preview_frame(frame)
        after = after[:, :, ::-1] if after.ndim == 3 else after
        return frame[:, :, ::-1].copy(), after.copy()
