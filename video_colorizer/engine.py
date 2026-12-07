import cv2
import numpy as np
import os
import json
import queue
import threading
import subprocess
import shutil
import time
import hashlib
import logging
import math
import random
import tempfile
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass
from functools import lru_cache
from color_learning import ColorPriorStore
from color_utils import lab_to_bgr_preserving_luminance, reduce_warm_cast_cuda
from model_runtime import ModelRuntime
from object_recognition import DEFAULT_PALETTES, ObjectRecognizer
from video_work import VideoWork, cleanup_stale
from colorizer_diagnostics import error_message

logger = logging.getLogger(__name__)


def fixed_colorized_path(path):
    base, extension = os.path.splitext(path)
    return base + "_fixed" + extension


def colorized_output_paths(path):
    """Choose a non-overwriting final colorized name: the title, then the Colorize step letter ('Movie C.mp4')."""
    base, extension = os.path.splitext(path)
    for suffix in ("_colorized", " (colorized)", " colorized", " C"):
        if base.lower().endswith(suffix.lower()):
            base = base[:-len(suffix)]
            break
    number = 1
    while True:
        stem = base if number == 1 else base + "_" + str(number)
        colorized = stem + " C" + extension
        fixed = fixed_colorized_path(colorized)
        if not os.path.lexists(colorized) and not os.path.lexists(fixed):
            return colorized, fixed
        number += 1


@dataclass
class Scene:
    index: int
    start_frame: int
    end_frame: int
    representative: np.ndarray


class ColorDictionary:
    def __init__(self, learned_dir):
        self.path = os.path.join(learned_dir, "color_dictionary.json")
        self.data = {
            "sky": [78, 156, 218], "grass": [78, 145, 74],
            "skin": [215, 169, 135], "red_clothing": [190, 55, 55],
            "blue_clothing": [68, 105, 175], "wood": [150, 98, 55],
            "road": [105, 105, 100], "vehicle": [105, 115, 125],
            "water": [55, 125, 170], "snow": [225, 228, 230],
            "person": [180, 150, 125], "building": [155, 145, 130],
        }
        if os.path.isfile(self.path):
            try:
                with open(self.path, "r", encoding="utf-8") as f:
                    self.data.update(json.load(f))
            except Exception:
                pass

    def save(self):
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(self.data, f, indent=2)

    def learn(self, label, rgb):
        rgb = [int(v) for v in rgb]
        old = np.array(self.data.get(label, rgb), dtype=np.float32)
        new = np.clip(old * 0.90 + np.array(rgb, dtype=np.float32) * 0.10, 0, 255)
        self.data[label] = new.astype(int).tolist()
        self.save()


class LearningEngine:
    """Small persistent, local temporal/adaptive color learner."""

    def __init__(self, learned_dir):
        self.learned_dir = learned_dir
        self.dictionary = ColorDictionary(learned_dir)
        self.stats_path = os.path.join(learned_dir, "learning_stats.json")
        self.stats = {"frames_learned": 0, "scenes_learned": 0, "improvements": 0}
        if os.path.isfile(self.stats_path):
            try:
                with open(self.stats_path, "r", encoding="utf-8") as f:
                    self.stats.update(json.load(f))
            except Exception:
                pass

    def observe(self, frame_gray, frame_color):
        if frame_gray is None or frame_color is None:
            return
        gray = cv2.resize(frame_gray, (160, 90), interpolation=cv2.INTER_AREA)
        color = cv2.resize(frame_color, (160, 90), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(color, cv2.COLOR_BGR2HSV)
        masks = {
            "sky": gray < 5,
            "grass": ((hsv[:, :, 0] > 35) & (hsv[:, :, 0] < 85)).astype(bool),
        }
        for label, mask in masks.items():
            if mask.any():
                selected = color[mask]
                rgb = cv2.cvtColor(selected.reshape(-1, 1, 3), cv2.COLOR_BGR2RGB).mean(axis=0).reshape(-1)
                self.dictionary.learn(label, rgb)
        self.stats["frames_learned"] += 1
        self.save()

    def save(self):
        os.makedirs(self.learned_dir, exist_ok=True)
        with open(self.stats_path, "w", encoding="utf-8") as f:
            json.dump(self.stats, f, indent=2)

class VideoColorizer:
    MAX_CPU_CORES = 12
    CHUNK_SIZE = 120
    MIN_CHUNK_SIZE = 30
    TEMPORAL_FLOW_MAX_SIDE = 320
    MAX_SCENE_CACHE_BYTES = 64 * 1024 * 1024
    SCENE_CACHE_VERSION = 2

    DDCOLOR_TINY_MODEL_INDEX = 0
    DDCOLOR_LARGE_MODEL_INDEX = 1
    REOLDIFY_DDCOLOR_MODEL_INDEX = 2
    STABLE_COLOR_MODEL_INDEX = 3
    NEURAL_MODEL_INDICES = (
        DDCOLOR_TINY_MODEL_INDEX,
        DDCOLOR_LARGE_MODEL_INDEX,
        REOLDIFY_DDCOLOR_MODEL_INDEX,
        STABLE_COLOR_MODEL_INDEX,
    )
    MODEL_NAMES = (
        "DDColor-Tiny (neural model)",
        "DDColor-Large (neural model)",
        "ReOldify DDColor (Artistic checkpoint)",
        "Github AI Colorize (DDColor-Tiny + motion consistency)",
    )
    STYLE_DETAILS = [
        ("Natural", "Balanced color with restrained saturation"),
        ("Warm", "Warm midtones and highlights"),
        ("Cool", "Cool blue-cyan color balance"),
        ("Vivid", "Stronger overall color"),
        ("Soft Pastel", "Gentle saturation and lifted color"),
        ("Earthy", "Warm olive and natural earth tones"),
        ("Teal Shadows", "Cool shadows with neutral highlights"),
        ("Golden Highlights", "Warm golden highlights"),
        ("Rose Tint", "Subtle rose-magenta color bias"),
        ("Cinematic Teal & Amber", "Contrasting teal shadows and amber highlights"),
        ("Muted", "Lower saturation with a soft neutral bias"),
        ("High Contrast Color", "More saturation separation across tonal ranges"),
        ("Cool Silver", "Restrained cool-silver color"),
        ("Autumn", "Amber, rust and warm red tones"),
        ("Fresh Green", "A modest green-cyan color bias"),
        ("Deep Blue", "Deeper blue shadows and cool color"),
        ("Warm Sepia", "Soft sepia-brown color bias"),
        ("Bright Natural", "Lively natural color with warm highlights"),
        ("Soft Teal", "Gentle teal shadows and warm midtones"),
        ("Vibrant Warm", "Vivid warm color and bright highlights"),
    ]
    STYLES = [item[0] for item in STYLE_DETAILS]
    # Variations that brighten tones (gamma < 1); luminance is otherwise preserved.
    LIGHT_GAMMA = {2: 0.82, 4: 0.72, 8: 0.80, 10: 0.78, 12: 0.78, 14: 0.82, 17: 0.80, 18: 0.74}

    def __init__(self, learned_dir, profile=None, network_allowed=None, recovery_backup_dir=None):
        self.learner = LearningEngine(learned_dir)
        self.color_prior = ColorPriorStore(learned_dir, backup_dir=recovery_backup_dir)
        self.model_runtime = ModelRuntime(
            learned_dir, self.color_prior, network_allowed=network_allowed
        )
        self.large_model_runtime = ModelRuntime(
            learned_dir, self.color_prior, variant="large",
            network_allowed=network_allowed,
        )
        self.artistic_model_runtime = ModelRuntime(
            learned_dir, self.color_prior, variant="artistic",
            network_allowed=network_allowed,
        )
        self.object_recognizer = ObjectRecognizer(learned_dir)
        self.profile = profile or {}
        self.cancelled = False
        self.lock = threading.Lock()
        self.scenes = []
        self.all_scene_ranges = []
        self.scene_source_digest = None
        self.guided_corrections = {}
        self.object_guides = {}
        self.category_palettes = dict(DEFAULT_PALETTES)
        self.category_strength = 0.55
        self.chroma_gain = 0.9
        self.style_strength = 0.6
        self.warm_cast_reduction = 0.4
        self.brightness = 10
        self._preview_base = None
        self._preview_bases = {}
        self.last_diagnostics = {}
        self.cpu_thread_limit = max(1, min(self.MAX_CPU_CORES, os.cpu_count() or 1,
                                          int(self.profile.get("cpu_threads", self.MAX_CPU_CORES))))
        self.inference_threads = min(4, max(1, self.cpu_thread_limit - 2))
        if self.model_runtime.device == "cuda":
            self.inference_threads = 1
        self.opencv_threads = (
            min(4, max(1, self.cpu_thread_limit - self.inference_threads - 1))
            if self.model_runtime.device == "cuda" else 1
        )
        self.encoder_threads = max(
            1, self.cpu_thread_limit - self.inference_threads - self.opencv_threads
        )
        self.encoder_cache = {}
        self.scene_cache_path = os.path.join(learned_dir, "scene_analysis_cache.npz")
        self.performance_profile_path = os.path.join(learned_dir, "performance_profile.json")
        self.last_calibration_warning = ""
        # Reserve CPU capacity for inference and FFmpeg within the thread budget.
        cv2.setNumThreads(self.opencv_threads)
        try:
            import torch
            torch.set_num_threads(self.inference_threads)
            try:
                torch.set_num_interop_threads(1)
            except RuntimeError:
                pass
        except ImportError:
            pass

    def cancel(self):
        self.cancelled = True

    def neural_runtime_for_model(self, model_index):
        if model_index in (self.DDCOLOR_TINY_MODEL_INDEX, self.STABLE_COLOR_MODEL_INDEX):
            return self.model_runtime
        if model_index == self.DDCOLOR_LARGE_MODEL_INDEX:
            return self.large_model_runtime
        if model_index == self.REOLDIFY_DDCOLOR_MODEL_INDEX:
            return self.artistic_model_runtime
        raise ValueError("Choose a supported colorizer engine.")

    def colorize_neural_frame(self, frame, model_index):
        runtime = self.neural_runtime_for_model(model_index)
        for other_runtime in (
            self.model_runtime,
            self.large_model_runtime,
            self.artistic_model_runtime,
        ):
            if other_runtime is not runtime and other_runtime.model is not None:
                other_runtime.unload()
        return runtime.colorize_frame(frame)

    def set_low_light_enabled(self, enabled):
        for runtime in (self.model_runtime, self.large_model_runtime, self.artistic_model_runtime):
            runtime.low_light_enabled = bool(enabled)

    @staticmethod
    def _open_capture(video_path):
        try:
            cap = cv2.VideoCapture(
                video_path,
                cv2.CAP_FFMPEG,
                [cv2.CAP_PROP_N_THREADS, 1],
            )
        except (TypeError, cv2.error):
            cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(video_path)
        try:
            cap.set(cv2.CAP_PROP_N_THREADS, 1)
        except (AttributeError, cv2.error):
            pass
        return cap

    def detect_scenes(self, video_path, max_scenes=120, phase_cb=None, progress_cb=None,
                      scene_count_cb=None):
        if phase_cb:
            phase_cb("Checking video for saved scenes")
        source_digest = self._file_sha256(
            video_path, progress_cb, lambda: self.cancelled
        )
        self.scene_source_digest = source_digest
        self.all_scene_ranges = []
        cached = self._load_scene_cache(source_digest, max_scenes)
        if cached is not None:
            return cached
        if phase_cb:
            phase_cb("Scanning video for scenes")
        cap = self._open_capture(video_path)
        if not cap.isOpened():
            raise RuntimeError("Could not open input video.")
        fps = cap.get(cv2.CAP_PROP_FPS) or 24
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        scenes = []
        scene_limit = max(120, max_scenes)
        scene_count = 0
        previous = None
        start = 0
        index = 0
        frame_no = 0
        threshold = 28.0
        if progress_cb:
            progress_cb(0, total)
        if scene_count_cb:
            scene_count_cb(0)
        last_report = time.monotonic()
        try:
            while True:
                if self.cancelled:
                    raise RuntimeError("Scene scanning cancelled.")
                ok, frame = cap.read()
                if not ok:
                    break
                small = cv2.resize(frame, (320, 180), interpolation=cv2.INTER_AREA)
                gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
                if previous is not None:
                    score = float(np.mean(cv2.absdiff(gray, previous)))
                    if score > threshold or frame_no - start >= max(45, int(fps * 8)):
                        scenes.append(Scene(index, start, frame_no - 1, None))
                        scene_count += 1
                        if scene_count_cb:
                            scene_count_cb(scene_count)
                        index += 1
                        start = frame_no
                previous = gray
                frame_no += 1
                now = time.monotonic()
                if progress_cb and now - last_report >= 0.25:
                    progress_cb(frame_no, total)
                    last_report = now
        finally:
            cap.release()
        total = frame_no
        if frame_no > start:
            scenes.append(Scene(index, start, frame_no - 1, None))
            scene_count += 1
            if scene_count_cb:
                scene_count_cb(scene_count)
        self.all_scene_ranges = list(scenes)
        if phase_cb:
            phase_cb("Preparing scene images")
        # Re-open and extract one representative frame from each scene.
        scenes = self._extract_representatives(
            video_path, scenes, fps, progress_cb, max_results=scene_limit
        )
        if not scenes:
            cap = self._open_capture(video_path)
            ok, frame = cap.read()
            cap.release()
            if ok:
                scenes = [Scene(
                    0, 0, max(0, total - 1), self._limit_scene_frame(frame)
                )]
        self._save_scene_cache(
            source_digest, fps, total, scenes[:120],
            scene_count=max(scene_count, len(scenes)),
            all_ranges=self.all_scene_ranges,
        )
        return fps, total, scenes[:max_scenes]

    def automatic_scene_plan(self, video_path, fps, total, phase_cb=None, progress_cb=None):
        """Apply higher-margin local scene estimates without downloading a classifier."""
        from scene_classifier import SceneClassifier
        from scene_plan import build
        directory = os.path.join(self.learner.learned_dir, "models", "siglip-scene")
        if not os.path.isdir(directory):
            if phase_cb:
                phase_cb("Automatic evening/night detection requires the optional scene classifier")
            return None
        if phase_cb:
            phase_cb("Detecting evening and night scenes locally")
        classifier = SceneClassifier(directory)
        capture = self._open_capture(video_path)
        choices = {}
        try:
            if not capture.isOpened():
                raise RuntimeError("Could not open video for automatic scene detection.")
            for number, scene in enumerate(self.all_scene_ranges, 1):
                if self.cancelled:
                    raise RuntimeError("Automatic scene detection cancelled.")
                capture.set(cv2.CAP_PROP_POS_FRAMES,
                            scene.start_frame + (scene.end_frame - scene.start_frame) // 2)
                ok, frame = capture.read()
                if not ok:
                    raise RuntimeError("Could not read scene %d for automatic detection." % (scene.index + 1))
                choices[scene.index] = classifier.classify(frame)
                if progress_cb:
                    progress_cb(number, len(self.all_scene_ranges))
        finally:
            capture.release()
        if self._file_sha256(video_path, cancel_check=lambda: self.cancelled) != self.scene_source_digest:
            raise RuntimeError("The video changed during automatic scene detection. Scan it again.")
        return build(self.scene_source_digest, fps, total, self.all_scene_ranges, choices)

    def analyze_scene_objects(self, scenes=None, progress_cb=None):
        """Create opt-in local-detector masks; uncertain or unavailable detections are skipped."""
        scenes = self.scenes if scenes is None else scenes
        guides = {}
        if progress_cb:
            progress_cb(0, len(scenes))
        for index, scene in enumerate(scenes):
            if self.cancelled:
                raise RuntimeError("Scene analysis cancelled.")
            detections = self.object_recognizer.recognize(scene.representative)
            grouped = {}
            for detection in detections:
                mask = self.object_recognizer.segment(scene.representative, detection)
                if mask is None:
                    continue
                category = detection["category"]
                if category not in grouped:
                    grouped[category] = {
                        "reference_gray": cv2.cvtColor(
                            scene.representative, cv2.COLOR_BGR2GRAY
                        ),
                        "mask": mask,
                        "category": category,
                        "confidence": float(detection.get("confidence", 0.0)),
                    }
                else:
                    grouped[category]["mask"] |= mask
                    grouped[category]["confidence"] = max(
                        grouped[category]["confidence"],
                        float(detection.get("confidence", 0.0)),
                    )
            scene_guides = list(grouped.values())
            for guide in scene_guides:
                guide["mask"] = cv2.erode(
                    guide["mask"].astype(np.uint8),
                    np.ones((3, 3), dtype=np.uint8),
                ).astype(bool)
            scene_guides.sort(
                key=lambda guide: (
                    guide["category"] == "Skin",
                    guide["confidence"],
                )
            )
            guides[scene.index] = scene_guides[:12]
            if progress_cb:
                progress_cb(index + 1, len(scenes))
        self.object_guides = guides
        return guides

    @staticmethod
    def choose_preview_scene(scenes, rng=None):
        candidates = []
        for scene in scenes:
            frame = scene.representative
            if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
                continue
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            mean = float(np.mean(gray))
            contrast = float(np.std(gray))
            sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            duration = scene.end_frame - scene.start_frame + 1
            score = min(contrast / 20.0, 3.0) + min(sharpness / 80.0, 3.0)
            candidates.append((scene, mean, contrast, sharpness, duration, score))
        if not candidates:
            raise RuntimeError("No readable scene image is available for preview.")
        suitable = [item for item in candidates
                    if 15 <= item[1] <= 240 and item[2] >= 12
                    and item[3] >= 25 and item[4] >= 3]
        if suitable:
            choices = suitable
        else:
            best = max(item[5] for item in candidates)
            choices = [item for item in candidates if item[5] >= best * 0.8]
        return (rng or random).choice(choices)[0]

    def choose_preview_frame(self, video_path, total_frames, scenes, rng=None):
        rng = rng or random
        if total_frames <= 0:
            return self.choose_preview_scene(scenes, rng)

        if total_frames >= 5:
            last_frame = total_frames - 1
            first = int(math.ceil(last_frame * 0.25))
            last = int(math.floor(last_frame * 0.75))
            stop = last + 1
        else:
            first, stop = 0, total_frames
        sample_count = min(12, stop - first)
        frame_numbers = sorted(rng.sample(range(first, stop), sample_count))
        capture = self._open_capture(video_path)
        if not capture.isOpened():
            capture.release()
            return self.choose_preview_scene(scenes, rng)

        candidates = []
        try:
            for frame_no in frame_numbers:
                if self.cancelled:
                    raise RuntimeError("Preview frame selection cancelled.")
                capture.set(cv2.CAP_PROP_POS_FRAMES, frame_no)
                ok, frame = capture.read()
                if not ok or frame is None or frame.size == 0:
                    continue
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                mean = float(np.mean(gray))
                contrast = float(np.std(gray))
                sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
                score = min(contrast / 20.0, 3.0) + min(sharpness / 80.0, 3.0)
                candidates.append((frame_no, frame, mean, contrast, sharpness, score))
        finally:
            capture.release()

        if not candidates:
            return self.choose_preview_scene(scenes, rng)
        suitable = [item for item in candidates
                    if 15 <= item[2] <= 240 and item[3] >= 12 and item[4] >= 25]
        if suitable:
            selected = rng.choice(suitable)
        else:
            best = max(item[5] for item in candidates)
            selected = rng.choice([item for item in candidates if item[5] >= best * 0.8])
        frame_no, frame = selected[0], selected[1]
        return Scene(
            -1, frame_no, frame_no, self._limit_scene_frame(frame)
        )

    @staticmethod
    def _file_sha256(path, progress_cb=None, cancel_check=None):
        digest = hashlib.sha256()
        total = os.path.getsize(path)
        processed = 0
        if progress_cb:
            progress_cb(0, total)
        with open(path, "rb") as source:
            for block in iter(lambda: source.read(8 * 1024 * 1024), b""):
                if cancel_check and cancel_check():
                    raise RuntimeError("Video check cancelled.")
                digest.update(block)
                processed += len(block)
                if progress_cb:
                    progress_cb(processed, total)
        return digest.hexdigest()

    def _load_scene_cache(self, source_digest, max_scenes):
        if not os.path.isfile(self.scene_cache_path):
            return None
        try:
            if os.path.getsize(self.scene_cache_path) > self.MAX_SCENE_CACHE_BYTES:
                return None
            with np.load(self.scene_cache_path, allow_pickle=False) as cache:
                metadata = json.loads(str(cache["metadata"].item()))
                if (metadata.get("version") != self.SCENE_CACHE_VERSION
                        or metadata.get("source_sha256") != source_digest
                        or len(metadata.get("scenes", [])) > 120):
                    return None
                available = len(metadata["scenes"])
                scene_count = metadata.get("scene_count", available)
                if not isinstance(scene_count, int) or scene_count < available:
                    return None
                ranges = metadata.get("all_ranges")
                if not isinstance(ranges, list) or len(ranges) != scene_count:
                    return None
                all_scenes = []
                last_end = -1
                for index, item in enumerate(ranges):
                    start, end = int(item[0]), int(item[1])
                    if start != last_end + 1 or end < start:
                        return None
                    all_scenes.append(Scene(index, start, end, None))
                    last_end = end
                if all_scenes and last_end >= int(metadata["total"]):
                    return None
                if min(max_scenes, scene_count) > available:
                    return None
                scenes = []
                for index, item in enumerate(metadata["scenes"]):
                    encoded = cache[f"frame_{index:03d}"]
                    frame = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
                    if frame is None:
                        return None
                    scenes.append(Scene(
                        int(item["index"]), int(item["start"]), int(item["end"]), frame
                    ))
                self.all_scene_ranges = all_scenes
                actual_total = last_end + 1 if all_scenes else int(metadata["total"])
                return float(metadata["fps"]), actual_total, scenes[:max_scenes]
        except (OSError, ValueError, KeyError, TypeError, IndexError, json.JSONDecodeError):
            return None

    def _save_scene_cache(self, source_digest, fps, total, scenes, scene_count=None,
                          all_ranges=None):
        os.makedirs(os.path.dirname(self.scene_cache_path), exist_ok=True)
        metadata = {
            "version": self.SCENE_CACHE_VERSION,
            "source_sha256": source_digest,
            "fps": float(fps),
            "total": int(total),
            "scene_count": len(scenes) if scene_count is None else int(scene_count),
            "all_ranges": [[int(s.start_frame), int(s.end_frame)]
                           for s in (scenes if all_ranges is None else all_ranges)],
            "scenes": [],
        }
        arrays = {}
        for index, scene in enumerate(scenes):
            frame = scene.representative
            if frame is None:
                return
            frame = self._limit_scene_frame(frame)
            ok, encoded = cv2.imencode(
                ".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 90]
            )
            if not ok:
                return
            metadata["scenes"].append({
                "index": int(scene.index),
                "start": int(scene.start_frame),
                "end": int(scene.end_frame),
            })
            arrays[f"frame_{index:03d}"] = encoded

        temp_path = None
        try:
            with tempfile.NamedTemporaryFile(
                dir=os.path.dirname(self.scene_cache_path), suffix=".tmp", delete=False
            ) as output:
                temp_path = output.name
                np.savez_compressed(output, metadata=json.dumps(metadata), **arrays)
            if os.path.getsize(temp_path) > self.MAX_SCENE_CACHE_BYTES:
                return
            os.replace(temp_path, self.scene_cache_path)
            temp_path = None
        finally:
            if temp_path and os.path.exists(temp_path):
                os.remove(temp_path)

    def _extract_representatives(self, video_path, scenes, fps, progress_cb=None,
                                 max_results=None):
        cap = self._open_capture(video_path)
        result = []
        progress_total = min(len(scenes), max_results) if max_results else len(scenes)
        if progress_cb:
            progress_cb(0, progress_total)
        try:
            for index, scene in enumerate(scenes):
                if max_results is not None and len(result) >= max_results:
                    break
                if self.cancelled:
                    raise RuntimeError("Scene image preparation cancelled.")
                frame_no = scene.start_frame + (scene.end_frame - scene.start_frame) // 2
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_no)
                ok, frame = cap.read()
                if ok:
                    result.append(Scene(
                        scene.index, scene.start_frame, scene.end_frame,
                        self._limit_scene_frame(frame),
                    ))
                if progress_cb:
                    progress_cb(min(index + 1, progress_total), progress_total)
        finally:
            cap.release()
        return result

    @staticmethod
    def _limit_scene_frame(frame):
        height, width = frame.shape[:2]
        scale = min(1.0, 1024.0 / max(width, height))
        if scale == 1.0:
            return frame
        return cv2.resize(
            frame, (max(1, int(width * scale)), max(1, int(height * scale))),
            interpolation=cv2.INTER_AREA,
        )

    def generate_previews(self, representative_frames, work_dir, model_index,
                          progress_cb=None):
        if self.cancelled:
            raise RuntimeError("Style preview generation cancelled.")
        runtime = self.neural_runtime_for_model(model_index)
        runtime_status = runtime.status()
        if not runtime_status.get("sha256_verified"):
            raise RuntimeError(
                "{} is not installed or failed verification. Install the verified "
                "checkpoint before previewing it.".format(runtime_status["model"])
            )
        os.makedirs(work_dir, exist_ok=True)
        if not representative_frames:
            raise RuntimeError("No scene is available for model previews.")
        previews = []
        total = len(self.STYLES)
        if progress_cb:
            progress_cb(0, total)
        frame = representative_frames[0]
        neural_base = self.colorize_neural_frame(frame, model_index)
        self._preview_base = (neural_base, model_index)
        return self._write_style_previews(
            neural_base, work_dir, model_index, runtime_status, progress_cb
        )

    # The looks shown for every engine, so the gallery compares engines like for like.
    PREVIEW_STYLES_PER_ENGINE = (0, 1, 2, 3, 9)

    def generate_engine_previews(self, frame, work_dir, progress_cb=None):
        """Five looks per installed engine; Github AI Colorize shares Tiny's still-image base."""
        if self.cancelled:
            raise RuntimeError("Style preview generation cancelled.")
        engines = [i for i in (self.DDCOLOR_TINY_MODEL_INDEX, self.DDCOLOR_LARGE_MODEL_INDEX,
                               self.REOLDIFY_DDCOLOR_MODEL_INDEX, self.STABLE_COLOR_MODEL_INDEX)
                   if self.neural_runtime_for_model(i).verify()]
        if not engines:
            raise RuntimeError("No colorizer engine is installed and verified. Run setup.bat to install them.")
        os.makedirs(work_dir, exist_ok=True)
        styles = self.PREVIEW_STYLES_PER_ENGINE
        total = len(engines) * len(styles)
        done = 0
        if progress_cb:
            progress_cb(0, total)
        previews, self._preview_bases, self.preview_engine_errors = [], {}, {}
        engine_seconds = {}
        for model_index in engines:
            if self.cancelled:
                raise RuntimeError("Style preview generation cancelled.")
            started = time.perf_counter()
            try:
                if (model_index == self.STABLE_COLOR_MODEL_INDEX and
                        self.DDCOLOR_TINY_MODEL_INDEX in self._preview_bases):
                    base = self._preview_bases[self.DDCOLOR_TINY_MODEL_INDEX].copy()
                else:
                    base = self.colorize_neural_frame(frame, model_index)
            except Exception as exc:
                self.preview_engine_errors[model_index] = str(exc)
                done += len(styles)
                continue
            engine_seconds[model_index] = (
                engine_seconds[self.DDCOLOR_TINY_MODEL_INDEX]
                if model_index == self.STABLE_COLOR_MODEL_INDEX and
                self.DDCOLOR_TINY_MODEL_INDEX in engine_seconds
                else time.perf_counter() - started)
            self._preview_bases[model_index] = base
            model_name = self.MODEL_NAMES[model_index]
            for style_index in styles:
                if self.cancelled:
                    raise RuntimeError("Style preview generation cancelled.")
                preview = self.apply_finishing(self.apply_style(base, style_index))
                safe = self.STYLES[style_index].replace("/", "_").replace("\\", "_").replace(" ", "_")
                path = os.path.join(work_dir, "engine{}_style_{:02d}_{}.jpg".format(model_index, style_index + 1, safe))
                if not cv2.imwrite(path, preview):
                    raise RuntimeError("Could not save style preview: " + path)
                previews.append({
                    "name": self.STYLES[style_index], "path": path, "index": style_index,
                    "category": "Color variation of " + model_name,
                    "model_index": model_index,
                    "description": self.STYLE_DETAILS[style_index][1] + (
                        " | Motion stability applies to video, not this still."
                        if model_index == self.STABLE_COLOR_MODEL_INDEX else ""),
                })
                done += 1
                if progress_cb:
                    progress_cb(done, total)
        if not previews:
            raise RuntimeError("No engine could colorize the preview frame: "
                               + "; ".join(self.preview_engine_errors.values()))
        first = next(iter(self._preview_bases))
        self._preview_base = (self._preview_bases[first], first)
        ranking = sorted(engine_seconds, key=engine_seconds.get)
        for preview in previews:
            preview["engine_seconds"] = engine_seconds[preview["model_index"]]
            preview["speed_rank"] = ranking.index(preview["model_index"]) + 1
        previews.sort(key=lambda p: (p["speed_rank"], p["index"]))
        return previews

    def restyle_previews(self, work_dir, model_index, progress_cb=None):
        """Re-render the 20 gallery images from the cached neural result."""
        if not self._preview_base or self._preview_base[1] != model_index:
            raise RuntimeError("Generate previews before changing variation saturation.")
        status = self.neural_runtime_for_model(model_index).status()
        return self._write_style_previews(
            self._preview_base[0], work_dir, model_index, status, progress_cb
        )

    def render_variation(self, style_index, max_side=1280, model_index=None):
        """Render one variation from the cached neural frame with current settings."""
        if not self._preview_base:
            return None
        base = self._preview_bases.get(model_index, self._preview_base[0])
        scale = min(1.0, max_side / max(base.shape[:2]))
        if scale < 1.0:
            base = cv2.resize(
                base, (max(1, int(base.shape[1] * scale)), max(1, int(base.shape[0] * scale))),
                interpolation=cv2.INTER_AREA,
            )
        return self.apply_finishing(self.apply_style(base, style_index))

    def live_thumbnails(self, size=(280, 158), entries=None):
        """Fast in-memory renders at current settings: all variations of the cached frame, or the given
        (model_index, style_index) entries from the per-engine frames."""
        if not self._preview_base:
            return []
        smalls = {}

        def small_for(model_index):
            if model_index not in smalls:
                base = self._preview_bases.get(model_index, self._preview_base[0])
                scale = min(size[0] / base.shape[1], size[1] / base.shape[0])
                smalls[model_index] = cv2.resize(
                    base, (max(1, int(base.shape[1] * scale)), max(1, int(base.shape[0] * scale))),
                    interpolation=cv2.INTER_AREA,
                )
            return smalls[model_index]

        if entries is None:
            entries = [(None, i) for i in range(len(self.STYLES))]
        return [self.apply_finishing(self.apply_style(small_for(m), i)) for m, i in entries]

    def _write_style_previews(self, neural_base, work_dir, model_index,
                              runtime_status, progress_cb=None):
        previews = []
        total = len(self.STYLES)
        for i, style in enumerate(self.STYLES):
            if self.cancelled:
                raise RuntimeError("Style preview generation cancelled.")
            preview = self.apply_finishing(self.apply_style(neural_base, i))
            safe_style = style.replace("/", "_").replace("\\", "_").replace(" ", "_")
            path = os.path.join(work_dir, f"style_{i + 1:02d}_{safe_style}.jpg")
            if not cv2.imwrite(path, preview):
                raise RuntimeError("Could not save style preview: " + path)
            previews.append({
                "name": style, "path": path, "index": i,
                "category": "Color variation of " + runtime_status["model"],
                "model_index": model_index,
                "description": self.STYLE_DETAILS[i][1],
            })
            if progress_cb:
                progress_cb(i + 1, total)
        return previews

    @staticmethod
    def colorfulness_score(frame_bgr):
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
        r, g, b = cv2.split(rgb)
        rg = r - g
        yb = 0.5 * (r + g) - b
        std_rg = float(np.std(rg))
        std_yb = float(np.std(yb))
        mean_rg = float(np.mean(rg))
        mean_yb = float(np.mean(yb))
        return float(np.sqrt(std_rg ** 2 + std_yb ** 2)
                     + 0.3 * np.sqrt(mean_rg ** 2 + mean_yb ** 2))

    @staticmethod
    @lru_cache(maxsize=8)
    def _style_luts(saturation, a_bias, b_bias, shadow_a, shadow_b,
                    highlight_a, highlight_b, chroma_gain):
        luminance = np.arange(256, dtype=np.float32)[:, None]
        chroma = np.arange(256, dtype=np.float32)[None, :]
        shadow = np.clip((128.0 - luminance) / 96.0, 0.0, 1.0)
        highlight = np.clip((luminance - 128.0) / 96.0, 0.0, 1.0)
        a = 128.0 + (chroma - 128.0) * saturation + a_bias + shadow * shadow_a + highlight * highlight_a
        b = 128.0 + (chroma - 128.0) * saturation + b_bias + shadow * shadow_b + highlight * highlight_b
        if chroma_gain is not None:
            gain = float(np.clip(chroma_gain, 0.0, 2.5))
            a = 128.0 + (a - 128.0) * gain
            b = 128.0 + (b - 128.0) * gain
        a = np.clip(a, 0, 255).astype(np.uint8)
        b = np.clip(b, 0, 255).astype(np.uint8)
        a.setflags(write=False)
        b.setflags(write=False)
        return a, b

    def apply_style(self, rgb_bgr, style_index, chroma_gain=None):
        """chroma_gain, when given, is applied in the same Lab pass (one colour conversion instead of three)."""
        recipes = (
            (1.42, 4, 5, -4, -7, 5, 6),
            (1.32, 7, 8, 1, -3, 5, 7),
            (1.12, 3, 5, -2, -2, 3, 4),
            (1.38, -4, -6, -5, -7, -1, -3),
            (1.16, -4, -3, -6, -5, 1, -1),
            (1.20, 6, 9, 3, 2, 7, 10),
            (0.62, -1, 2, -5, -3, 3, 3),
            (1.55, 5, -3, 5, -9, 8, 4),
            (0.88, 5, 6, 1, -1, 5, 5),
            (1.06, 1, -1, -2, -2, 1, 1),
            (1.28, 1, 1, -8, -9, 8, 10),
            (1.14, 0, 1, -2, -2, 2, 2),
            (1.38, 0, 1, -10, -11, 10, 11),
            (0.78, -2, 1, -4, -4, 2, 3),
            (1.14, 1, 1, -3, -4, 3, 4),
            (0.62, -2, 5, -4, 2, 2, 7),
            (1.22, -1, 4, -5, -2, 3, 5),
            (1.34, 3, -1, -3, -7, 5, 2),
            (0.92, 0, 0, -2, -2, 2, 2),
            (1.48, 4, 4, -6, -6, 8, 8),
        )
        if not 0 <= style_index < len(recipes):
            if chroma_gain is not None and abs(chroma_gain - 1.0) > 1e-6:
                return self._apply_chroma_gain(rgb_bgr, chroma_gain)
            return rgb_bgr
        saturation, a_bias, b_bias, shadow_a, shadow_b, highlight_a, highlight_b = recipes[style_index]
        # Scale each recipe toward neutral so users can tone down red/warm casts.
        k = float(np.clip(getattr(self, "style_strength", 0.6), 0.0, 1.0))
        saturation = 1.0 + (saturation - 1.0) * k
        a_bias, b_bias, shadow_a, shadow_b, highlight_a, highlight_b = (
            value * k for value in (a_bias, b_bias, shadow_a, shadow_b, highlight_a, highlight_b)
        )
        a_lut, b_lut = self._style_luts(
            saturation, a_bias, b_bias, shadow_a, shadow_b, highlight_a, highlight_b,
            None if chroma_gain is None else float(chroma_gain))
        lab = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2LAB)
        luminance = lab[:, :, 0].copy()
        lab[:, :, 1] = a_lut[luminance, lab[:, :, 1]]
        lab[:, :, 2] = b_lut[luminance, lab[:, :, 2]]
        gamma = self.LIGHT_GAMMA.get(style_index)
        if gamma:
            # Brighten tones for the "light" variations; chroma is kept in place.
            curve = (255.0 * (np.arange(256) / 255.0) ** gamma).astype(np.float32)
            lab[:, :, 0] = curve[luminance].astype(np.uint8)
        runtime = getattr(self, "model_runtime", None)
        return lab_to_bgr_preserving_luminance(lab, use_cuda=getattr(runtime, "device", None) == "cuda")

    @staticmethod
    def _lab_to_bgr_preserving_luminance(lab):
        return lab_to_bgr_preserving_luminance(lab)

    def _predict_lab(self, gray, style_index=0):
        lab = cv2.cvtColor(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), cv2.COLOR_BGR2LAB)
        L = lab[:, :, 0].astype(np.float32)
        # Keep the fallback neutral instead of assigning color by image position.
        # Local detector/manual masks and the selected look provide color guidance.
        a = np.full_like(L, 2.0)
        bb = np.full_like(L, 4.0)
        # OpenCV Lab stores a and b around the 128-centered uint8 range.
        enhanced = cv2.merge((
            L.clip(0, 255).astype(np.uint8),
            (a + 128).clip(0, 255).astype(np.uint8),
            (bb + 128).clip(0, 255).astype(np.uint8),
        ))
        enhanced = self.color_prior.apply_lab(enhanced)
        # Converting Lab from uint8 is exact when encoded as OpenCV Lab.
        try:
            return cv2.cvtColor(enhanced, cv2.COLOR_Lab2BGR)
        except cv2.error:
            return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    @staticmethod
    def _memory_available():
        try:
            import psutil
            return int(psutil.virtual_memory().available)
        except ImportError:
            return None

    @staticmethod
    def _gpu_memory_available():
        try:
            import torch
            return int(torch.cuda.mem_get_info()[0])
        except (ImportError, RuntimeError) as exc:
            logger.warning("Cannot check GPU memory; using one chunk worker: %s", exc)
            return None

    def _parallel_chunk_workers(self, runtime, model_index, available_memory,
                                estimated_working_set, scene_plan):
        if (scene_plan or runtime.device != "cuda"
                or model_index != self.DDCOLOR_TINY_MODEL_INDEX):
            return 1
        workers = min(3, max(1, self.cpu_thread_limit // 4),
                      max(1, int(self.profile.get("recommended_workers", 1))))
        if workers == 1:
            return 1
        if (available_memory is None
                or available_memory < max(2 * 1024 ** 3, 2 * workers * estimated_working_set)):
            return 1
        gpu_free = self._gpu_memory_available()
        if gpu_free is None or gpu_free < (2 * 1024 ** 3 + max(0, workers - 2) * 512 * 1024 ** 2):
            return 1
        return workers

    @staticmethod
    def _ffmpeg_error(log):
        log.seek(0)
        return log.read().decode("utf-8", "ignore")[-4000:]

    @staticmethod
    def _concat_quote(path):
        return "'" + os.path.abspath(path).replace("\\", "/").replace("'", "'\\''") + "'"

    def _select_encoder(self, ffmpeg, codec_key):
        if codec_key in self.encoder_cache:
            selected = self.encoder_cache[codec_key]
            self.encoder_selection_details = {
                "requested": codec_key,
                "selected": selected,
                "cached": True,
            }
            return selected
        candidates = {
            "H264": ("h264_nvenc", "h264_qsv", "h264_amf", "libx264"),
            "HEVC": ("hevc_nvenc", "hevc_qsv", "hevc_amf", "libx265"),
            "MP4V": ("mpeg4",),
            "FFV1": ("ffv1",),
        }.get(codec_key, ("libx264",))
        try:
            encoders = subprocess.run(
                [ffmpeg, "-hide_banner", "-encoders"],
                capture_output=True, text=True, timeout=10,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            ).stdout
        except (OSError, subprocess.SubprocessError):
            encoders = ""
        attempted = []
        for candidate in candidates:
            attempted.append(candidate)
            if candidate not in encoders:
                continue
            if candidate in ("libx264", "libx265", "mpeg4", "ffv1"):
                self.encoder_cache[codec_key] = candidate
                self.encoder_selection_details = {
                    "requested": codec_key, "candidates": list(candidates),
                    "attempted": attempted, "selected": candidate,
                    "fallback": candidate != candidates[0],
                }
                return candidate
            probe = [
                ffmpeg, "-hide_banner", "-loglevel", "error", "-f", "lavfi",
                "-i", "color=c=black:s=64x64:d=0.04", "-frames:v", "1",
                "-c:v", candidate, "-pix_fmt", "yuv420p", "-f", "null", "-",
            ]
            try:
                result = subprocess.run(
                    probe, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                    timeout=8, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
                if result.returncode == 0:
                    self.encoder_cache[codec_key] = candidate
                    self.encoder_selection_details = {
                        "requested": codec_key, "candidates": list(candidates),
                        "attempted": attempted, "selected": candidate,
                        "fallback": candidate != candidates[0],
                    }
                    return candidate
            except (OSError, subprocess.SubprocessError):
                continue
        self.encoder_cache[codec_key] = candidates[-1]
        self.encoder_selection_details = {
            "requested": codec_key, "candidates": list(candidates),
            "attempted": attempted, "selected": candidates[-1],
            "fallback": candidates[-1] != candidates[0],
        }
        return candidates[-1]

    @staticmethod
    def _encoder_options(encoder, video_bitrate):
        if encoder == "libx264":
            options = ["-preset", "medium", "-g", "60", "-sc_threshold", "0"]
        elif encoder == "libx265":
            options = ["-preset", "medium", "-g", "60"]
        elif encoder.endswith("_nvenc"):
            options = ["-preset", "p4", "-rc", "vbr", "-cq", "19"]
        elif encoder.endswith("_qsv"):
            options = ["-preset", "medium", "-global_quality", "23"]
        elif encoder.endswith("_amf"):
            options = ["-quality", "balanced"]
        elif encoder == "mpeg4":
            options = ["-q:v", "3"]
        elif encoder == "ffv1":
            options = ["-level", "3", "-coder", "1"]
        else:
            options = []
        if video_bitrate and encoder != "ffv1":
            options += ["-b:v", str(video_bitrate)]
            if encoder.endswith("_nvenc") or encoder.endswith("_amf"):
                options += ["-maxrate", str(int(video_bitrate * 1.5)),
                            "-bufsize", str(video_bitrate * 2)]
        return options

    @staticmethod
    def _apply_guided_correction(
        gray, predicted_bgr, correction, flow=None, target_luminance=None
    ):
        if not correction:
            return predicted_bgr
        reference_gray = correction["reference_gray"]
        reference_mask = correction["mask"]
        if float(np.mean(cv2.absdiff(gray, cv2.resize(
                reference_gray, (gray.shape[1], gray.shape[0]),
                interpolation=cv2.INTER_AREA)))) > 72:
            return predicted_bgr
        reference = cv2.resize(
            reference_gray, (gray.shape[1], gray.shape[0]),
            interpolation=cv2.INTER_AREA,
        )
        mask = cv2.resize(
            reference_mask.astype(np.uint8), (gray.shape[1], gray.shape[0]),
            interpolation=cv2.INTER_NEAREST,
        )
        if flow is None:
            flow = cv2.calcOpticalFlowFarneback(
                gray, reference, None, 0.5, 3, 21, 3, 5, 1.2, 0
            )
        height, width = gray.shape
        x, y = np.meshgrid(np.arange(width), np.arange(height))
        map_x = (x + flow[:, :, 0]).astype(np.float32)
        map_y = (y + flow[:, :, 1]).astype(np.float32)
        warped = cv2.remap(
            mask, map_x, map_y,
            interpolation=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT,
        )
        matched_reference = cv2.remap(
            reference, map_x, map_y, interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
        )
        warped[(cv2.absdiff(gray, matched_reference) > 40)] = 0
        if not np.any(warped):
            return predicted_bgr
        if target_luminance is None:
            target_luminance = cv2.cvtColor(
                cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), cv2.COLOR_BGR2LAB
            )[:, :, 0]
        inside = (warped > 0).astype(np.uint8)
        distance = cv2.distanceTransform(inside, cv2.DIST_L2, 3)
        feather = float(np.clip(correction.get("edge_feather", 3.0), 1.0, 30.0))
        soft_mask = np.clip(distance / feather, 0, 1)
        if correction.get("protect_highlights", False):
            soft_mask *= np.clip((70.0 - gray.astype(np.float32)) / 25.0, 0.0, 1.0)
        soft_mask *= float(correction.get("strength", 0.78))
        corrected = cv2.cvtColor(predicted_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        if target_luminance is not None:
            corrected[:, :, 0] = target_luminance
        shadow_lift = float(np.clip(correction.get("shadow_lift", 0.0), 0.0, 1.0))
        if shadow_lift:
            luminance = corrected[:, :, 0].copy()
            lifted = 255.0 * (luminance / 255.0) ** (1.0 - 0.35 * shadow_lift)
            corrected[:, :, 0] = luminance + (lifted - luminance) * soft_mask
        color_lab = cv2.cvtColor(
            np.uint8([[correction["bgr"]]]), cv2.COLOR_BGR2LAB
        )[0, 0].astype(np.float32)
        for channel in (1, 2):
            corrected[:, :, channel] = (
                corrected[:, :, channel] * (1 - soft_mask)
                + color_lab[channel] * soft_mask
            )
        result = VideoColorizer._lab_to_bgr_preserving_luminance(corrected)
        result[soft_mask <= 0] = predicted_bgr[soft_mask <= 0]
        return result

    @staticmethod
    def _apply_brightness(bgr, brightness):
        """Lighten (+) or darken (-) tones with a gamma curve on L; chroma is kept."""
        brightness = float(np.clip(brightness, -50, 50))
        if brightness == 0:
            return bgr
        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
        curve = (255.0 * (np.arange(256) / 255.0) ** (2.0 ** (-brightness / 60.0)))
        lab[:, :, 0] = cv2.LUT(lab[:, :, 0], np.clip(curve, 0, 255).astype(np.uint8))
        return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    def apply_finishing(self, bgr):
        """User color-intensity and brightness, shared by previews and the video."""
        gain = getattr(self, "chroma_gain", 0.9)
        if abs(gain - 1.0) > 1e-6:
            bgr = self._apply_chroma_gain(bgr, gain)
        bgr = self._reduce_warm_cast(
            bgr, getattr(self, "warm_cast_reduction", 0.0),
            use_cuda=getattr(getattr(self, "model_runtime", None), "device", None) == "cuda")
        return self._apply_brightness(bgr, getattr(self, "brightness", 0))

    @staticmethod
    @lru_cache(maxsize=8)
    def _warm_cast_lut(strength):
        a, b = np.meshgrid(np.arange(256, dtype=np.float32) - 128.0,
                           np.arange(256, dtype=np.float32) - 128.0, indexing="ij")
        weight = np.clip(a / 12.0, 0.0, 1.0) * np.clip((b + 5.0) / 12.0, 0.0, 1.0)
        lut = np.stack((128.0 + a * (1.0 - 0.6 * strength * weight),
                        128.0 + b * (1.0 - 0.25 * strength * weight)), axis=-1)
        lut = np.clip(lut, 0, 255).astype(np.uint8)
        lut.setflags(write=False)
        return lut

    @staticmethod
    def _reduce_warm_cast(bgr, strength, use_cuda=False):
        strength = float(np.clip(strength, 0.0, 1.0))
        if strength == 0:
            return bgr
        lut = VideoColorizer._warm_cast_lut(strength)
        if use_cuda:
            result = reduce_warm_cast_cuda(bgr, strength, lut)
            if result is not None:
                return result
        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
        indices = lab[:, :, 1].astype(np.uint16) * 256 + lab[:, :, 2]
        lab[:, :, 1:] = np.take(lut.reshape(65536, 2), indices, axis=0)
        return lab_to_bgr_preserving_luminance(lab, use_cuda=use_cuda)

    @staticmethod
    def _apply_chroma_gain(predicted_bgr, gain):
        gain = float(np.clip(gain, 0.0, 2.5))
        lab = cv2.cvtColor(predicted_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        luminance = lab[:, :, 0].copy()
        lab[:, :, 1:] = 128.0 + (lab[:, :, 1:] - 128.0) * gain
        result = cv2.cvtColor(
            np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR
        )
        # Restore the input L channel after gamut clipping and BGR round-tripping.
        result_lab = cv2.cvtColor(result, cv2.COLOR_BGR2LAB)
        result_lab[:, :, 0] = luminance.astype(np.uint8)
        return VideoColorizer._lab_to_bgr_preserving_luminance(result_lab)

    def _apply_object_guidance(self, gray, predicted_bgr, guides):
        if not guides:
            return predicted_bgr
        reference = cv2.resize(
            guides[0]["reference_gray"], (gray.shape[1], gray.shape[0]),
            interpolation=cv2.INTER_AREA,
        )
        flow = cv2.calcOpticalFlowFarneback(
            gray, reference, None, 0.5, 3, 21, 3, 5, 1.2, 0
        )
        color = predicted_bgr
        target_luminance = cv2.cvtColor(
            cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), cv2.COLOR_BGR2LAB
        )[:, :, 0]
        for guide in guides or ():
            correction = {
                "reference_gray": guide["reference_gray"],
                "mask": guide["mask"],
                "bgr": self.category_palettes.get(
                    guide["category"], self.category_palettes["Other object"]
                ),
                "strength": self.category_strength,
            }
            color = self._apply_guided_correction(
                gray, color, correction, flow=flow,
                target_luminance=target_luminance,
            )
        return color

    @classmethod
    def _apply_guided_corrections(cls, gray, predicted_bgr, corrections):
        if not corrections:
            return predicted_bgr
        if isinstance(corrections, dict):
            corrections = [corrections]
        color = predicted_bgr
        target_luminance = cv2.cvtColor(
            cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), cv2.COLOR_BGR2LAB
        )[:, :, 0]
        for correction in corrections:
            color = cls._apply_guided_correction(
                gray, color, correction,
                target_luminance=target_luminance,
            )
        return color

    @staticmethod
    def _probe_media(ffprobe, path):
        if not ffprobe:
            return None
        try:
            result = subprocess.run(
                [ffprobe, "-v", "error", "-show_streams", "-show_format", "-show_chapters",
                 "-of", "json", path],
                capture_output=True, text=True, timeout=30,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            if result.returncode == 0:
                return json.loads(result.stdout)
        except (OSError, ValueError, subprocess.SubprocessError):
            return None
        return None

    def _automatic_garment_repair(self, work, output_path, ffprobe, codec, models, progress_cb=None):
        """Repair a separate copy and replace the output only after media verification."""
        import color_review

        extension = os.path.splitext(output_path)[1].lower()
        if extension not in (".mp4", ".mkv", ".avi", ".mov"):
            raise RuntimeError("Automatic clothing matching requires MP4, MKV, AVI or MOV output.")
        before = self._probe_media(ffprobe, output_path)
        if not before or not before.get("streams"):
            raise RuntimeError("Cannot verify output media before automatic clothing matching.")
        original = os.stat(output_path)
        identity = (original.st_dev, original.st_ino, original.st_size, original.st_mtime_ns)
        temporary = work.reserve("garment_fixed" + extension)
        frames, fps = self._count_repair_frames(output_path, progress_cb)
        if not frames:
            raise RuntimeError("The colorized output has no readable frames.")
        plan = color_review.ReviewPlan(frames, fps)
        fixed = color_review.apply_plan(
            self, plan, output_path, temporary, codec=codec,
            progress_cb=(lambda done, count: progress_cb("Correcting clothing", done, count))
            if progress_cb else None, cancel=lambda: self.cancelled, garment_models=models)
        if not fixed:
            raise RuntimeError("Automatic clothing matching was cancelled or did not produce output.")
        if plan.garment_frames == 0:
            return 0
        self._verify_and_replace_repair(before, identity, output_path, temporary, ffprobe, plan)
        return plan.garment_frames

    def _prepare_color_review(self, repair_incomplete, paths=None):
        if not repair_incomplete:
            return None
        from garment_masks import LocalGarmentModels, MODEL_DOWNLOADS
        path = (paths or {}).get("clothing") or os.path.join(
            self.learner.learned_dir, "models", "clothing-matching", MODEL_DOWNLOADS["clothing"][0])
        if not os.path.isfile(path):
            raise RuntimeError(
                "Automatic Review & Fix needs the local color inpainting model. "
                "Use 'Set up color inpainting model' first, or uncheck "
                "'Automatic color inpainting (Review & Fix only)'. No model was downloaded.")
        return LocalGarmentModels(path, recognize=False)

    def _automatic_color_review(self, work, output_path, ffprobe, codec, models, progress_cb=None):
        from temporal_consensus import stabilize_video

        extension = os.path.splitext(output_path)[1].lower()
        if extension not in (".mp4", ".mkv", ".avi", ".mov"):
            raise RuntimeError("Automatic color stabilization requires MP4, MKV, AVI or MOV output.")
        before = self._probe_media(ffprobe, output_path)
        if not before or not before.get("streams"):
            raise RuntimeError("Cannot verify output media before automatic color stabilization.")
        original = os.stat(output_path)
        identity = (original.st_dev, original.st_ino, original.st_size, original.st_mtime_ns)
        temporary = work.reserve("garment_fixed" + extension)
        plan = stabilize_video(self, output_path, temporary, codec, progress_cb,
                               cancel=lambda: self.cancelled)
        if self.cancelled or plan is None:
            raise RuntimeError("Automatic color stabilization was cancelled; the unfinished colorized video was kept.")
        if progress_cb:
            progress_cb("Verifying stabilized colorized video", 0, plan.frames)
        self._verify_and_replace_repair(
            before, identity, output_path, temporary, ffprobe, plan, progress_cb)
        return plan, output_path

    def _verify_and_replace_repair(self, before, identity, output_path, temporary,
                                   ffprobe, plan, progress_cb=None, destination=None):
        from collections import Counter

        after = self._probe_media(ffprobe, temporary)
        if not after or not after.get("streams"):
            raise RuntimeError("Could not verify the automatically corrected output.")
        count = lambda probe: Counter(s.get("codec_type") for s in probe["streams"])
        if count(before) != count(after):
            raise RuntimeError("Color stabilization would change media streams; the unfinished output was kept.")
        if len(before.get("chapters", [])) != len(after.get("chapters", [])):
            raise RuntimeError("Color stabilization would change chapters; the unfinished output was kept.")
        for old, new in zip(before.get("chapters", []), after.get("chapters", [])):
            if (old.get("tags", {}) != new.get("tags", {}) or
                    any(abs(float(old.get(k, 0)) - float(new.get(k, 0))) > .05
                        for k in ("start_time", "end_time"))):
                raise RuntimeError("Color stabilization would change chapters; the unfinished output was kept.")
        old_video = next((s for s in before["streams"] if s.get("codec_type") == "video"), None)
        new_video = next((s for s in after["streams"] if s.get("codec_type") == "video"), None)
        if not old_video or not new_video or any(old_video.get(k) != new_video.get(k)
                                                 for k in ("width", "height")):
            raise RuntimeError("Color stabilization changed video dimensions; the unfinished output was kept.")
        from fractions import Fraction
        try:
            old_rate = Fraction(old_video["avg_frame_rate"])
            new_rate = Fraction(new_video["avg_frame_rate"])
        except (KeyError, ValueError, ZeroDivisionError):
            raise RuntimeError("Could not verify the stabilized video frame rate; the unfinished output was kept.")
        if old_rate <= 0 or new_rate <= 0 or abs(float(old_rate - new_rate)) > .01:
            raise RuntimeError("Color stabilization changed the frame rate; the unfinished output was kept.")
        old_count, new_count = old_video.get("nb_frames"), new_video.get("nb_frames")
        if old_count not in (None, "N/A") and new_count not in (None, "N/A") and old_count != new_count:
            raise RuntimeError("Color stabilization changed the frame count; the unfinished output was kept.")
        ignored_tags = {"encoder", "software", "major_brand", "minor_version", "compatible_brands"}
        old_tags = before.get("format", {}).get("tags", {})
        new_tags = after.get("format", {}).get("tags", {})
        if any(new_tags.get(k) != v for k, v in old_tags.items() if k.lower() not in ignored_tags):
            raise RuntimeError("Color stabilization would lose metadata; the unfinished output was kept.")
        for kind in ("video", "audio", "subtitle", "data", "attachment"):
            old_streams = [s for s in before["streams"] if s.get("codec_type") == kind]
            new_streams = [s for s in after["streams"] if s.get("codec_type") == kind]
            for old, new in zip(old_streams, new_streams):
                tags = old.get("tags", {})
                if any(new.get("tags", {}).get(k) != v for k, v in tags.items()
                       if k.lower() in ("language", "title")):
                    raise RuntimeError("Color stabilization would lose stream metadata; the unfinished output was kept.")
        if self._stream_summary(before).get("rotation") != self._stream_summary(after).get("rotation"):
            raise RuntimeError("Color stabilization would change rotation; the unfinished output was kept.")
        old_duration = before.get("format", {}).get("duration")
        new_duration = after.get("format", {}).get("duration")
        if old_duration is not None and new_duration is not None:
            if abs(float(old_duration) - float(new_duration)) > max(.5, 2 / max(plan.fps, 1)):
                raise RuntimeError("Color stabilization changed the duration; the unfinished output was kept.")
        frames, _ = self._count_repair_frames(
            temporary, (lambda _label, done, total: progress_cb(
                "Verifying repaired video", done, plan.frames)) if progress_cb else None)
        if frames != plan.frames:
            raise RuntimeError("Automatic color repair changed the readable frame count; the original output was kept.")
        if progress_cb:
            progress_cb("Verifying repaired video", frames, plan.frames)
        if self.cancelled:
            raise RuntimeError("Automatic color repair was cancelled; the original output was kept.")
        current = os.stat(output_path)
        if (current.st_dev, current.st_ino, current.st_size, current.st_mtime_ns) != identity:
            raise RuntimeError("The output changed during automatic clothing matching; it was not overwritten.")
        if destination is None:
            os.replace(temporary, output_path)
        elif os.name == "nt":
            os.rename(temporary, destination)
        else:
            os.link(temporary, destination)
            os.remove(temporary)

    def _count_repair_frames(self, path, progress_cb=None):
        capture = cv2.VideoCapture(path)
        if not capture.isOpened():
            raise RuntimeError("Could not open the colorized output for automatic clothing matching.")
        fps = capture.get(cv2.CAP_PROP_FPS) or 24.0
        total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        frames = 0
        try:
            while not self.cancelled:
                ok, _frame = capture.read()
                if not ok:
                    break
                frames += 1
                if progress_cb and frames % 50 == 0:
                    progress_cb("Preparing clothing correction", frames, total)
        finally:
            capture.release()
        if self.cancelled:
            raise RuntimeError("Automatic clothing matching was cancelled.")
        return frames, fps

    @staticmethod
    def _stream_summary(probe):
        if not probe:
            return {"probe_available": False}
        streams = probe.get("streams", [])
        rates = []
        video = []
        for stream in streams:
            if stream.get("codec_type") == "video":
                video.append(stream)
                rate = stream.get("avg_frame_rate")
                if rate and rate != "0/0":
                    rates.append(rate)
        rotation = []
        for stream in video:
            rotate = stream.get("tags", {}).get("rotate")
            for side_data in stream.get("side_data_list", []):
                if "rotation" in side_data:
                    rotate = side_data["rotation"]
            if rotate not in (None, 0, "0", "0.0"):
                rotation.append(rotate)
        if len(set(rates)) > 1:
            cadence = "multiple video frame rates"
        else:
            stream = video[0] if video else {}
            cadence = "constant or unverified"
            if (stream.get("r_frame_rate") and stream.get("avg_frame_rate")
                    and stream["r_frame_rate"] != stream["avg_frame_rate"]):
                cadence = "variable cadence suspected"
        return {
            "probe_available": True,
            "format": probe.get("format", {}).get("format_name", ""),
            "streams": [
                {
                    "type": stream.get("codec_type", "unknown"),
                    "codec": stream.get("codec_name", ""),
                    "language": stream.get("tags", {}).get("language", ""),
                }
                for stream in streams
            ],
            "frame_rates": rates,
            "cadence": cadence,
            "rotation": rotation,
            "metadata": probe.get("format", {}).get("tags", {}),
        }

    @staticmethod
    def _write_diagnostics(output_path, diagnostics):
        report_path = output_path + ".diagnostics.json"
        temporary = report_path + ".tmp"
        with open(temporary, "w", encoding="utf-8") as report:
            json.dump(diagnostics, report, indent=2)
        os.replace(temporary, report_path)
        diagnostics["report_path"] = report_path

    def _chunk_ranges(self, total, chunk_size, scene_plan=None):
        boundaries = {0, total}
        if scene_plan:
            from scene_plan import boundaries as plan_boundaries
            boundaries.update(plan_boundaries(scene_plan, total))
        for scene in getattr(self, "scenes", []):
            start = max(0, min(total, int(scene.start_frame)))
            end = max(start, min(total, int(scene.end_frame) + 1))
            boundaries.add(start)
            boundaries.add(end)
        points = sorted(boundaries)
        ranges = []
        for start, end in zip(points, points[1:]):
            while start < end:
                next_frame = min(end, start + chunk_size)
                ranges.append((start, next_frame))
                start = next_frame
        return ranges

    def _performance_key(self, width, height, style_index, encoder,
                         quality_mode="Balanced"):
        identity = {
            "width": int(width),
            "height": int(height),
            "style": int(style_index),
            "encoder": str(encoder),
            "device": self.model_runtime.device,
            "quality_mode": str(quality_mode),
            "pipeline_version": 2,
        }
        return hashlib.sha256(
            json.dumps(identity, sort_keys=True).encode("utf-8")
        ).hexdigest()

    def _load_performance_profile(self, key):
        try:
            with open(self.performance_profile_path, "r", encoding="utf-8") as source:
                profiles = json.load(source)
            profile = profiles.get(key)
            rates = [
                float(profile.get(name, 0))
                for name in ("decode_fps", "colorize_fps", "encode_fps")
            ] if isinstance(profile, dict) else []
            chunk_size = int(profile.get("chunk_size", 0)) if isinstance(profile, dict) else 0
            workers = int(profile.get("workers", 0)) if isinstance(profile, dict) else 0
            if (len(rates) == 3 and all(math.isfinite(rate) and rate > 0 for rate in rates)
                    and self.MIN_CHUNK_SIZE <= chunk_size <= self.CHUNK_SIZE
                    and 1 <= workers <= 4):
                return profile
        except (OSError, ValueError, TypeError):
            pass
        return None

    def _save_performance_profile(self, key, profile):
        os.makedirs(os.path.dirname(self.performance_profile_path), exist_ok=True)
        try:
            with open(self.performance_profile_path, "r", encoding="utf-8") as source:
                profiles = json.load(source)
        except (OSError, ValueError, TypeError):
            profiles = {}
        if not isinstance(profiles, dict):
            profiles = {}
        profiles = {
            name: value for name, value in profiles.items()
            if isinstance(value, dict)
        }
        profiles[key] = profile
        def updated_at(item):
            try:
                value = float(item[1].get("updated_at", 0))
                return value if math.isfinite(value) else 0
            except (TypeError, ValueError):
                return 0

        profiles = dict(sorted(
            profiles.items(), key=updated_at, reverse=True
        )[:20])
        temp_path = self.performance_profile_path + ".tmp"
        with open(temp_path, "w", encoding="utf-8") as output:
            json.dump(profiles, output, indent=2)
        os.replace(temp_path, self.performance_profile_path)

    def _calibrate_pipeline(self, input_path, total, width, height, fps,
                            style_index, encoder, ffmpeg,
                            quality_mode="Balanced"):
        return None
        # Kept for compatibility with callers from older saved workflows.
        if style_index in self.NEURAL_STYLE_INDICES:
            return None
        cap = self._open_capture(input_path)
        if not cap.isOpened():
            cap.release()
            return None
        frames = sorted(set((0, max(0, total // 2), max(0, total - 1))))
        threads = max(1, self.cpu_thread_limit - 2)
        command = [
            ffmpeg, "-hide_banner", "-loglevel", "error", "-f", "rawvideo",
            "-vcodec", "rawvideo", "-pix_fmt", "bgr24",
            "-s", f"{width}x{height}", "-r", str(fps), "-i", "pipe:0",
            "-an", "-c:v", encoder,
        ]
        command += self._encoder_options(encoder, None)
        if not (encoder.endswith("_nvenc") or encoder.endswith("_qsv")
                or encoder.endswith("_amf")):
            command += ["-threads", str(threads)]
        command += ["-pix_fmt", "bgr0" if encoder == "ffv1" else "yuv420p",
                    "-f", "null", "-"]
        log = tempfile.TemporaryFile()
        process = None
        decode_seconds = 0.0
        colorize_seconds = 0.0
        encode_seconds = 0.0
        completed = 0
        previous_gray = None
        previous_color = None
        try:
            process = subprocess.Popen(
                command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                stderr=log, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            for frame_no in frames:
                if self.cancelled:
                    return None
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_no)
                started = time.perf_counter()
                ok, frame = cap.read()
                decode_seconds += time.perf_counter() - started
                if not ok:
                    continue
                started = time.perf_counter()
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                base_style = (
                    0 if style_index == self.VINTAGE_PRESET_INDEX else style_index
                )
                color = self.apply_style(self._predict_lab(gray, base_style), base_style)
                if style_index == self.VINTAGE_PRESET_INDEX:
                    color = self.apply_style(color, 15)
                if previous_gray is not None:
                    magnitude = self._mean_motion_magnitude(previous_gray, gray)
                    alpha = 0.16 if magnitude > 1.5 else 0.06
                    color = cv2.addWeighted(
                        color, 1.0 - alpha, previous_color, alpha, 0
                    )
                if quality_mode == "Fast":
                    color = cv2.bilateralFilter(color, 3, 10, 10)
                elif quality_mode == "Quality":
                    color = cv2.bilateralFilter(color, 7, 24, 24)
                else:
                    color = cv2.bilateralFilter(color, 5, 18, 18)
                colorize_seconds += time.perf_counter() - started
                started = time.perf_counter()
                self._write_raw_frame(process.stdin, color)
                encode_seconds += time.perf_counter() - started
                previous_gray = gray
                previous_color = color
                completed += 1
            process.stdin.close()
            encode_started = time.perf_counter()
            return_code = process.wait(timeout=45)
            encode_seconds += time.perf_counter() - encode_started
            if return_code != 0 or completed == 0:
                self.last_calibration_warning = self._ffmpeg_error(log)
                return None
            encode_seconds = max(encode_seconds, 0.001)
            decode_seconds = max(decode_seconds, 0.001)
            colorize_seconds = max(colorize_seconds, 0.001)
            decode_fps = completed / decode_seconds
            colorize_fps = completed / colorize_seconds
            encode_fps = completed / encode_seconds
            seconds_per_frame = (
                1.0 / decode_fps + 1.0 / colorize_fps + 1.0 / encode_fps
            )
            chunk_size = max(
                self.MIN_CHUNK_SIZE,
                min(self.CHUNK_SIZE, int(round(6.0 / seconds_per_frame))),
            )
            safe_workers = self._worker_count(
                width, height, style_index, self._memory_available()
            )
            stage_times = (
                1.0 / decode_fps, 1.0 / colorize_fps, 1.0 / encode_fps
            )
            dominant_stage_share = max(stage_times) / sum(stage_times)
            measured_workers = max(1, int(math.ceil(safe_workers * dominant_stage_share)))
            return {
                "decode_fps": decode_fps,
                "colorize_fps": colorize_fps,
                "encode_fps": encode_fps,
                "chunk_size": chunk_size,
                "workers": min(safe_workers, measured_workers),
                "updated_at": time.time(),
            }
        except (OSError, ValueError, cv2.error, subprocess.SubprocessError) as exc:
            self.last_calibration_warning = str(exc)
            return None
        finally:
            cap.release()
            if process is not None:
                if process.stdin and not process.stdin.closed:
                    try:
                        process.stdin.close()
                    except BrokenPipeError:
                        pass
                if process.poll() is None:
                    try:
                        process.kill()
                    except OSError:
                        pass
                    process.wait()
            log.close()

    @staticmethod
    def _mean_motion_magnitude(previous_gray, gray):
        height, width = gray.shape
        scale = min(
            1.0,
            VideoColorizer.TEMPORAL_FLOW_MAX_SIDE / max(width, height),
        )
        flow_width = max(1, int(round(width * scale)))
        flow_height = max(1, int(round(height * scale)))
        if (flow_width, flow_height) != (width, height):
            previous_flow = cv2.resize(
                previous_gray, (flow_width, flow_height),
                interpolation=cv2.INTER_AREA,
            )
            current_flow = cv2.resize(
                gray, (flow_width, flow_height), interpolation=cv2.INTER_AREA
            )
        else:
            previous_flow = previous_gray
            current_flow = gray
        flow = cv2.calcOpticalFlowFarneback(
            previous_flow, current_flow, None, 0.5, 2, 15, 2, 5, 1.2, 0
        )
        scale_x = width / flow_width
        scale_y = height / flow_height
        magnitude = np.hypot(
            flow[:, :, 0] * scale_x, flow[:, :, 1] * scale_y
        )
        return float(np.mean(magnitude))

    TEMPORAL_CHROMA_STRENGTH = 0.85
    TEMPORAL_CUT_THRESHOLD = 30.0

    @staticmethod
    def _frame_edges(gray, cache=None):
        size = gray.shape
        if cache is not None and size in cache:
            return cache[size]
        edges = cv2.dilate(cv2.Canny(gray, 35, 75), np.ones((3, 3), np.uint8))
        if cache is not None:
            cache[size] = edges
        return edges

    @staticmethod
    def _temporal_chroma_blend(previous_gray, gray, previous_color, color,
                               strength=None, edge_cache=None):
        """Keep colors steady between frames: the previous frame's chroma is
        motion-compensated onto this frame with optical flow and blended in
        wherever the picture matches (same object). Luminance and detail always
        come from the current frame; scene cuts and unmatched areas keep the
        new color untouched."""
        strength = VideoColorizer.TEMPORAL_CHROMA_STRENGTH if strength is None else strength
        if strength <= 0:
            return color
        if float(np.mean(cv2.absdiff(gray, previous_gray))) > VideoColorizer.TEMPORAL_CUT_THRESHOLD:
            return color
        height, width = gray.shape
        scale = min(1.0, VideoColorizer.TEMPORAL_FLOW_MAX_SIDE / max(width, height))
        fw, fh = max(1, int(round(width * scale))), max(1, int(round(height * scale)))
        # Everything except the final add runs at flow resolution: chroma is smooth, so the blend is computed
        # small and only its correction is upsampled onto the full-resolution current frame.
        small_cur = cv2.resize(gray, (fw, fh), interpolation=cv2.INTER_AREA)
        small_prev = cv2.resize(previous_gray, (fw, fh), interpolation=cv2.INTER_AREA)
        flow = cv2.calcOpticalFlowFarneback(
            small_cur, small_prev, None, 0.5, 3, 15, 3, 5, 1.2, 0
        )
        grid_x, grid_y = VideoColorizer._flow_grid(fw, fh)
        map_x, map_y = grid_x + flow[:, :, 0], grid_y + flow[:, :, 1]
        prev_lab = cv2.cvtColor(cv2.resize(previous_color, (fw, fh), interpolation=cv2.INTER_AREA),
                                cv2.COLOR_BGR2LAB)
        warped_lab = cv2.remap(prev_lab, map_x, map_y, cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_REPLICATE)
        warped_gray = cv2.remap(small_prev, map_x, map_y, cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_REPLICATE)
        error = cv2.GaussianBlur(
            cv2.absdiff(warped_gray, small_cur).astype(np.float32), (0, 0), max(1.0, 3.0 * scale)
        )
        cur_lab = cv2.cvtColor(color, cv2.COLOR_BGR2LAB)
        small_ab = cv2.cvtColor(cv2.resize(color, (fw, fh), interpolation=cv2.INTER_AREA),
                                cv2.COLOR_BGR2LAB)[:, :, 1:].astype(np.float32)
        difference = warped_lab[:, :, 1:].astype(np.float32) - small_ab
        cur_texture = small_cur.astype(np.float32) - cv2.blur(small_cur.astype(np.float32), (9, 9))
        prev_texture = small_prev.astype(np.float32) - cv2.blur(small_prev.astype(np.float32), (9, 9))
        warped_texture = cv2.remap(prev_texture, map_x, map_y, cv2.INTER_LINEAR)
        valid = ((map_x >= 0) & (map_x <= fw - 1) & (map_y >= 0) & (map_y <= fh - 1) &
                 (np.abs(cur_texture - warped_texture) <= 8) &
                 (np.hypot(difference[:, :, 0], difference[:, :, 1]) <= 55))
        edges = VideoColorizer._frame_edges(small_cur, edge_cache)
        valid &= edges == 0
        weight = np.clip(1.0 - error / 26.0, 0.0, 1.0) * strength * valid
        valid &= weight > 0
        delta = difference * weight[:, :, None]
        if (fw, fh) != (width, height):
            delta = cv2.resize(delta, (width, height), interpolation=cv2.INTER_LINEAR)
            valid = cv2.resize(valid.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST) > 0
        full_edges = VideoColorizer._frame_edges(gray, edge_cache)
        valid &= full_edges == 0
        cur_lab[:, :, 1:] = np.clip(cur_lab[:, :, 1:] + delta, 0, 255).astype(np.uint8)
        result = cv2.cvtColor(cur_lab, cv2.COLOR_LAB2BGR)
        result[~valid] = color[~valid]
        return result

    @staticmethod
    def _stable_color_blend(previous_gray, gray, previous_color, color, edge_cache=None):
        """Stabilize only forward/backward-consistent motion away from edges."""
        if (previous_gray is None or previous_gray.shape != gray.shape or
                previous_color.shape != color.shape or
                float(cv2.absdiff(gray, previous_gray).mean()) > 28):
            return color
        from garment_masks import IncompleteClothingRepair
        height, width = gray.shape
        scale = min(1.0, 640.0 / max(height, width))
        size = (max(1, round(width * scale)), max(1, round(height * scale)))
        cur = cv2.resize(gray, size, interpolation=cv2.INTER_AREA)
        prev = cv2.resize(previous_gray, size, interpolation=cv2.INTER_AREA)
        mx, my, valid = IncompleteClothingRepair._motion_maps(prev, cur)
        cur_texture = cur.astype(np.float32) - cv2.blur(cur.astype(np.float32), (9, 9))
        prev_texture = prev.astype(np.float32) - cv2.blur(prev.astype(np.float32), (9, 9))
        valid &= np.abs(cur_texture - cv2.remap(prev_texture, mx, my, cv2.INTER_LINEAR)) <= 5
        edge = VideoColorizer._frame_edges(cur, edge_cache)
        valid &= edge == 0
        valid = cv2.erode(valid.astype(np.uint8), np.ones((3, 3), np.uint8))
        if not np.any(valid):
            return color
        old_lab = cv2.cvtColor(cv2.resize(previous_color, size, interpolation=cv2.INTER_AREA),
                               cv2.COLOR_BGR2LAB)
        old_lab = cv2.remap(old_lab, mx, my, cv2.INTER_LINEAR)
        current_small = cv2.cvtColor(cv2.resize(color, size, interpolation=cv2.INTER_AREA),
                                     cv2.COLOR_BGR2LAB)
        # Adjust chroma for brightness changes, but never import an unrelated color.
        old_ab = (old_lab[:, :, 1:].astype(np.float32) - 128) * np.clip(
            current_small[:, :, 0].astype(np.float32) /
            np.maximum(old_lab[:, :, 0].astype(np.float32), 1), .75, 1.25)[:, :, None]
        current_ab = current_small[:, :, 1:].astype(np.float32) - 128
        delta = old_ab - current_ab
        valid &= (np.sqrt(delta[:, :, 0] ** 2 + delta[:, :, 1] ** 2) <= 55).astype(np.uint8)
        weight = np.clip(cv2.distanceTransform(valid, cv2.DIST_L2, 3) / 3, 0, 1) * .9
        delta *= weight[:, :, None]
        if size != (width, height):
            delta = cv2.resize(delta, (width, height), interpolation=cv2.INTER_LINEAR)
            valid = cv2.resize(valid, (width, height), interpolation=cv2.INTER_NEAREST)
        full_edges = VideoColorizer._frame_edges(gray, edge_cache)
        valid &= (full_edges == 0).astype(np.uint8)
        lab = cv2.cvtColor(color, cv2.COLOR_BGR2LAB)
        lab[:, :, 1:] = np.clip(lab[:, :, 1:].astype(np.float32) + delta, 0, 255).astype(np.uint8)
        result = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        result[valid == 0] = color[valid == 0]
        return result

    @staticmethod
    def _inpaint_small_color_gaps(gray, color, edge_cache=None):
        """Fill small neutral holes only when their surrounding surface agrees."""
        height, width = gray.shape
        scale = min(1.0, 640.0 / max(height, width))
        size = (max(1, round(width * scale)), max(1, round(height * scale)))
        small = cv2.resize(color, size, interpolation=cv2.INTER_AREA)
        light = cv2.resize(gray, size, interpolation=cv2.INTER_AREA)
        lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB)
        ab = lab[:, :, 1:].astype(np.float32) - 128
        magnitude = np.sqrt(ab[:, :, 0] ** 2 + ab[:, :, 1] ** 2)
        neutral = ((magnitude <= 6) & (lab[:, :, 0] >= 20) & (lab[:, :, 0] <= 210)).astype(np.uint8)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(neutral, 8)
        corrections = np.zeros((*light.shape, 2), np.float32)
        mask = np.zeros(light.shape, np.uint8)
        edges = VideoColorizer._frame_edges(light, edge_cache)
        for index in range(1, count):
            x, y, w, h, area = stats[index]
            if area < 12 or area > 2000 or w > 70 or h > 70:
                continue
            if x < 3 or y < 3 or x + w + 3 >= size[0] or y + h + 3 >= size[1]:
                continue
            ys, xs = slice(y - 3, y + h + 3), slice(x - 3, x + w + 3)
            hole = (labels[ys, xs] == index)
            ring = (cv2.dilate(hole.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0) & ~hole
            if not np.any(ring) or np.any(edges[ys, xs][hole | ring]):
                continue
            rim_ab = ab[ys, xs][ring]
            if np.mean(np.linalg.norm(rim_ab, axis=1) >= 8) < .85:
                continue
            target = np.median(rim_ab, axis=0)
            if np.percentile(np.linalg.norm(rim_ab - target, axis=1), 85) > 5:
                continue
            if abs(float(np.median(light[ys, xs][hole])) -
                   float(np.median(light[ys, xs][ring]))) > 8:
                continue
            mask[ys, xs][hole] = 1
            corrections[ys, xs][hole] = target - ab[ys, xs][hole]
        if not np.any(mask):
            return color
        alpha = np.clip(cv2.distanceTransform(mask, cv2.DIST_L2, 3) / 3, 0, 1)
        corrections *= alpha[:, :, None]
        if size != (width, height):
            corrections = cv2.resize(corrections, (width, height), interpolation=cv2.INTER_LINEAR)
            mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)
        full_lab = cv2.cvtColor(color, cv2.COLOR_BGR2LAB)
        full_ab = full_lab[:, :, 1:].astype(np.float32) - 128
        mask &= (VideoColorizer._frame_edges(gray, edge_cache) == 0)
        mask &= (np.hypot(full_ab[:, :, 0], full_ab[:, :, 1]) <= 8).astype(np.uint8)
        full_lab[:, :, 1:] = np.clip(full_lab[:, :, 1:].astype(np.float32) + corrections, 0, 255).astype(np.uint8)
        result = cv2.cvtColor(full_lab, cv2.COLOR_LAB2BGR)
        result[mask == 0] = color[mask == 0]
        return result

    _flow_grids = {}

    @staticmethod
    def _flow_grid(width, height):
        key = (width, height)
        grid = VideoColorizer._flow_grids.get(key)
        if grid is None:
            grid = np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32))
            VideoColorizer._flow_grids = {key: grid}
        return grid

    SCENE_LOCK_RATE = 0.08
    SCENE_LOCK_MAX_SHIFT = 7.0

    @staticmethod
    def _scene_chroma_lock(state, previous_gray, gray, color, anchor=None):
        """Hold the shot's overall color steady: each frame's average chroma is pulled toward a slow running
        average of the shot (reset at cuts), so motion scenes cannot pump the whole picture's color in and out.
        Only a/b move; luminance and detail are untouched."""
        cut = previous_gray is None or float(np.mean(cv2.absdiff(gray, previous_gray))) > VideoColorizer.TEMPORAL_CUT_THRESHOLD
        lab = cv2.cvtColor(color, cv2.COLOR_BGR2LAB)
        sample = lab[::4, ::4, 1:]
        mean = sample.reshape(-1, 2).mean(axis=0, dtype=np.float64).astype(np.float32)
        if cut or state.get("ema") is None:
            state["ema"] = mean if anchor is None else np.asarray(anchor, np.float32)
            if anchor is None:
                return color
        target = state["ema"] if anchor is None else 0.7 * np.asarray(anchor, np.float32) + 0.3 * state["ema"]
        shift = np.clip(target - mean, -VideoColorizer.SCENE_LOCK_MAX_SHIFT,
                        VideoColorizer.SCENE_LOCK_MAX_SHIFT) * 0.85
        state["ema"] = state["ema"] * (1.0 - VideoColorizer.SCENE_LOCK_RATE) + (mean + shift) * VideoColorizer.SCENE_LOCK_RATE
        lab = cv2.add(lab, (0.0, float(shift[0]), float(shift[1]), 0.0))
        return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    def build_scene_memory(self, model_index, style_index, phase_cb=None, scene_plan=None):
        """Walk the scenes in order, colorize each scene's key frame and remember its place, tones and people so
        later scenes showing the same thing are matched to the first appearance."""
        from scene_memory import SceneMemory
        self.scene_guides, self._scene_starts = {}, []
        scenes = [s for s in self.scenes
                  if isinstance(s.representative, np.ndarray) and s.representative.size]
        if not scenes:
            return
        memory = SceneMemory(track_clothing=False)
        for number, scene in enumerate(scenes, 1):
            if self.cancelled:
                return
            if phase_cb:
                phase_cb(f"Learning scene colors ({number}/{len(scenes)} scenes)")
            if scene_plan:
                from scene_plan import look_for
                if look_for(scene_plan, scene.start_frame):
                    continue
            rep = scene.representative
            color = self.colorize_neural_frame(rep, model_index)
            color = self.apply_finishing(self.apply_style(color, style_index))
            gray = cv2.cvtColor(rep, cv2.COLOR_BGR2GRAY)
            self.scene_guides[scene.index] = memory.observe(gray, color)
        self._scene_starts = sorted((s.start_frame, s.index) for s in scenes)

    def _scene_guide_for(self, frame_no):
        starts = getattr(self, "_scene_starts", None)
        if not starts:
            return None
        import bisect
        pos = bisect.bisect_right(starts, (frame_no, float("inf"))) - 1
        if pos < 0:
            return None
        scene_start, index = starts[pos]
        scene = next((s for s in self.scenes if s.index == index), None)
        if scene is None or frame_no > scene.end_frame:
            return None
        return self.scene_guides.get(index)

    @staticmethod
    def _resize_output_frame(frame, width, height):
        if frame.shape[1] == width and frame.shape[0] == height:
            return frame
        return cv2.resize(frame, (width, height), interpolation=cv2.INTER_CUBIC)

    @staticmethod
    def _write_raw_frame(pipe, frame):
        if frame.flags.c_contiguous:
            pipe.write(memoryview(frame).cast("B"))
        else:
            pipe.write(frame.tobytes())

    @staticmethod
    def _stop_prefetch(scope):
        stopper, thread = scope.get("stop_prefetch"), scope.get("producer")
        if stopper is not None:
            stopper.set()
        if thread is not None:
            thread.join()

    def _encode_chunk(self, input_path, start_frame, end_frame, chunk_path,
                      ffmpeg, width, height, fps, style_index, model_index, encoder,
                      video_bitrate, encoder_threads, guided_correction=None,
                      object_guides=None,
                      quality_mode="Balanced", work=None, frame_cb=None,
                      scene_look=None, warmup_floor=0, stable_color=False):
        decode = self._open_capture(input_path)
        if not decode.isOpened():
            raise RuntimeError("Could not open input video for a chunk.")
        scene_start = 0
        for scene in self.scenes:
            if scene.start_frame <= start_frame <= scene.end_frame:
                scene_start = scene.start_frame
                break
        first_frame = max(scene_start, warmup_floor, start_frame - 12)
        decode.set(cv2.CAP_PROP_POS_FRAMES, first_frame)
        log = tempfile.TemporaryFile()
        partial_path = work.reserve(os.path.basename(chunk_path) + ".partial.mkv")
        command = [
            ffmpeg, "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
            "-pix_fmt", "bgr24", "-s", f"{width}x{height}", "-r", str(fps),
            "-i", "pipe:0", "-an", "-c:v", encoder,
        ]
        command += self._encoder_options(encoder, video_bitrate)
        if not (encoder.endswith("_nvenc") or encoder.endswith("_qsv")
                or encoder.endswith("_amf")):
            command += ["-threads", str(encoder_threads)]
        output_pixel_format = "bgr0" if encoder == "ffv1" else "yuv420p"
        command += ["-pix_fmt", output_pixel_format, partial_path]
        process = subprocess.Popen(
            command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
            stderr=log, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        previous_gray = None
        previous_color = None
        lock_state = {}
        memory_state = {}
        observations = []
        output_count = 0
        frame_no = first_frame
        try:
            # Decoding and neural colorizing (GPU) run one stage ahead of the sequential post-processing and
            # encoding below, so the GPU and the CPU work at the same time instead of taking turns.
            prefetch = queue.Queue(maxsize=3)
            stop_prefetch = threading.Event()

            def produce():
                try:
                    count = first_frame
                    last_source, last_prediction, last_gray = None, None, None
                    while count < end_frame and not stop_prefetch.is_set() and not self.cancelled:
                        ok, source = decode.read()
                        if not ok:
                            break
                        if last_source is None or not np.array_equal(source, last_source):
                            last_gray = cv2.cvtColor(source, cv2.COLOR_BGR2GRAY)
                            last_prediction = self.colorize_neural_frame(source, model_index)
                            last_source = source
                        # The consumer can edit its image; never expose the cached prediction itself.
                        item = (last_gray, last_prediction.copy())
                        while not stop_prefetch.is_set():
                            try:
                                prefetch.put(item, timeout=0.2)
                                break
                            except queue.Full:
                                pass
                        count += 1
                    item = None
                except Exception as exc:
                    item = exc
                while not stop_prefetch.is_set():
                    try:
                        prefetch.put(item, timeout=0.2)
                        return
                    except queue.Full:
                        pass

            producer = threading.Thread(target=produce, daemon=True)
            producer.start()
            while frame_no < end_frame and not self.cancelled:
                item = prefetch.get()
                if item is None:
                    break
                if isinstance(item, Exception):
                    raise item
                gray, color = item
                color = self.apply_style(color, style_index, chroma_gain=(
                    scene_look["chroma_gain"] if scene_look else self.chroma_gain))
                color = self._reduce_warm_cast(color, (
                    scene_look["warm_cast_reduction"] if scene_look
                    else getattr(self, "warm_cast_reduction", 0.0)),
                    use_cuda=self.neural_runtime_for_model(model_index).device == "cuda")
                color = self._apply_brightness(color, getattr(self, "brightness", 0))
                color = self._apply_object_guidance(gray, color, object_guides)
                color = self._apply_guided_corrections(
                    gray, color, guided_correction
                )
                color = self._resize_output_frame(color, width, height)
                guide = self._scene_guide_for(frame_no)
                color = self._scene_chroma_lock(
                    lock_state, previous_gray, gray, color,
                    guide["anchor"] if guide and guide.get("remembered_place") else None)
                if guide:
                    from scene_memory import apply_guide
                    color = apply_guide(color, gray, guide, memory_state, frame_no)
                edge_cache = {}
                if stable_color or model_index == self.STABLE_COLOR_MODEL_INDEX:
                    if previous_gray is not None:
                        color = self._temporal_chroma_blend(
                            previous_gray, gray, previous_color, color, edge_cache=edge_cache)
                    color = self._stable_color_blend(
                        previous_gray, gray, previous_color, color, edge_cache=edge_cache)
                elif previous_gray is not None:
                    color = self._temporal_chroma_blend(
                        previous_gray, gray, previous_color, color, edge_cache=edge_cache
                    )
                color = self._inpaint_small_color_gaps(gray, color, edge_cache=edge_cache)
                if quality_mode == "Fast":
                    color = cv2.bilateralFilter(color, 3, 10, 10)
                elif quality_mode == "Quality":
                    color = cv2.bilateralFilter(color, 7, 24, 24)
                else:
                    color = cv2.bilateralFilter(color, 5, 18, 18)
                if frame_no >= start_frame:
                    self._write_raw_frame(process.stdin, color)
                    output_count += 1
                    if frame_cb:
                        frame_cb(color, frame_no + 1)
                    if output_count % 30 == 0:
                        small_gray = cv2.resize(gray, (160, 90), interpolation=cv2.INTER_AREA)
                        small_color = cv2.resize(color, (160, 90), interpolation=cv2.INTER_AREA)
                        observations.append((small_gray, small_color))
                previous_gray = gray
                previous_color = color
                frame_no += 1
        except Exception:
            self._stop_prefetch(locals())
            if process.stdin and not process.stdin.closed:
                try:
                    process.stdin.close()
                except BrokenPipeError:
                    pass
            process.wait()
            decode.release()
            log.close()
            raise
        finally:
            self._stop_prefetch(locals())
            decode.release()
            if process.stdin and not process.stdin.closed:
                try:
                    process.stdin.close()
                except BrokenPipeError:
                    pass
        return_code = process.wait()
        error_text = self._ffmpeg_error(log)
        log.close()
        if self.cancelled:
            return None
        if return_code != 0:
            raise RuntimeError(error_text or f"FFmpeg failed while encoding {chunk_path}.")
        if output_count != end_frame - start_frame:
            raise RuntimeError(
                f"Decoded {output_count} frames for chunk, expected {end_frame - start_frame}."
            )
        work.promote(partial_path, chunk_path)
        return output_count, observations

    def _encode_scene_chunk(self, args, look, warmup_floor, stable_color=False):
        runtime = self.neural_runtime_for_model(args[9])
        previous = runtime.low_light_enabled
        if look is not None:
            runtime.low_light_enabled = look["low_light"]
        try:
            return self._encode_chunk(*args, scene_look=look, warmup_floor=warmup_floor,
                                      stable_color=stable_color)
        finally:
            runtime.low_light_enabled = previous

    def process_video(self, input_path, output_path, style_index, codec, size_gb=4,
                      progress_cb=None, finished_cb=None, quality_mode="Balanced",
                      max_frames=None, phase_cb=None, model_index=None,
                      frame_cb=None, garment_model_paths=None, scene_plan=None,
                      scene_plan_source=None, auto_review=False, repair_incomplete=True,
                      repair_model_paths=None):
        started_at = time.perf_counter()
        available_memory_start = self._memory_available()
        work = None
        colorization_verified = False
        result_path = output_path
        try:
            if max_frames is None:
                title = os.path.splitext(os.path.basename(scene_plan_source or input_path))[0]
                extension = os.path.splitext(output_path)[1]
                output_path, _ = colorized_output_paths(
                    os.path.join(os.path.dirname(output_path), title + extension))
                result_path = output_path
            if garment_model_paths:
                logger.info("Clothing correction is repair-only; ignoring legacy colorization model paths.")
            cleanup_errors = cleanup_stale(self.learner.learned_dir)
            if phase_cb:
                phase_cb("Preparing video processing")
            if quality_mode not in ("Fast", "Balanced", "Quality"):
                raise ValueError("Quality mode must be Fast, Balanced, or Quality.")
            if not isinstance(style_index, int) or not 0 <= style_index < len(self.STYLES):
                raise ValueError("Choose one of the 20 color variations.")
            if self.guided_corrections:
                input_digest = self._file_sha256(input_path, cancel_check=lambda: self.cancelled)
            if self.guided_corrections:
                if not self.scene_source_digest or input_digest != self.scene_source_digest:
                    raise RuntimeError("The input video changed since scene corrections were made. "
                                       "Scan it again before applying them.")
            runtime = self.neural_runtime_for_model(model_index)
            runtime_status = runtime.status()
            if not runtime_status.get("sha256_verified"):
                raise RuntimeError(
                    "{} is not installed or failed verification. Install the selected "
                    "checkpoint before processing.".format(runtime_status["model"])
                )
            cap = self._open_capture(input_path)
            if not cap.isOpened():
                raise RuntimeError("Could not open input video.")
            fps = cap.get(cv2.CAP_PROP_FPS) or 24
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            cap.release()
            if scene_plan:
                from scene_plan import validate
                plan_source = scene_plan_source or input_path
                source_digest = (input_digest if self.guided_corrections and
                                 os.path.abspath(plan_source) == os.path.abspath(input_path)
                                 else self._file_sha256(plan_source, cancel_check=lambda: self.cancelled))
                scanned_total = (self.all_scene_ranges[-1].end_frame + 1
                                 if self.all_scene_ranges else 0)
                validate(scene_plan, source_digest, fps, scanned_total, self.all_scene_ranges)
                if not scene_plan["ranges"]:
                    scene_plan = None
                else:
                    total = scanned_total
                    if os.path.abspath(plan_source) != os.path.abspath(input_path):
                        from scene_plan import verify_matching_timeline
                        if phase_cb:
                            phase_cb("Verifying restored video against the reviewed source")
                        verify_matching_timeline(plan_source, input_path, fps, total, progress_cb,
                                                 lambda: self.cancelled, self._open_capture)
                    from scene_classifier import LOOKS
                    for look_name in sorted({item["look"] for item in scene_plan["ranges"]}):
                        planned_runtime = self.neural_runtime_for_model(LOOKS[look_name]["model_index"])
                        planned_status = planned_runtime.status()
                        if not planned_status.get("sha256_verified"):
                            raise RuntimeError("{} is required by the scene plan but is not installed or verified."
                                               .format(planned_status["model"]))
            if max_frames is not None:
                total = min(total, max(1, int(max_frames)))
            duration = total / fps if fps else 0
            if total <= 0 or w <= 0 or h <= 0:
                raise RuntimeError("Input video has no readable frames or valid dimensions.")
            ffmpeg = shutil.which("ffmpeg")
            if not ffmpeg:
                raise RuntimeError("FFmpeg was not found. Install FFmpeg and restart.")
            ffprobe = shutil.which("ffprobe")
            source_probe = self._probe_media(ffprobe, input_path)
            source_summary = self._stream_summary(source_probe)
            if not source_summary.get("probe_available"):
                source_summary["warning"] = (
                    "ffprobe is unavailable; stream preservation cannot be independently verified."
                )

            memory_available = self._memory_available()
            estimated_working_set = max(128 * 1024 ** 2, w * h * 32)
            if memory_available is not None and memory_available < estimated_working_set:
                raise RuntimeError(
                    "Not enough available RAM for a safe frame-processing buffer. "
                    "Close other memory-heavy applications and retry. The program "
                    "does not change Windows virtual-memory settings."
                )

            codec_key = str(codec).upper()
            encoder = self._select_encoder(ffmpeg, codec_key)
            if encoder == "ffv1" and os.path.splitext(output_path)[1].lower() not in (".mkv", ".avi"):
                raise RuntimeError("FFV1 output requires an MKV or AVI container.")

            work = VideoWork(self.learner.learned_dir, output_path)
            chunks_dir = work.directory

            stable_color = model_index == self.STABLE_COLOR_MODEL_INDEX
            # Keep memory continuous between treatment boundaries; it still resets at cuts.
            ranges = self._chunk_ranges(total, max(1, total) if stable_color else self.CHUNK_SIZE,
                                        scene_plan)

            workers = self._parallel_chunk_workers(
                runtime, model_index, memory_available, estimated_working_set, scene_plan)
            encoder_threads = max(1, self.encoder_threads // workers)
            video_bitrate = None
            if 2 <= float(size_gb) <= 10 and encoder != "ffv1":
                target_bits = float(size_gb) * 1024 ** 3 * 8
                video_bitrate = max(300000, int(target_bits / max(duration, 1) - 192000))

            if self.scenes:
                if phase_cb:
                    phase_cb(f"Found {len(self.scenes)} scenes - learning their colors")
                if scene_plan:
                    self.build_scene_memory(model_index, style_index, phase_cb, scene_plan)
                else:
                    self.build_scene_memory(model_index, style_index, phase_cb)
            finished_frames = 0
            if phase_cb:
                phase_cb("Processing video frames")
            if progress_cb:
                progress_cb(finished_frames, total)

            next_index = 0
            pending = {}
            chunk_progress = {}
            chunk_progress_lock = threading.Lock()
            last_cpu_sample = 0.0
            active_worker_limit = workers
            with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="colorizer") as pool:
                while next_index < len(ranges) or pending:
                    if self.cancelled:
                        for future in pending:
                            future.cancel()
                        break
                    now = time.monotonic()
                    if now - last_cpu_sample >= 1.0:
                        last_cpu_sample = now
                        try:
                            import psutil
                            system_cpu = psutil.cpu_percent(interval=None)
                            if system_cpu >= 90:
                                active_worker_limit = 1
                            elif system_cpu >= 80:
                                active_worker_limit = max(1, (workers + 1) // 2)
                            else:
                                active_worker_limit = workers
                        except ImportError:
                            active_worker_limit = workers
                    while (next_index < len(ranges)
                           and len(pending) < active_worker_limit):
                        available_now = self._memory_available()
                        if available_now is not None and available_now < estimated_working_set:
                            raise RuntimeError(
                                "Available memory fell below the safe processing threshold. "
                                "Close other memory-heavy applications and start the job again."
                            )
                        start_frame, end_frame = ranges[next_index]
                        chunk_path = os.path.join(chunks_dir, f"chunk_{next_index:06d}.mkv")
                        scene_index = None
                        for scene in self.scenes:
                            if scene.start_frame <= start_frame <= scene.end_frame:
                                scene_index = scene.index
                                break
                        def chunk_frame_cb(frame, number, chunk_index=next_index,
                                           chunk_start=start_frame):
                            with chunk_progress_lock:
                                chunk_progress[chunk_index] = number - chunk_start
                                show_frame = chunk_index == min(chunk_progress, default=chunk_index)
                            if frame_cb and show_frame:
                                frame_cb(frame, number, total)
                        with chunk_progress_lock:
                            chunk_progress[next_index] = 0
                        if scene_plan:
                            from scene_plan import boundaries as plan_boundaries, look_for
                            look = look_for(scene_plan, start_frame)
                            chosen_model = look["model_index"] if look else model_index
                            chosen_style = look["style_index"] if look else style_index
                            floor = max(boundary for boundary in plan_boundaries(scene_plan, total)
                                        if boundary <= start_frame)
                            args = (input_path, start_frame, end_frame, chunk_path, ffmpeg,
                                    w, h, fps, chosen_style, chosen_model, encoder,
                                    video_bitrate, encoder_threads, self.guided_corrections.get(scene_index),
                                    self.object_guides.get(scene_index), quality_mode, work, chunk_frame_cb)
                            future = pool.submit(self._encode_scene_chunk, args, look, floor,
                                                 stable_color)
                        else:
                            future = pool.submit(
                                self._encode_chunk, input_path, start_frame, end_frame,
                                chunk_path, ffmpeg, w, h, fps, style_index, model_index, encoder,
                                video_bitrate, encoder_threads,
                                self.guided_corrections.get(scene_index),
                                self.object_guides.get(scene_index), quality_mode, work,
                                chunk_frame_cb,
                            )
                        pending[future] = next_index
                        next_index += 1
                    if not pending:
                        break
                    done, _ = wait(pending, timeout=1.0, return_when=FIRST_COMPLETED)
                    if progress_cb:
                        with chunk_progress_lock:
                            in_flight = sum(chunk_progress.values())
                        progress_cb(min(finished_frames + in_flight, total), total)
                    for future in done:
                        chunk_index = pending.pop(future)
                        with chunk_progress_lock:
                            chunk_progress.pop(chunk_index, None)
                        result = future.result()
                        if result is None:
                            continue
                        frame_count, observations = result
                        finished_frames += frame_count
                        for gray_sample, color_sample in observations:
                            self.learner.observe(gray_sample, color_sample)
                        if progress_cb:
                            with chunk_progress_lock:
                                in_flight = sum(chunk_progress.values())
                            progress_cb(min(finished_frames + in_flight, total), total)

            if self.cancelled:
                raise RuntimeError(
                    "Processing cancelled. Start the job again to retry."
                )

            if phase_cb:
                phase_cb("Combining video and audio")
            concat_path = work.reserve("concat.txt")
            with open(concat_path, "w", encoding="utf-8") as concat_file:
                for chunk_index in range(len(ranges)):
                    chunk_path = os.path.join(chunks_dir, f"chunk_{chunk_index:06d}.mkv")
                    if not os.path.isfile(chunk_path):
                        raise RuntimeError(f"Missing completed chunk {chunk_index + 1}.")
                    concat_file.write("file " + self._concat_quote(chunk_path) + "\n")
            source_types = [
                stream.get("codec_type", "unknown")
                for stream in (source_probe or {}).get("streams", [])
            ]
            source_type_counts = {
                stream_type: source_types.count(stream_type)
                for stream_type in set(source_types)
            }
            mux_options = [
                [
                    "-map", "1:a?", "-map", "1:s?", "-map_metadata", "1",
                    "-map_metadata:s:v:0", "1:s:v:0", "-map_chapters", "1",
                    "-c:v", "copy", "-c:a", "copy", "-c:s", "copy",
                ],
                [
                    "-map", "1:a?", "-map", "1:s?", "-map_metadata", "1",
                    "-map_metadata:s:v:0", "1:s:v:0", "-map_chapters", "1",
                    "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-c:s", "copy",
                ],
                [
                    "-map", "1:a?", "-map_metadata", "1",
                    "-map_metadata:s:v:0", "1:s:v:0", "-map_chapters", "1",
                    "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
                ],
            ]
            mux_choice = None
            with tempfile.TemporaryFile() as final_log:
                for mux_choice, options in enumerate(mux_options):
                    final_log.seek(0)
                    final_log.truncate()
                    command = [
                        ffmpeg, "-y", "-f", "concat", "-safe", "0", "-i",
                        concat_path, "-i", input_path, "-map", "0:v:0",
                    ] + options + [
                        "-t", str(duration), "-movflags", "+faststart", output_path,
                    ]
                    return_code = subprocess.call(
                        command, stdout=subprocess.DEVNULL, stderr=final_log,
                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                    )
                    if return_code == 0:
                        break
                if return_code != 0:
                    error_text = self._ffmpeg_error(final_log)
                    raise RuntimeError(error_text or f"Final mux failed with code {return_code}.")

            garment_frames = None

            if phase_cb:
                phase_cb("Checking output video")
            output_probe = self._probe_media(ffprobe, output_path)
            output_summary = self._stream_summary(output_probe)
            output_types = [
                stream.get("codec_type", "unknown")
                for stream in (output_probe or {}).get("streams", [])
            ]
            warnings = list(cleanup_errors)
            if source_summary.get("warning"):
                warnings.append(source_summary["warning"])
            if source_summary.get("cadence") == "variable cadence suspected":
                warnings.append(
                    "Variable-frame-rate input was processed and exported at a constant "
                    "frame rate; original per-frame timestamps were not retained."
                )
            output_type_counts = {
                stream_type: output_types.count(stream_type)
                for stream_type in set(output_types)
            }
            for stream_type in ("audio", "subtitle", "data", "attachment"):
                lost_count = source_type_counts.get(stream_type, 0) - output_type_counts.get(stream_type, 0)
                if lost_count > 0:
                    warnings.append(
                        "%d %s stream(s) were not present in the output."
                        % (lost_count, stream_type)
                    )
            input_metadata = source_summary.get("metadata", {})
            output_metadata = output_summary.get("metadata", {})
            missing_metadata = sorted(
                key for key in input_metadata if key not in output_metadata
            )
            if missing_metadata:
                warnings.append(
                    "Some source container metadata tags were not retained: "
                    + ", ".join(missing_metadata)
                )
            if source_summary.get("rotation") and not output_summary.get("rotation"):
                warnings.append(
                    "Source rotation metadata was not retained; verify orientation because "
                    "the decoded frames may already include the rotation."
                )
            if mux_choice == 1:
                warnings.append("Audio was transcoded to AAC because stream-copy muxing failed.")
            elif mux_choice == 2 and "subtitle" in source_types:
                warnings.append(
                    "Audio was transcoded to AAC and subtitles were omitted after mux compatibility failures."
                )
            if not output_summary.get("probe_available"):
                if max_frames is None:
                    raise RuntimeError(
                        "Cannot verify output media. The unverified colorized video remains at: "
                        + output_path
                    )
                warnings.append("Output stream verification was unavailable (ffprobe not found).")
            elif "video" not in output_types:
                raise RuntimeError("The output could not be verified: no video stream was found.")

            if self.cancelled:
                raise RuntimeError("Processing cancelled.")
            colorization_verified = bool(output_summary.get("probe_available"))
            colorized_summary = output_summary
            if phase_cb and max_frames is None:
                phase_cb("Colorized video saved")
            if output_summary.get("probe_available"):
                try:
                    work.close(cleanup=True)
                except (OSError, ValueError, RuntimeError) as exc:
                    warnings.append("Could not remove temporary video files: " + str(exc))
                finally:
                    work = None
            else:
                work.close(cleanup=False)
                work = None
                warnings.append(
                    "Temporary video files were kept because the output could not "
                    "be verified; cleanup will be retried on the next launch."
                )

            elapsed = max(time.perf_counter() - started_at, 0.001)
            chosen_name = self.STYLES[style_index]
            model_choice = (
                runtime_status["model"]
                + " neural model with variation "
                + chosen_name
                + " and scene-guarded optical-flow temporal blending"
            )
            diagnostics = {
                "input": source_summary,
                "output": output_summary,
                "frames_processed": total,
                "processing_fps": round(total / elapsed, 3),
                "elapsed_seconds": round(elapsed, 3),
                "source_nominal_fps": round(float(fps), 6),
                "quality_mode": quality_mode,
                "style": chosen_name,
                "model": model_choice,
                "model_index": model_index,
                "variation_index": style_index,
                "model_fallback": (
                    "No automatic fallback; missing/invalid model weights or inference "
                    "errors are reported."
                ),
                "guided_corrections": {
                    "scene_indices": sorted(int(index) for index in self.guided_corrections),
                    "fallback_policy": (
                        "A correction is skipped when optical-flow frame mismatch is "
                        "too large or its warped mask is empty."
                    ),
                },
                "garment_frames_changed": garment_frames,
                "saved_outputs": [result_path],
                "automatic_color_review": {
                    "enabled": False,
                    "report": None,
                    "repair_workers": None,
                },
                "inline_color_repair": (
                    "Motion-matched chroma blending and conservative small-gap filling "
                    "during frame processing; no separate post-processing scan."
                ),
                "encoder": encoder,
                "encoder_attempts": getattr(self, "encoder_selection_details", {}),
                "encoder_selection": (
                    "hardware encoder" if encoder.endswith(("_nvenc", "_qsv", "_amf"))
                    else "software / CPU encoder"
                ),
                "mux_mode": (
                    "video, audio, subtitles copied"
                    if mux_choice == 0 else
                    "audio transcoded to AAC; subtitles copied"
                    if mux_choice == 1 else
                    "audio transcoded to AAC; subtitles omitted if present"
                ),
                "available_memory_start_bytes": available_memory_start,
                "available_memory_end_bytes": self._memory_available(),
                "cpu_thread_limit": self.cpu_thread_limit,
                "inference_threads": self.inference_threads,
                "workers": workers,
                "encoder_threads_per_worker": encoder_threads,
                "warnings": warnings,
            }
            self.last_diagnostics = diagnostics
            self._write_diagnostics(output_path, dict(diagnostics, output=colorized_summary))
            if result_path != output_path:
                self._write_diagnostics(result_path, diagnostics)
            if finished_cb:
                finished_cb(result_path)
        except Exception as exc:
            error = str(exc) if self.cancelled else error_message(exc, "Video processing")
            if colorization_verified:
                error += "\nThe saved colorized video remains at: " + output_path
            if work is not None:
                try:
                    work.close(cleanup=True)
                except (OSError, ValueError, RuntimeError) as cleanup_exc:
                    error += "\nCould not remove temporary video files: {}".format(cleanup_exc)
            if "cleanup_errors" in locals() and cleanup_errors:
                error += "\n{}".format("\n".join(cleanup_errors))
            if finished_cb:
                finished_cb(None, error)

    def _worker_count(self, width, height, style_index, available_memory):
        return 1
