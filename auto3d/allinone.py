# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""All-in-One: Restore (+ stabilise) -> Colorize (only if black & white) -> Upscale, in one click.

⚡ One pass: the steps run together on every frame - clean-up (dust, scratches, flicker), colour, then the
upscaling AI and face restoration - so the film is decoded once and encoded once (no in-between files, no
re-compression, much less disk space). If the graphics card can't hold all the models at once, the steps
run one after another instead (high-quality temporary files), as before."""
import copy
import hashlib
import json
import os
import shutil
from dataclasses import asdict, dataclass, field

from . import ffmpeg_io as fio
from .config import FOLDERS


@dataclass
class AIOSettings:
    automatic_settings: bool = False
    restore: bool = True
    stabilize: bool = True
    colorize: str = "Auto (only black & white)"   # | Always | Never
    force_colorize: bool = False
    upscale: str = "Full HD 1080p"                 # "Off" or a resolution choice
    output_format: str = "mp4"
    target_size_gb: float = 5.0
    restore_cfg: dict = field(default_factory=dict)
    color_cfg: dict = field(default_factory=dict)
    upscale_cfg: dict = field(default_factory=dict)
    titan: bool = False                            # 🛡 Titan: maximum quality everywhere
    fixall: bool = False                           # 🪄 Fix All: diagnose + self-tune + repair automatically
    audio: bool = True                             # also restore the sound / upmix (Audio tab settings)
    audio_cfg: dict = field(default_factory=dict)
    color_fix: str = "Off"          # 🎨 auto colour correction preset (done once, in the first picture step)
    one_pass: bool = True           # ⚡ all steps in one pass (read once, encode once)
    hdr: int = 0                    # 🌈 0 = SDR; 300/600/1000 = the final file as HDR10
    then_3d: bool = False           # 🎬 make a 3D version at the end (the video's 📋 plan decides)
    plan: dict = field(default_factory=dict)   # 📋 this video's chosen steps (aio_plan) - always respected

    def to_dict(self):
        d = asdict(self)
        for k in ("restore_cfg", "color_cfg", "upscale_cfg", "audio_cfg", "plan"):
            d.pop(k)          # page settings are saved by their own pages; plans are per video
        return d

    @classmethod
    def from_dict(cls, d):
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


def _hq_bitrate(info, height=None):
    """~0.35 bits per pixel: visually lossless intermediate."""
    h = height or info.height
    w = info.width * h / info.height
    return max(8e6, min(120e6, 0.35 * w * h * float(info.fps)))


def _file_signature(path):
    stat = os.stat(path)
    return [stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns]


class AllInOne:
    def __init__(self, settings: AIOSettings, log=print, progress=None, stop_event=None):
        self.s, self.log, self.stop = settings, log, stop_event
        self.progress = progress or (lambda **k: None)

    def _steps(self, path):
        from .vc_colorizer import is_black_and_white
        s, steps = self.s, []
        if s.restore:
            steps.append("restore")
        if s.force_colorize or s.colorize == "Always" or (s.colorize.startswith("Auto") and is_black_and_white(path)):
            steps.append("color")
        elif s.colorize.startswith("Auto"):
            self.log("All-in-One: the film is already in colour - colorizing skipped.")
        if s.upscale != "Off":
            steps.append("upscale")
        return steps

    def _engine(self, step, last, info):
        from .vc_colorizer import ColorSettings, Colorizer
        from .restore import RestoreSettings, Restorer
        s = self.s
        if step == "color":
            cs = ColorSettings.from_dict(copy.deepcopy(s.color_cfg))
            cs.then_3d = False
            cs.auto_review = False
            cs.next_process = "Upscaling" if not last else "Saving final remastered result"
            cs.ref_video = getattr(self, "_orig", "")       # ⚡ reference profile named after the real video
            eng = Colorizer
        else:
            cs = RestoreSettings.from_dict(copy.deepcopy(s.restore_cfg if step == "restore" else s.upscale_cfg))
            cs.then_3d = cs.then_colorize = False
            if step == "restore":
                cs.stabilize = s.stabilize
                cs.upscale = "Keep original size"
            else:
                cs.upscale = s.upscale
                cs.stabilize = False
                if s.titan and getattr(self, "_cur", None):
                    try:      # per-video analysis decides size and clean-up; best model + faces on top
                        from .upscale_auto import recommend
                        r = recommend(self._cur, log=self.log)
                        cs.upscale = r["upscale"] if s.upscale == "Off" else s.upscale
                        cs.model = "x4plus" if r["model"] != "anime" else "anime"
                        cs.denoise, cs.sharpen = r["denoise"], r["sharpen"]
                        cs.target_fps, cs.fps_method = r["target_fps"], "rife"
                    except Exception as e:      # noqa
                        self.log(f"Titan analysis skipped ({e})")
                        cs.model = "x4plus"
            if s.titan:
                cs.faces = max(getattr(cs, "faces", 0.0), 0.5)
                cs.multiframe = 1.0
                cs.speed = "Quality"
            # 🎨 colour correction once: in restore, or in upscale when there is no restore step
            cs.color_fix = s.color_fix if (step == "restore" or not s.restore) else "Off"
            eng = Restorer
        cs.output_format = s.output_format if last or step == "color" else "mkv"
        if hasattr(cs, "hdr"):
            cs.hdr = int(s.hdr) if last else 0             # 🌈 HDR10 only for the final file
        cs.target_size_gb = s.target_size_gb
        cs.bitrate_override = 0 if last else _hq_bitrate(info)
        cs.automatic_settings = bool(s.automatic_settings and cs.automatic_settings)
        if hasattr(cs, "analysis_tab"):
            cs.analysis_tab = step
        if not cs.automatic_settings:
            from .automatic_settings import manual
            manual(cs)
        return eng(cs, log=self.log, progress=self.progress, stop_event=self.stop)

    def _fused_engine(self, steps, info):
        """One engine for all steps: the upscale (or restore) engine with the restore clean-up merged in and the
        colorizer plugged in between clean-up and upscaling."""
        s = self.s
        main = "upscale" if "upscale" in steps else "restore"
        eng = self._engine(main, True, info)
        if main == "upscale" and "restore" in steps:
            from .restore import RestoreSettings
            from .colorfix import combine
            rs = RestoreSettings.from_dict(copy.deepcopy(s.restore_cfg))
            for k in ("auto", "dust", "scratches", "deflicker", "logo", "low_light", "detailed_damage_scan"):
                setattr(eng.s, k, getattr(rs, k))
            eng.s.denoise = max(float(eng.s.denoise), float(rs.denoise))
            eng.s.faces = max(float(getattr(eng.s, "faces", 0)), float(getattr(rs, "faces", 0)))
            eng.s.multiframe = max(float(getattr(eng.s, "multiframe", 0)), float(getattr(rs, "multiframe", 0)))
            eng.s.stability = max(float(eng.s.stability), float(rs.stability))
            eng.s.stabilize = bool(s.stabilize)
            eng.s.ff_pre = combine(rs.ff_pre, eng.s.ff_pre) if rs.ff_pre else eng.s.ff_pre
            eng.s.color_fix = s.color_fix
            if not s.automatic_settings:
                eng.s.auto = False
        if "color" in steps:
            col = self._engine("color", True, info)
            col.s.force_gray = True
            eng.colorizer = col
        return eng

    def _fixall_plan(self, path):
        """🪄 Fix All: diagnose the video, decide the steps, and tune the AI settings on its own frames."""
        from .fixall import tune_video
        from .filters import build
        from .restore import RestoreSettings
        from .smart import analyse, for_tab
        s = self.s
        self.log("🪄 Fix All: diagnosing the video...")
        a = analyse(path, log=self.log)
        o, why = for_tab("allinone", a)
        for k in ("restore", "stabilize", "colorize", "upscale", "audio"):
            setattr(s, k, o[k])
        for k in ("restore_cfg", "color_cfg", "audio_cfg"):          # each step tuned for this video
            setattr(s, k, {**getattr(s, k), **o.get(k, {})})
        for w in why:
            self.log("  " + w)
        up, uwhy = for_tab("upscale", a)
        cfg = RestoreSettings.from_dict(copy.deepcopy(s.upscale_cfg))
        for k in ("model", "denoise", "sharpen", "target_fps", "fps_method", "faces", "multiframe"):
            if k in up:
                setattr(cfg, k, up[k])
        cfg.ff_pre = build(up.get("_flags", {}), up.get("_ff_denoise", "Off"))
        cfg.true_res = True
        if s.upscale == "Off":
            cfg.upscale = "Keep original size"
        try:
            self.log("🪄 Fix All: testing correction strengths on sample frames...")
            tuned = tune_video(path, a, cfg, device_log=self.log)
            for k, v in tuned.items():
                setattr(cfg, k, v)
        except Exception as e:      # noqa
            self.log(f"  Fix All tuning skipped ({type(e).__name__}: {str(e)[:100]}) - using the analysis values.")
        s.upscale_cfg = cfg.to_dict()
        r = RestoreSettings.from_dict(copy.deepcopy(s.restore_cfg))
        r.auto, r.faces = True, max(r.faces, up.get("faces", 0.0))
        r.denoise = cfg.denoise
        s.restore_cfg = r.to_dict()
        if s.upscale == "Off" and (cfg.target_fps or cfg.ff_pre):
            s.upscale = "Keep original size"         # still run the clean-up / frame-rate pass
        self.log(f"🪄 Fix All plan: AI {cfg.model}, denoise {cfg.denoise:.0%}, sharpen {cfg.sharpen:.0%}"
                 + (f", faces {r.faces:.0%}" if r.faces else "") + (f", filters {cfg.ff_pre}" if cfg.ff_pre else ""))

    def _respect_plan(self):
        """📋 The steps the user chose for this video win over Fix All / Titan decisions."""
        p = self.s.plan
        if not p:
            return
        self.s.restore = bool(p.get("restore") or p.get("stabilize"))
        self.s.stabilize = bool(p.get("stabilize"))
        self.s.colorize = "Auto (only black & white)" if p.get("colorize") else "Never"
        if not p.get("upscale"):
            self.s.upscale = "Off"
        elif self.s.upscale == "Off":
            self.s.upscale = p.get("upscale_to") or "Full HD 1080p"
        self.s.audio = bool(p.get("audio"))

    def _color_checkpoint_context(self, source):
        payload = dict(source=os.path.abspath(source), identity=_file_signature(source),
                       color_pipeline="inline-cleanup-v1",
                       restore=self.s.restore, stabilize=self.s.stabilize,
                       restore_cfg=self.s.restore_cfg if self.s.restore else {},
                       color_cfg=dict(self.s.color_cfg, auto_review=False),
                       format=self.s.output_format, size=self.s.target_size_gb)
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()

    def _saved_color_checkpoint(self, marker, context, output_dir):
        if not os.path.isfile(marker):
            return None
        try:
            with open(marker, encoding="utf-8") as stream:
                record = json.load(stream)
        except json.JSONDecodeError as exc:
            self.log(f"Colorize checkpoint is invalid ({exc}); generating a new saved pair.")
            return None
        paths = record.get("paths") if isinstance(record, dict) else None
        if (not isinstance(record, dict) or record.get("version") != 2 or
                record.get("context") != context or not isinstance(paths, list) or len(paths) != 1 or
                not all(isinstance(path, str) and os.path.dirname(os.path.abspath(path)) == output_dir
                        for path in paths)):
            self.log("Colorize checkpoint does not match this job; generating a new saved pair.")
            return None
        try:
            if [_file_signature(path) for path in paths] != record.get("identities"):
                self.log("Saved colorized pair changed; generating a new pair without overwriting it.")
                return None
        except FileNotFoundError:
            self.log("A saved colorized checkpoint file is missing; generating a new pair.")
            return None
        return paths

    def _intermediate_context(self, source, step, output_path):
        payload = dict(version=1, source=os.path.abspath(source), identity=_file_signature(source),
                       step=step, output=os.path.abspath(output_path), settings=asdict(self.s))
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()

    def _saved_intermediate(self, output, context):
        try:
            with open(output + ".done", encoding="utf-8") as stream:
                record = json.load(stream)
            return (isinstance(record, dict) and record.get("version") == 1
                    and record.get("context") == context
                    and record.get("identity") == _file_signature(output))
        except FileNotFoundError:
            return False
        except (json.JSONDecodeError, UnicodeDecodeError):
            self.log("Intermediate checkpoint is invalid; processing this step again.")
            return False

    def convert(self, input_path, output_path):
        self._orig = input_path
        self.completed_steps = []
        if self.s.fixall and self.s.automatic_settings:
            self._fixall_plan(input_path)
        self._respect_plan()
        steps = self._steps(input_path)
        if not steps:
            if self._wants_audio():               # 🔊 only the sound needs work: picture copied unchanged
                self.log("All-in-One plan: 🔊 Sound only (the picture needs nothing).")
                self._audio(output_path, self.progress, source=input_path)
                self.completed_steps.append("audio")
                return output_path
            self.log("All-in-One plan: the picture and the sound need nothing - the original video is used"
                     + (" for the 🎬 3D conversion." if self.s.then_3d else "."))
            return input_path
        names = {"restore": "Restore" + (" + stabilise" if self.s.stabilize else ""),
                 "color": "Colorize", "upscale": f"Upscale ({self.s.upscale})"}
        # numbering follows the planned steps so the progress panel rows stay in place
        planned = [x for x, on in (("restore", self.s.restore), ("color", self.s.force_colorize or self.s.colorize != "Never"),
                                   ("upscale", self.s.upscale != "Off")) if on]
        self.log("All-in-One plan: " + " → ".join(names[x] for x in steps))
        # the AI Video Colorizer works on whole scenes, so it runs as its own step (never inside the one-pass loop)
        if (len(steps) > 1 and "color" not in steps and not self.s.automatic_settings and getattr(self.s, "one_pass", True)
                and not getattr(self, "_no_fuse", False)):
            try:
                return self._convert_fused(input_path, output_path, steps, names)
            except Exception as e:      # noqa
                from .colorize import Cancelled as CC, is_oom
                from .restore import Cancelled as RC
                if isinstance(e, (CC, RC)) or not is_oom(e):
                    raise
                self.log("⚡ One pass needs more graphics memory than this card has - running the steps one "
                         "after another instead.")
                from .colorize import release_gpu
                release_gpu()
                self._no_fuse = True
        safe = "".join(c if c.isalnum() or c in " ._-()" else "_"
                       for c in os.path.splitext(os.path.basename(output_path))[0]).strip()
        work = os.path.join(FOLDERS["temp"], "aio_" + (safe or "job"))
        os.makedirs(work, exist_ok=True)
        info = fio.probe(input_path)
        cur = input_path
        self.saved_outputs = []
        base_progress = self.progress
        for i, step in enumerate(steps):
            last = i == len(steps) - 1
            out = output_path if last else os.path.join(work, f"step{i + 1}_{step}.mkv")
            label = f"Step {planned.index(step) + 1}/{len(planned)} · {names[step]}"
            self.progress = lambda _l=label, **k: base_progress(
                **(dict(k, stage=f"{_l}: {k['stage']}") if "stage" in k else k))
            if step == "color":
                output_dir = os.path.dirname(os.path.abspath(output_path))
                marker = os.path.join(work, f"step{i + 1}_color.done")
                context = self._color_checkpoint_context(input_path)
                saved = self._saved_color_checkpoint(marker, context, output_dir)
                if saved:
                    self.log(f"{label}: completed colorized file is verified - reusing it.")
                    self.saved_outputs.extend(saved)
                    self.completed_steps.append(step)
                    cur = saved[0]
                    continue
                out = os.path.join(output_dir, os.path.splitext(os.path.basename(input_path))[0]
                                   + "." + self.s.output_format)
            elif not last:
                context = self._intermediate_context(cur, step, out)
                if (not self.s.automatic_settings
                        and not (step == "restore" and
                                 (self.s.restore_cfg or {}).get("detailed_damage_scan", False))
                        and self._saved_intermediate(out, context)):
                    self.log(f"{label}: matching completed step - reusing it.")
                    self.completed_steps.append(step)
                    cur = out
                    continue
            self.log(f"{label} ...")
            self._cur = cur
            engine = self._engine(step, last, info)
            result = engine.convert(cur, out)
            if step == "color":
                saved = list(engine.saved_outputs)
                if len(saved) != 1 or result != saved[0] or not all(os.path.isfile(path) for path in saved):
                    raise RuntimeError("Colorize did not save its completed colorized video.")
                self.saved_outputs.extend(saved)
                with open(marker, "w", encoding="utf-8") as stream:
                    json.dump(dict(version=2, context=context, paths=saved,
                                   identities=[_file_signature(path) for path in saved]), stream)
                out = result
            self.completed_steps.append(step)
            if not last and step != "color":
                with open(out + ".done", "w", encoding="utf-8") as marker:
                    json.dump(dict(version=1, context=context, identity=_file_signature(out)), marker)
            if cur != input_path and os.path.dirname(cur) == work:   # previous step no longer needed
                for p in (cur, cur + ".done"):
                    try:
                        os.remove(p)
                    except OSError:
                        pass
            cur = out
        self.progress = base_progress
        if steps[-1] == "color":
            output_path = cur
        if os.path.abspath(cur) != os.path.abspath(output_path):
            if self.stop is not None and self.stop.is_set():
                from .vc_colorizer import Cancelled
                raise Cancelled("stopped")
            base_progress(stage="Saving final remastered result", fraction=0,
                          activity="Saving the final All-in-One output after colorization.",
                          next_stage="Sound processing" if self._wants_audio() else
                          "3D conversion" if self.s.then_3d else "Completion confirmation")
            shutil.copyfile(cur, output_path)
        self._audio(output_path, base_progress)
        if output_path not in self.saved_outputs:
            self.saved_outputs.append(output_path)
        if self._wants_audio():
            self.completed_steps.append("audio")
        from .diskspace import remove_job_files     # 🧹 finished: in-between videos (restored, colorized ...)
        remove_job_files(work, log=self.log)
        return output_path

    def _convert_fused(self, input_path, output_path, steps, names):
        """⚡ All steps in ONE pass over the film: decoded once, encoded once."""
        info = fio.probe(input_path)
        label = "One pass · " + " + ".join(names[x] for x in steps)
        self.log(f"⚡ {label} - the film is read once and saved once (no in-between files).")
        base_progress = self.progress
        self.progress = lambda **k: base_progress(**(dict(k, stage=f"{label}: {k['stage']}") if "stage" in k else k))
        try:
            self._cur = input_path
            eng = self._fused_engine(steps, info)
            if eng.colorizer is not None:
                from .auto_reference import ensure_for_job
                ensure_for_job(eng.colorizer.s, input_path, self.log)   # ⚡ reference profile (once per video)
            eng.convert(input_path, output_path)
        finally:
            self.progress = base_progress
        self._audio(output_path, base_progress)
        self.completed_steps.extend(steps)
        if self._wants_audio():
            self.completed_steps.append("audio")
        return output_path

    def _wants_audio(self):
        if self.s.plan:
            return bool(self.s.plan.get("audio"))
        return bool(self.s.audio or self.s.titan)

    def _audio(self, output_path, base_progress, source=None):
        if self._wants_audio():
            from .audio import AudioEngine, AudioSettings
            a = AudioSettings.from_dict(copy.deepcopy(self.s.audio_cfg))
            if self.s.titan and not self.s.audio:
                a.method, a.upmix = "ai", "5.1 surround"
            a.then_3d = False
            a.automatic_settings = bool(self.s.automatic_settings and a.automatic_settings)
            if not a.automatic_settings:
                from .automatic_settings import manual
                manual(a)
            tmp = os.path.splitext(output_path)[0] + ".sound" + os.path.splitext(output_path)[1]
            self.log("Final step · Audio: restoring the sound track ...")
            AudioEngine(a, log=self.log, progress=lambda **k: base_progress(
                **(dict(k, stage=f"Audio: {k['stage']}") if "stage" in k else k)), stop_event=self.stop).convert(
                source or output_path, tmp)
            os.replace(tmp, output_path)

    def preview(self, input_path, seconds):
        """Before/after of restore + colorize on one frame (upscale shown at final size)."""
        import torch
        steps = self._steps(input_path)
        before = after = None
        if "restore" in steps or "upscale" in steps:
            step = "upscale" if "upscale" in steps else "restore"
            eng = self._engine(step, True, fio.probe(input_path))
            if step == "upscale" and "restore" in steps:
                rs = self._engine("restore", True, fio.probe(input_path)).s
                for k in ("dust", "scratches", "deflicker", "denoise", "auto"):
                    setattr(eng.s, k, getattr(rs, k))
            before, after = eng.preview(input_path, seconds)
        if "color" in steps:
            col = self._engine("color", True, fio.probe(input_path))
            if after is None:
                return col.preview(input_path, seconds)
            after = col.colorize_rgb(after)
        if before is None:
            raise RuntimeError("Switch on at least one step.")
        return before, after
