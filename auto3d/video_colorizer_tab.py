# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""🎨 Colorize tab - hosts the AI Video Colorizer (DDColor neural colorizer, 20 colour variations, live
previews, GPU accelerated) inside the program. The colorizer's code lives in the video_colorizer folder."""
import os
import sys
import threading
import traceback

import customtkinter as ctk

from .tutorial import CARD, MUTED, TEXT

VC_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "video_colorizer")


class VideoColorizerPage(ctk.CTkFrame):
    rows = []                       # (the program's tab code expects every page to have a queue)

    def __init__(self, master, app):
        super().__init__(master, fg_color="transparent")
        self.app = app
        self.worker = None                         # (attributes the main window checks on every page)
        self.stop_event = threading.Event()
        self.colorizer = None
        from .automatic_settings import add_switch
        self.automatic_settings_var = add_switch(self, app, "color")
        try:
            if VC_DIR not in sys.path:
                sys.path.append(VC_DIR)            # appended, so it can never shadow another module
            from colorizer_app import App
            self.colorizer = App(self, speed_var=app.speed_optimized_var,
                                 job_completed=self._job_completed)
            self.colorizer.automatic_settings_var = self.automatic_settings_var
            self.colorizer.prepare_video_job = self._prepare_video_job
            self.colorizer.pack(fill="both", expand=True)
            self._asked_for = ""
            self.colorizer.input_path.trace_add("write", lambda *a: self.after(150, self._input_changed))
        except Exception as exc:
            detail = traceback.format_exc()
            try:
                from .error_report import write
                path = write("Colorize tab startup", error=exc, tb=detail,
                             log_file=getattr(app, "log_file", None))
                detail += "\nError report saved to: " + path
            except Exception as report_error:
                detail += "\nCould not save an error report: " + str(report_error)
            ctk.CTkLabel(self, text="The Video Colorizer could not start.\n\n" + detail[-1500:],
                         text_color=TEXT, fg_color=CARD, justify="left", anchor="w",
                         wraplength=900).pack(fill="both", expand=True, padx=8, pady=8)

    def _input_changed(self):
        """📁 A video was added to Step 3: ask where the finished colorized video should be saved."""
        src = self.colorizer.input_path.get().strip()
        if not src or not os.path.isfile(src) or os.path.normcase(src) == os.path.normcase(self._asked_for):
            return
        self._asked_for = src
        from . import save_prompt
        from .engines import LETTERS
        folder = save_prompt.ask(self, save_prompt.TAB_NAMES["color"],
                                 self.app.settings_extra.get("color_output_dir", ""), [src], LETTERS["colorize"])
        self.app.settings_extra["color_output_dir"] = folder
        ext = (self.colorizer.saved_output_settings.get("container") or "mp4").lstrip(".")
        target = os.path.join(folder or os.path.dirname(src), os.path.splitext(os.path.basename(src))[0] + "." + ext)
        from engine import colorized_output_paths
        self.colorizer.output_path.set(colorized_output_paths(target)[0])
        self.app._log("📁 The colorized video will be saved to: " + os.path.dirname(self.colorizer.output_path.get()))

    def _job_completed(self, source, output, settings, style, model_index, seconds):
        from . import tab_learning_sync
        selected = dict(settings, style=style, model=str(model_index))
        tab_learning_sync.observe_job("color", source, selected, seconds, output=output,
                                      app=self.app, log=self.app._log)

    def _prepare_video_job(self, source, settings, progress):
        from .automatic_settings import prepare
        from .vc_colorizer import ColorSettings
        selected = ColorSettings(
            automatic_settings=bool(settings.get("automatic_settings")),
            chroma_gain=self.colorizer.colorizer.chroma_gain,
            warm_cast_reduction=self.colorizer.colorizer.warm_cast_reduction,
            low_light_enabled=self.colorizer.colorizer.model_runtime.low_light_enabled,
            brightness=self.colorizer.colorizer.brightness,
        )
        return prepare(selected, "color", source, self.app._log, progress,
                       self.stop_event)

    def shutdown(self):
        """The program is closing: stop colorizer work without asking."""
        if self.colorizer is not None:
            try:
                self.colorizer.shutdown_for_host()
            except Exception:
                pass

    def collect(self):
        from .vc_colorizer import ColorSettings
        if self.colorizer is None:
            raise RuntimeError("The Colorize tab could not start; see its startup error report.")
        saved = self.colorizer.saved_output_settings
        return ColorSettings(engine=self.colorizer.selected_model,
                             automatic_settings=bool(self.automatic_settings_var.get()),
                             style=self.colorizer.selected_style or 0,
                             low_light_enabled=bool(self.colorizer.low_light_enabled_var.get()),
                             warm_cast_reduction=self.colorizer.colorizer.warm_cast_reduction,
                             chroma_gain=self.colorizer.colorizer.chroma_gain,
                             brightness=self.colorizer.colorizer.brightness,
                             scene_plan=getattr(self.colorizer, "scene_plan", None),
                             auto_review=False, repair_incomplete=False,
                             quality_mode=saved.get("quality_mode", "Balanced"),
                             codec=saved.get("codec", "H264"),
                             output_format=saved.get("container", "mp4"),
                             target_size_gb=float(saved.get("size_gb", 4)))

    def out_path(self, src, fmt):
        from .engines import step_name
        base = os.path.splitext(os.path.basename(src))[0]
        return os.path.join(os.path.dirname(src), f"{step_name(base, 'colorize')}.{fmt}")

    def engine(self, settings, log, progress, stop):
        from .vc_colorizer import Colorizer
        return Colorizer(settings, log=log, progress=progress, stop_event=stop)
