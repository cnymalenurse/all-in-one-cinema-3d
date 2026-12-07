import os
import sys
import json
import hashlib
import threading
from types import SimpleNamespace
import time
import queue
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, colorchooser, simpledialog
import colorizer_diagnostics

if __name__ == "__main__":
    colorizer_diagnostics.install_standalone_hooks()

from PIL import Image, ImageDraw, ImageTk

try:
    import winsound
except ImportError:
    winsound = None

import cv2
import numpy as np

from hardware import scan_hardware, data_dirs
from color_learning import BackgroundLearningService, WikimediaColorLearner
from engine import Scene, VideoColorizer
from model_bundle import ModelBundleCancelled, install_model_bundle
from learning_backup import (BACKUP_FILE_NAME, backup_directory, recover_interrupted_restore,
                             restore_learning, save_managed_backup)
from video_work import cleanup_stale
from model_runtime import (
    ARTISTIC_MODEL_SIZE_BYTES,
    LARGE_MODEL_SIZE_BYTES,
    MODEL_SIZE_BYTES,
)
from object_recognition import DEFAULT_PALETTES


APP_NAME = "AI Video Colorizer"
CREATOR = "Michael Curkendall"


class ToggleSwitch(tk.Checkbutton):
    """Native keyboard-accessible toggle with a pill-shaped ON/OFF indicator."""
    def __init__(self, master, **kwargs):
        background = "#0d0f14"
        super().__init__(
            master, indicatoron=False, compound="left", bg=background, fg="#e8eaf0",
            activebackground=background, activeforeground="#e8eaf0", selectcolor=background,
            relief="flat", offrelief="flat", overrelief="flat", borderwidth=0,
            highlightthickness=1, highlightbackground=background, highlightcolor="#9479ff",
            cursor="hand2", anchor="w", padx=6, pady=4, **kwargs)
        images = []
        for enabled in (False, True):
            image = Image.new("RGB", (72, 28), background)
            draw = ImageDraw.Draw(image)
            draw.rounded_rectangle((1, 1, 70, 26), radius=13,
                                   fill="#6a49f0" if enabled else "#41485b")
            x = 46 if enabled else 3
            draw.ellipse((x, 3, x + 22, 25), fill="#ffffff")
            draw.text((12 if enabled else 32, 7), "ON" if enabled else "OFF", fill="#ffffff")
            images.append(ImageTk.PhotoImage(image, master=self))
        self._switch_images = images
        self.configure(image=images[0], selectimage=images[1])




def format_duration(seconds):
    seconds = max(0, int(seconds))
    days, seconds = divmod(seconds, 86400)
    hours, seconds = divmod(seconds, 3600)
    minutes, seconds = divmod(seconds, 60)
    return "{}d {:02d}h {:02d}m {:02d}s".format(days, hours, minutes, seconds)


def parse_scene_time(value):
    parts = value.strip().split(":")
    if not 1 <= len(parts) <= 3:
        raise ValueError("Use seconds or a time such as 00:26:21.")
    try:
        numbers = [float(part) for part in parts]
    except ValueError:
        raise ValueError("Use seconds or a time such as 00:26:21.") from None
    if (any(not np.isfinite(number) or number < 0 for number in numbers)
            or any(number >= 60 for number in numbers[1:])
            or any(not number.is_integer() for number in numbers[:-1])):
        raise ValueError("Enter a valid nonnegative time.")
    result = 0.0
    for number in numbers:
        result = result * 60 + number
    return result


class StageTimer:
    def __init__(self, name, started):
        self.name = name
        self.started = started
        self.baseline = None
        self.baseline_time = None
        self.done = 0
        self.total = None
        self.deadline = None
        self.detail = ""

    def update(self, done, total, now):
        done = max(0, done)
        total = total if total and total > 0 and done <= total else None
        if self.baseline is not None and (done < self.done or total != self.total):
            self.baseline = None
            self.deadline = None
        self.done = done
        self.total = total
        if self.baseline is None:
            self.baseline = self.done
            self.baseline_time = now
        elapsed = now - self.baseline_time
        completed = self.done - self.baseline
        if self.total and completed > 0 and elapsed > 0 and self.done < self.total:
            self.deadline = now + (self.total - self.done) * elapsed / completed
        else:
            self.deadline = None

    def text(self, now):
        elapsed = format_duration(now - self.started)
        if self.deadline is None:
            remaining = "Estimating..."
        elif self.deadline <= now:
            remaining = "Finishing..."
        else:
            remaining = format_duration(self.deadline - now)
        count = (
            " ({}/{})".format(self.done, self.total) if self.total else
            " ({} completed)".format(self.done) if self.baseline is not None else ""
        )
        text = "{}{}{} | Elapsed {} | Remaining (estimate) {}".format(
            self.name, count, self.detail, elapsed, remaining)
        if self.name.endswith("Processing video frames"):
            seconds = now - self.baseline_time if self.baseline_time is not None else 0
            completed = self.done - self.baseline if self.baseline is not None else 0
            rate = "{:.1f} fps".format(completed / seconds) if completed > 0 and seconds > 0 else "--"
            text += " | Average processing: " + rate
        return text


class VideoProgressBar(tk.Canvas):
    def __init__(self, parent):
        super().__init__(parent, height=16, bg="#1d212d", highlightthickness=0)

    def draw(self, fraction, now):
        self.delete("all")
        width = max(1, self.winfo_width())
        if fraction is None:
            segment = max(16, width // 4)
            left = int((now * 100) % (width + segment)) - segment
            right = left + segment
        else:
            left = 0
            right = width * min(1.0, max(0.0, fraction))
        self.create_rectangle(left, 0, right, 16, fill="#7c5cff", outline="")


class LiveFrameBuffer:
    """Keep only one downscaled frame and never access Tk from a worker."""

    def __init__(self, interval=1.0, max_width=864, max_height=486):
        self.interval = interval
        self.max_width = max_width
        self.max_height = max_height
        self.lock = threading.Lock()
        self.enabled = True
        self.last_sample = None
        self.pending = None

    def publish(self, frame, number, total):
        now = time.monotonic()
        with self.lock:
            if not self.enabled or (
                self.last_sample is not None
                and now - self.last_sample < self.interval
            ):
                return False
            self.last_sample = now
        try:
            height, width = frame.shape[:2]
            scale = min(1.0, self.max_width / width, self.max_height / height)
            if scale < 1:
                image = cv2.resize(
                    frame, (max(1, int(width * scale)), max(1, int(height * scale))),
                    interpolation=cv2.INTER_AREA,
                )
            else:
                image = frame.copy()
        except (cv2.error, ValueError, ZeroDivisionError) as exc:
            with self.lock:
                if self.enabled:
                    self.pending = (None, number, total, str(exc))
                    self.enabled = False
            return False
        with self.lock:
            if not self.enabled:
                return False
            self.pending = (image, number, total, None)
            return True

    def take(self):
        with self.lock:
            result = self.pending
            self.pending = None
            return result

    def close(self):
        with self.lock:
            self.enabled = False
            self.pending = None


class LiveVideoPreview(tk.Toplevel):
    def __init__(self, parent, frame_buffer):
        super().__init__(parent)
        self.frame_buffer = frame_buffer
        self.title("Live video colorization")
        screen_width, screen_height = self.winfo_screenwidth(), self.winfo_screenheight()
        width = max(1, screen_width * 5 // 8)          # 62.5 % of the screen, like the other steps
        height = max(1, screen_height * 5 // 8)
        self.geometry("{}x{}+{}+{}".format(width, height, (screen_width - width) // 2,
                                           (screen_height - height) // 2))
        self.current_frame = None
        self.tick_id = None
        self.configure(bg="#0d0f14")
        self.transient(parent.winfo_toplevel())
        self.protocol("WM_DELETE_WINDOW", self.close)
        tk.Label(
            self, text="Live colorization preview", bg="#0d0f14", fg="#e8eaf0",
            font=("Segoe UI Semibold", 16),
        ).pack(pady=(12, 4))
        self.image_label = tk.Label(
            self, text="Waiting for the first processed frame...", bg="#161922",
            fg="#e8eaf0",
        )
        self.image_label.pack(fill="both", expand=True, padx=16, pady=8)
        self.image_label.bind("<Configure>", self._resize_frame)
        self.frame_status = tk.StringVar(
            value="Sampled frames are previews; the final video is still being assembled."
        )
        tk.Label(
            self, textvariable=self.frame_status, bg="#0d0f14", fg="#e8eaf0",
            wraplength=max(1, width - 40),
        ).pack(pady=3)
        tk.Label(
            self, textvariable=parent.video_timer_text, bg="#0d0f14",
            fg="#e8eaf0", wraplength=max(1, width - 40),
        ).pack(pady=3)
        progress = VideoProgressBar(self)
        progress.pack(fill="x", padx=20, pady=4)
        parent.video_progress_bars.append(progress)
        tk.Button(
            self, text="Close preview", command=self.close,
            bg="#262b3a", fg="white", relief="flat", padx=12, pady=7,
        ).pack(pady=(4, 12))
        self.tick_id = self.after(250, self.update_frame)

    def update_frame(self):
        if self.tick_id is not None:
            self.after_cancel(self.tick_id)
            self.tick_id = None
        item = self.frame_buffer.take()
        if item:
            frame, number, total, error = item
            if error:
                self.frame_status.set("Live preview unavailable: " + error)
            else:
                try:
                    self.current_frame = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                    self._draw_frame()
                    self.frame_status.set(
                        "Sampled frame {} of {} - video processing continues.".format(
                            number, total
                        )
                    )
                except (cv2.error, ValueError, tk.TclError) as exc:
                    self.frame_buffer.close()
                    self.frame_status.set("Live preview unavailable: " + str(exc))
        self.tick_id = self.after(250, self.update_frame)

    def _resize_frame(self, _event):
        if self.current_frame is not None:
            self._draw_frame()

    def _draw_frame(self):
        image = self.current_frame
        box_w = max(1, self.image_label.winfo_width() - 4)
        box_h = max(1, self.image_label.winfo_height() - 4)
        scale = min(box_w / image.width, box_h / image.height)
        image = image.resize((max(1, int(image.width * scale)), max(1, int(image.height * scale))),
                             Image.Resampling.LANCZOS)
        self.photo = ImageTk.PhotoImage(image, master=self.image_label)
        self.image_label.configure(image=self.photo, text="")

    def close(self):
        self.frame_buffer.close()
        self.destroy()

    def destroy(self):
        if self.tick_id is not None:
            self.after_cancel(self.tick_id)
            self.tick_id = None
        self.frame_buffer.close()
        super().destroy()


class ToolTip:
    def __init__(self, widget, text):
        self.widget = widget
        self.text = text
        self.tip = None
        widget.bind("<Enter>", self.show)
        widget.bind("<Leave>", self.hide)

    def show(self, _event=None):
        if self.tip:
            return
        x = self.widget.winfo_rootx() + 20
        y = self.widget.winfo_rooty() + self.widget.winfo_height() + 8
        self.tip = tk.Toplevel(self.widget)
        self.tip.wm_overrideredirect(True)
        self.tip.wm_geometry(f"+{x}+{y}")
        tk.Label(
            self.tip, text=self.text, justify="left", bg="#1d212d", fg="white",
            relief="solid", borderwidth=1, padx=8, pady=5,
            font=("Segoe UI", 9),
        ).pack()

    def hide(self, _event=None):
        if self.tip:
            self.tip.destroy()
            self.tip = None


class SettingsDialog(tk.Toplevel):
    def __init__(self, parent, profile, saved=None):
        super().__init__(parent)
        self.title("Output Settings")
        self.transient(parent.winfo_toplevel())
        self.grab_set()
        self.result = None
        self.geometry("540x390")
        self.configure(bg="#161922")

        tk.Label(self, text="Export Settings", bg="#161922", fg="#e8eaf0",
                 font=("Segoe UI Semibold", 18)).pack(pady=(18, 12))
        form = tk.Frame(self, bg="#161922")
        form.pack(fill="x", padx=30)

        tk.Label(form, text="Container", bg="#161922", fg="#e8eaf0").grid(row=0, column=0, sticky="w")
        self.container = ttk.Combobox(form, values=["MP4", "MKV", "AVI", "MOV"], state="readonly", width=16)
        saved = saved or {}
        self.container.set(saved.get("container", "mp4").upper())
        self.container.grid(row=0, column=1, padx=12, pady=8)

        tk.Label(form, text="Codec", bg="#161922", fg="#e8eaf0").grid(row=1, column=0, sticky="w")
        self.codec = ttk.Combobox(form, values=["H264", "HEVC", "MP4V", "FFV1"], state="readonly", width=16)
        self.codec.set(saved.get("codec", "H264"))
        self.codec.grid(row=1, column=1, padx=12, pady=8)

        recommended = 6 if (profile.get("ram_gb") or 0) >= 16 else 4
        tk.Label(form, text="Processing quality", bg="#161922", fg="#e8eaf0").grid(row=2, column=0, sticky="w")
        self.quality = ttk.Combobox(
            form, values=["Fast", "Balanced", "Quality"], state="readonly", width=16
        )
        self.quality.set(saved.get("quality_mode", profile.get("recommended_quality", "Balanced")))
        self.quality.grid(row=2, column=1, padx=12, pady=8)
        ToolTip(self.quality, "Fast uses lighter denoising; Quality uses stronger denoising and may run slower.")

        tk.Label(form, text="Target file size", bg="#161922", fg="#e8eaf0").grid(row=3, column=0, sticky="w")
        self.size = tk.Scale(form, from_=2, to=10, orient="horizontal", length=260,
                             bg="#161922", fg="#e8eaf0", highlightthickness=0,
                             troughcolor="#262b3a", activebackground="#7c5cff")
        self.size.set(saved.get("size_gb", recommended))
        self.size.grid(row=3, column=1, pady=8)
        self.size_label = tk.Label(form, text=f"{recommended} GB (recommended)", bg="#161922", fg="#7c5cff")
        self.size_label.grid(row=4, column=1, sticky="w")
        self.size.configure(command=lambda _: self.size_label.config(
            text=f"{self.size.get()} GB" + (" (recommended)" if self.size.get() == recommended else "")
        ))

        btns = tk.Frame(self, bg="#161922")
        btns.pack(side="bottom", pady=22)
        tk.Button(btns, text="Cancel", command=self.destroy, width=12,
                  bg="#262b3a", fg="white", activebackground="#2f3547", relief="flat").pack(side="left", padx=8)
        tk.Button(btns, text="Continue", command=self.accept, width=12,
                  bg="#7c5cff", fg="white", activebackground="#6a49f0", relief="flat").pack(side="left", padx=8)

    def accept(self):
        if self.codec.get() == "FFV1" and self.container.get() not in ("MKV", "AVI"):
            messagebox.showwarning(
                APP_NAME, "FFV1 requires an MKV or AVI container.", parent=self
            )
            return
        self.result = {
            "container": self.container.get().lower(),
            "codec": self.codec.get(),
            "size_gb": self.size.get(),
            "quality_mode": self.quality.get(),
        }
        self.destroy()


# Saturation slider: 0 = grayscale, 100 = 2x the neural model chroma.
CHROMA_FULL = 2.0


class PreviewWindow(tk.Toplevel):
    def __init__(self, parent, preview, on_select, on_chosen, engine=None, on_change=None):
        super().__init__(parent)
        self.title(preview["name"])
        screen_width = self.winfo_screenwidth()
        screen_height = self.winfo_screenheight()
        width = max(1, screen_width * 5 // 8)
        height = max(1, screen_height * 5 // 8)
        self.geometry("{}x{}+{}+{}".format(
            width, height, (screen_width - width) // 2,
            (screen_height - height) // 2,
        ))
        self.configure(bg="#0d0f14")
        self.transient(parent.winfo_toplevel())
        self.grab_set()
        self.preview = preview
        self.on_select = on_select
        self.on_chosen = on_chosen
        self.engine = engine
        self.on_change = on_change
        self._render_job = None
        tk.Label(self, text=preview["name"], font=("Segoe UI Semibold", 18),
                 bg="#0d0f14", fg="#e8eaf0").pack(pady=12)
        with Image.open(preview["path"]) as img:
            self.image = img.copy()
        row = tk.Frame(self, bg="#0d0f14")
        row.pack(side="bottom", pady=12)
        tk.Button(row, text="Close", command=self.destroy, width=14,
                  bg="#262b3a", fg="white", relief="flat").pack(side="left", padx=10)
        tk.Button(row, text="Approve and process video", command=self.select, width=24,
                  bg="#6a49f0", fg="white", relief="flat").pack(side="left", padx=10)
        if engine is not None:
            self._build_controls()
        tk.Label(self, text=preview.get("category", ""), bg="#0d0f14", fg="#a78bfa",
                 font=("Segoe UI", 10)).pack(side="bottom")
        self.image_label = tk.Label(self, bg="#0d0f14")
        self.image_label.pack(fill="both", expand=True, padx=16, pady=8)
        self.image_label.bind("<Configure>", self.resize_image)
        if engine is not None:
            self.after(50, self.live_render)

    def _build_controls(self):
        controls = tk.Frame(self, bg="#0d0f14")
        controls.pack(side="bottom", fill="x", padx=16)
        specs = (
            ("Color saturation (0 = no color, 100 = full)", 0, 100,
             int(round(self.engine.chroma_gain / CHROMA_FULL * 100)), "chroma"),
            ("Brightness (darker ← → lighter)", -50, 50,
             int(self.engine.brightness), "brightness"),
            ("Variation saturation", 0, 100,
             int(round(self.engine.style_strength * 100)), "strength"),
            ("Reduce red-orange cast", 0, 100,
             int(round(self.engine.warm_cast_reduction * 100)), "warm_cast"),
        )
        self.sliders = {}
        for column, (label, low, high, value, key) in enumerate(specs):
            cell = tk.Frame(controls, bg="#0d0f14")
            cell.grid(row=0, column=column, padx=10, sticky="ew")
            controls.grid_columnconfigure(column, weight=1)
            tk.Label(cell, text=label, bg="#0d0f14", fg="#e8eaf0").pack()
            scale = tk.Scale(
                cell, from_=low, to=high, orient="horizontal", length=180,
                showvalue=True, bg="#0d0f14", fg="#e8eaf0", highlightthickness=0,
                troughcolor="#262b3a",
                command=lambda _v, k=key: self.slider_moved(),
            )
            scale.set(value)
            scale.pack()
            self.sliders[key] = scale

    def slider_moved(self):
        if self.engine is None or not getattr(self, "sliders", None):
            return
        self.engine.chroma_gain = self.sliders["chroma"].get() / 100.0 * CHROMA_FULL
        self.engine.brightness = int(self.sliders["brightness"].get())
        self.engine.style_strength = self.sliders["strength"].get() / 100.0
        self.engine.warm_cast_reduction = self.sliders["warm_cast"].get() / 100.0
        if self._render_job is None:
            self._render_job = self.after(20, self.live_render)

    def live_render(self):
        self._render_job = None
        if self.engine is None or not self.winfo_exists():
            return
        frame = self.engine.render_variation(self.preview["index"], model_index=self.preview.get("model_index"))
        if frame is not None:
            self.image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            self.resize_image(SimpleNamespace(
                width=self.image_label.winfo_width(),
                height=self.image_label.winfo_height(),
            ))
        if self.on_change:
            self.on_change()

    def resize_image(self, event):
        if event.width < 2 or event.height < 2:
            return
        ratio = min(event.width / self.image.width, event.height / self.image.height)
        size = (max(1, int(self.image.width * ratio)), max(1, int(self.image.height * ratio)))
        image = self.image.resize(size, Image.Resampling.LANCZOS)
        self.photo = ImageTk.PhotoImage(image)
        self.image_label.configure(image=self.photo)

    def select(self):
        self.grab_release()
        if self.on_select(self.preview["index"]):
            self.destroy()
            self.on_chosen()
        elif self.winfo_exists():
            self.grab_set()




class ClipChoiceDialog(tk.Toplevel):
    def __init__(self, parent, on_preview, on_process, on_cancel):
        super().__init__(parent)
        self.title("Review before processing")
        self.geometry("520x300")
        self.configure(bg="#0d0f14")
        self.transient(parent.winfo_toplevel())
        self.grab_set()
        selected = parent.colorizer.STYLES[parent.selected_style]
        model = VideoColorizer.MODEL_NAMES[parent.selected_model]
        self.status = tk.StringVar(
            value="{} / {}. Preview a short clip or process the full video.".format(
                model, selected
            )
        )
        tk.Label(self, text="Try a short clip first", bg="#0d0f14", fg="#e8eaf0",
                 font=("Segoe UI Semibold", 18)).pack(pady=(24, 10))
        tk.Label(self, textvariable=self.status, bg="#0d0f14", fg="#8b91a5",
                 wraplength=450).pack(pady=5)
        tk.Label(self, textvariable=parent.video_timer_text, bg="#0d0f14",
                 fg="#e8eaf0", wraplength=480).pack(pady=5)
        progress = VideoProgressBar(self)
        progress.pack(fill="x", padx=25, pady=4)
        parent.video_progress_bars.append(progress)
        row = tk.Frame(self, bg="#0d0f14")
        row.pack(side="bottom", pady=22)
        tk.Button(row, text="Preview 5 seconds", command=lambda: on_preview(self.set_status),
                  bg="#7c5cff", fg="white", relief="flat", padx=12, pady=9).pack(side="left", padx=6)
        tk.Button(row, text="Process full video", command=on_process,
                  bg="#7c5cff", fg="white", relief="flat", padx=12, pady=9).pack(side="left", padx=6)
        tk.Button(row, text="Cancel", command=lambda: (on_cancel(), self.destroy()),
                  bg="#262b3a", fg="white", relief="flat", padx=12, pady=9).pack(side="left", padx=6)
        self.protocol("WM_DELETE_WINDOW", lambda: (on_cancel(), self.destroy()))

    def set_status(self, text):
        self.status.set(text)


class GuidedCorrectionDialog(tk.Toplevel):
    def __init__(self, parent, scene, on_save, palettes, default_category, color_frame=None):
        super().__init__(parent)
        self.title("Guide an object color in this scene")
        self.geometry("900x700")
        self.configure(bg="#0d0f14")
        self.transient(parent.winfo_toplevel())
        self.grab_set()
        self.scene = scene
        self.on_save = on_save
        self.palettes = palettes
        self.category = tk.StringVar(value=default_category)
        self.target_rgb = self._rgb_for_category(default_category)
        self.frame = scene.representative
        self.color_frame = color_frame
        self.mode = tk.StringVar(value="box")
        self.outline_points = []
        self.outline_mask = None
        self.height, self.width = self.frame.shape[:2]
        self.scale = min(800 / self.width, 340 / self.height)
        self.shown_width = max(1, int(self.width * self.scale))
        self.shown_height = max(1, int(self.height * self.scale))
        self.offset_x = (820 - self.shown_width) // 2
        self.offset_y = (360 - self.shown_height) // 2
        rgb = cv2.cvtColor(color_frame if color_frame is not None else self.frame, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(rgb).resize((self.shown_width, self.shown_height))
        self.photo = ImageTk.PhotoImage(image)

        tk.Label(
            self, text="Draw a box or trace an outline. Colors are plausible estimates, not recovered hues.",
            bg="#0d0f14", fg="#e8eaf0",
        ).pack(pady=8)
        palette_row = tk.Frame(self, bg="#0d0f14")
        palette_row.pack(pady=(0, 6))
        tk.Label(palette_row, text="Object category", bg="#0d0f14", fg="#e8eaf0").pack(side="left", padx=5)
        self.category_box = ttk.Combobox(
            palette_row, textvariable=self.category, values=list(DEFAULT_PALETTES),
            state="readonly", width=26,
        )
        self.category_box.pack(side="left", padx=5)
        self.category_box.bind("<<ComboboxSelected>>", self._category_changed)
        for label, value in (("Box", "box"), ("Trace outline", "outline")):
            tk.Radiobutton(
                palette_row, text=label, variable=self.mode, value=value,
                bg="#0d0f14", fg="#e8eaf0", selectcolor="#262b3a",
                activebackground="#0d0f14", activeforeground="white",
            ).pack(side="left", padx=3)
        if color_frame is not None:
            tk.Radiobutton(
                palette_row, text="Pick color", variable=self.mode, value="pick",
                bg="#0d0f14", fg="#e8eaf0", selectcolor="#262b3a",
                activebackground="#0d0f14", activeforeground="white",
            ).pack(side="left", padx=3)
        tk.Button(
            palette_row, text="Choose custom color", command=self._choose_color,
            bg="#262b3a", fg="white", relief="flat", padx=8, pady=4,
        ).pack(side="left", padx=5)
        self.canvas = tk.Canvas(
            self, width=820, height=360, bg="#161922", highlightthickness=0
        )
        self.canvas.pack(padx=12)
        self.canvas.create_image(self.offset_x, self.offset_y, image=self.photo, anchor="nw")
        self.rectangle = None
        self.start_point = None
        self.region = None
        self.canvas.bind("<ButtonPress-1>", self._start_selection)
        self.canvas.bind("<B1-Motion>", self._draw_selection)
        self.canvas.bind("<ButtonRelease-1>", self._finish_selection)
        self.status = tk.StringVar(value="Scene %d: draw a tight box around one object." % (scene.index + 1))
        tk.Label(self, textvariable=self.status, bg="#0d0f14", fg="#7c5cff").pack(pady=5)
        controls = tk.Frame(self, bg="#0d0f14")
        controls.pack()
        self.strength = tk.Scale(
            controls, from_=10, to=100, orient="horizontal", length=280,
            label="Palette blend strength (%)", bg="#0d0f14", fg="#e8eaf0",
            highlightthickness=0, troughcolor="#262b3a", activebackground="#7c5cff",
        )
        self.strength.set(78)
        self.strength.pack(side="left", padx=8)
        self.edge_feather = tk.Scale(
            controls, from_=1, to=20, orient="horizontal", length=180,
            label="Edge softness", bg="#0d0f14", fg="#e8eaf0",
            highlightthickness=0, troughcolor="#262b3a", activebackground="#7c5cff",
        )
        self.edge_feather.set(8)
        self.edge_feather.pack(side="left", padx=8)
        self.shadow_lift = tk.BooleanVar(value=False)
        tk.Checkbutton(
            self, text="Reveal dark fabric (slightly lifts shadows inside the outline)",
            variable=self.shadow_lift, bg="#0d0f14", fg="#e8eaf0",
            selectcolor="#262b3a", activebackground="#0d0f14", activeforeground="white",
        ).pack()
        self.protect_highlights = tk.BooleanVar(value=False)
        tk.Checkbutton(
            self, text="Protect bright stripes and numbers inside the outline",
            variable=self.protect_highlights, bg="#0d0f14", fg="#e8eaf0",
            selectcolor="#262b3a", activebackground="#0d0f14", activeforeground="white",
        ).pack()
        row = tk.Frame(self, bg="#0d0f14")
        row.pack(pady=8)
        tk.Button(row, text="Choose object color and apply", command=self._apply,
                  bg="#6a49f0", fg="white", relief="flat", padx=12, pady=8).pack(side="left", padx=6)
        tk.Button(row, text="Cancel", command=self.destroy,
                  bg="#262b3a", fg="white", relief="flat", padx=12, pady=8).pack(side="left", padx=6)

    def _frame_point(self, event):
        x = int((event.x - self.offset_x) / self.scale)
        y = int((event.y - self.offset_y) / self.scale)
        return (
            max(0, min(self.width - 1, x)),
            max(0, min(self.height - 1, y)),
        )

    def _start_selection(self, event):
        if self.mode.get() == "pick":
            if not (self.offset_x <= event.x < self.offset_x + self.shown_width
                    and self.offset_y <= event.y < self.offset_y + self.shown_height):
                self.status.set("Pick a color inside the image.")
                return
            x, y = self._frame_point(event)
            bgr = self.color_frame[y, x]
            self.target_rgb = tuple(int(value) for value in bgr[::-1])
            self.mode.set("outline")
            self.status.set("Color picked. Trace the area that should match it.")
            return
        self.start_point = self._frame_point(event)
        if self.rectangle:
            self.canvas.delete(self.rectangle)
        self.region = None
        self.outline_mask = None
        if self.mode.get() == "outline":
            self.outline_points = [self.start_point]
            self.rectangle = self.canvas.create_line(
                event.x, event.y, event.x + 1, event.y + 1,
                fill="#7c5cff", width=2,
            )
            return
        self.rectangle = self.canvas.create_rectangle(
            event.x, event.y, event.x, event.y, outline="#7c5cff", width=2
        )

    def _draw_selection(self, event):
        if self.start_point is not None and self.rectangle:
            if self.mode.get() == "outline":
                point = self._frame_point(event)
                if point != self.outline_points[-1]:
                    self.outline_points.append(point)
                    coords = [coord for x, y in self.outline_points
                              for coord in (self.offset_x + x * self.scale,
                                            self.offset_y + y * self.scale)]
                    self.canvas.coords(self.rectangle, *coords)
                return
            x, y = self.start_point
            self.canvas.coords(
                self.rectangle, self.offset_x + x * self.scale,
                self.offset_y + y * self.scale, event.x, event.y,
            )

    def _finish_selection(self, event):
        if self.start_point is None:
            return
        if self.mode.get() == "outline":
            self.outline_points.append(self._frame_point(event))
            if len(self.outline_points) >= 3:
                mask = np.zeros((self.height, self.width), dtype=np.uint8)
                cv2.fillPoly(mask, [np.asarray(self.outline_points, dtype=np.int32)], 1)
                if np.count_nonzero(mask) >= 16:
                    self.outline_mask = mask.astype(bool)
                    self.status.set("Outline selected. Pick a color or apply the correction.")
                else:
                    self.status.set("Outline is too small; trace the area again.")
            else:
                self.status.set("Trace a complete outline around the area.")
            self.start_point = None
            return
        x1, y1 = self.start_point
        x2, y2 = self._frame_point(event)
        left, right = sorted((x1, x2))
        top, bottom = sorted((y1, y2))
        if right - left < 8 or bottom - top < 8:
            self.region = None
            self.status.set("The box is too small; draw a larger object region.")
        else:
            self.region = (left, top, right - left, bottom - top)
            self.status.set("Region selected. Choose the desired object color.")
        self.start_point = None

    def _apply(self):
        foreground = self.outline_mask
        if foreground is None:
            if not self.region:
                messagebox.showwarning(APP_NAME, "Draw a box or trace the object first.", parent=self)
                return
            mask = np.zeros((self.height, self.width), dtype=np.uint8)
            try:
                cv2.grabCut(
                    self.frame, mask, self.region, None, None, 5, cv2.GC_INIT_WITH_RECT
                )
            except cv2.error as exc:
                messagebox.showerror(APP_NAME, "Could not segment that region: " + str(exc), parent=self)
                return
            foreground = np.isin(mask, (cv2.GC_FGD, cv2.GC_PR_FGD))
        if not foreground.any():
            messagebox.showwarning(APP_NAME, "No foreground object was found in that box.", parent=self)
            return
        self.on_save({
            "reference_gray": cv2.cvtColor(self.frame, cv2.COLOR_BGR2GRAY),
            "mask": foreground,
            "bgr": (self.target_rgb[2], self.target_rgb[1], self.target_rgb[0]),
            "strength": self.strength.get() / 100.0,
            "shadow_lift": 1.0 if self.shadow_lift.get() else 0.0,
            "protect_highlights": bool(self.protect_highlights.get()),
            "edge_feather": float(self.edge_feather.get()),
            "category": self.category.get(),
        })
        self.destroy()

    def _rgb_for_category(self, category):
        bgr = self.palettes.get(category, DEFAULT_PALETTES["Other object"])
        return (int(bgr[2]), int(bgr[1]), int(bgr[0]))

    def _category_changed(self, _event=None):
        self.target_rgb = self._rgb_for_category(self.category.get())

    def _choose_color(self):
        picked = colorchooser.askcolor(
            color="#%02x%02x%02x" % self.target_rgb,
            title="Choose plausible palette color", parent=self,
        )
        if picked and picked[0]:
            self.target_rgb = tuple(int(value) for value in picked[0])
            self.palettes[self.category.get()] = (
                self.target_rgb[2], self.target_rgb[1], self.target_rgb[0]
            )


class ComparisonDiagnosticsWindow(tk.Toplevel):
    def __init__(self, parent, input_path, output_path, diagnostics):
        super().__init__(parent)
        self.title("Before / After and Processing Diagnostics")
        self.geometry("1040x740")
        self.configure(bg="#0d0f14")
        self.photos = []
        self.captures = []
        self.preview_labels = []
        self.preview_status = tk.StringVar()
        self.preview_time = tk.DoubleVar(value=0.0)
        self.comparison_mode = tk.StringVar(value="side")
        self.wipe_position = tk.DoubleVar(value=50.0)
        self.wipe_images = [None, None]
        self.wipe_photo = None
        controls = tk.Frame(self, bg="#0d0f14")
        controls.pack(side="bottom", fill="x", padx=16, pady=(0, 12))
        for label, path in (("Play original", input_path), ("Play colorized video", output_path)):
            tk.Button(controls, text=label, command=lambda path=path: self.play_video(path),
                      bg="#262b3a", fg="white", padx=12, pady=8).pack(side="left", padx=(0, 8))
        tk.Label(controls, text="Opens your default video player with sound.",
                 bg="#0d0f14", fg="#8b91a5").pack(side="left")
        tk.Button(controls, text="Close", command=self.destroy,
                  bg="#262b3a", fg="white", padx=12, pady=8).pack(side="right")
        tk.Label(self, text="Still-frame comparison - choose a view, then seek to the same time in both videos.",
                 bg="#0d0f14", fg="#e8eaf0").pack(padx=14, pady=(12, 0))
        modes = tk.Frame(self, bg="#0d0f14")
        modes.pack(fill="x", padx=16)
        for value, label in (("side", "Side by side"), ("wipe", "Before / after wipe")):
            tk.Radiobutton(modes, text=label, variable=self.comparison_mode, value=value,
                           command=self.change_comparison_mode, bg="#0d0f14", fg="#e8eaf0",
                           selectcolor="#262b3a", activebackground="#0d0f14",
                           activeforeground="#e8eaf0").pack(side="left", padx=(0, 12))
        self.preview_row = tk.Frame(self, bg="#0d0f14")
        self.preview_row.pack(fill="x", padx=14, pady=12)
        for label, path in (("Original", input_path), ("Colorized output", output_path)):
            card = tk.Frame(self.preview_row, bg="#161922", padx=8, pady=8)
            card.pack(side="left", expand=True, fill="both", padx=5)
            tk.Label(card, text=label, bg="#161922", fg="#e8eaf0").pack()
            preview = tk.Label(card, text="Loading preview...", bg="#161922", fg="#e8eaf0")
            preview.pack(pady=6)
            self.preview_labels.append(preview)
            self.captures.append(VideoColorizer._open_capture(path))
        self.wipe_panel = tk.Frame(self, bg="#0d0f14")
        tk.Label(self.wipe_panel, text="Original on left | Colorized on right",
                 bg="#0d0f14", fg="#e8eaf0").pack()
        self.wipe_label = tk.Label(self.wipe_panel, bg="#161922", fg="#e8eaf0")
        self.wipe_label.pack(pady=4)
        self.wipe_label.bind("<Button-1>", self.move_wipe)
        self.wipe_label.bind("<B1-Motion>", self.move_wipe)
        self.wipe_slider = ttk.Scale(self.wipe_panel, from_=0, to=100,
                                     variable=self.wipe_position, orient="horizontal",
                                     command=self.render_wipe)
        self.wipe_slider.pack(fill="x", padx=60, pady=(0, 4))
        tk.Label(self.wipe_panel, text="Drag the divider or use the slider to compare.",
                 bg="#0d0f14", fg="#8b91a5").pack()
        durations = []
        self.preview_fps = []
        for cap in self.captures:
            fps, count = cap.get(cv2.CAP_PROP_FPS), cap.get(cv2.CAP_PROP_FRAME_COUNT)
            valid = np.isfinite(fps) and fps > 0 and np.isfinite(count) and count > 0
            self.preview_fps.append(fps if valid else None)
            if valid:
                durations.append(max(0.0, (count - 1) / fps))
        self.preview_duration = min(durations, default=0.0)
        self.timeline = tk.Frame(self, bg="#0d0f14")
        self.timeline.pack(fill="x", padx=16, pady=(0, 8))
        self.preview_slider = ttk.Scale(self.timeline, from_=0, to=self.preview_duration,
                                        variable=self.preview_time, orient="horizontal")
        self.preview_slider.pack(side="left", fill="x", expand=True, padx=(0, 8))
        self.preview_slider.bind("<ButtonRelease-1>", self.seek_preview)
        self.preview_slider.bind("<KeyRelease>", self.seek_preview)
        tk.Button(self.timeline, text="Show frame", command=self.seek_preview,
                  bg="#262b3a", fg="white").pack(side="right")
        tk.Label(self, textvariable=self.preview_status, bg="#0d0f14", fg="#8b91a5",
                 wraplength=980, justify="left").pack(fill="x", padx=16, pady=(0, 8))
        self.protocol("WM_DELETE_WINDOW", self.destroy)
        self.preview_time.set(min(30.0, self.preview_duration))
        self.seek_preview()
        details = [
            "Style: " + str(diagnostics.get("style", "unknown")),
            "Model path: " + str(diagnostics.get("model", "unknown")),
            "Quality: " + str(diagnostics.get("quality_mode", "unknown")),
            "Encoder: " + str(diagnostics.get("encoder", "unknown"))
            + " (" + str(diagnostics.get("encoder_selection", "unknown")) + ")",
            "Encoder attempts: " + json.dumps(diagnostics.get("encoder_attempts", {})),
            "Model fallback: " + str(diagnostics.get("model_fallback", "unknown")),
            "Guided correction details: " + json.dumps(
                diagnostics.get("guided_corrections", {})
            ),
            "Throughput: %s frames/s; elapsed: %s s" % (
                diagnostics.get("processing_fps", "unknown"),
                diagnostics.get("elapsed_seconds", "unknown"),
            ),
            "Available memory before/after: %s / %s bytes" % (
                diagnostics.get("available_memory_start_bytes", "unknown"),
                diagnostics.get("available_memory_end_bytes", "unknown"),
            ),
            "CPU thread cap / workers / encoder threads per worker: %s / %s / %s" % (
                diagnostics.get("cpu_thread_limit", "unknown"),
                diagnostics.get("workers", "unknown"),
                diagnostics.get("encoder_threads_per_worker", "unknown"),
            ),
            "Mux: " + str(diagnostics.get("mux_mode", "unknown")),
            "Input streams: " + json.dumps(diagnostics.get("input", {}).get("streams", [])),
            "Output streams: " + json.dumps(diagnostics.get("output", {}).get("streams", [])),
            "Diagnostics: " + str(diagnostics.get("report_path", "not saved")),
        ]
        details.extend("Warning: " + warning for warning in diagnostics.get("warnings", []))
        text = tk.Text(self, wrap="word", height=12, bg="#161922", fg="#e8eaf0",
                       relief="flat", padx=12, pady=10)
        text.pack(fill="both", expand=True, padx=16, pady=(0, 12))
        text.insert("1.0", "\n".join(details))
        text.configure(state="disabled")

    def seek_preview(self, _event=None):
        seconds = min(self.preview_duration, max(0.0, self.preview_time.get()))
        self.photos.clear()
        self.wipe_images = [None, None]
        failures = []
        dark = False
        for index, (cap, fps, label) in enumerate(zip(
                self.captures, self.preview_fps, self.preview_labels)):
            name = "Original" if index == 0 else "Colorized output"
            frame = None
            error = None
            try:
                if not cap.isOpened():
                    error = "video could not be opened"
                elif fps is None:
                    error = "video timing is unavailable"
                elif not cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(seconds * fps))):
                    error = "could not seek to this time"
                else:
                    ok, frame = cap.read()
                    if not ok:
                        error = "frame could not be decoded"
            except cv2.error as exc:
                error = str(exc)
            if error:
                label.configure(image="", text=f"{name}: {error}")
                failures.append(f"{name}: {error}")
                continue
            if index == 1:
                dark = float(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).mean()) < 8
            image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            wipe_image = image.copy()
            wipe_image.thumbnail((720, 260), Image.Resampling.LANCZOS)
            self.wipe_images[index] = wipe_image
            image.thumbnail((460, 260))
            photo = ImageTk.PhotoImage(image, master=self)
            self.photos.append(photo)
            label.configure(image=photo, text="")
        status = "Comparison time: %02d:%02d:%02d." % (
            int(seconds) // 3600, int(seconds) // 60 % 60, int(seconds) % 60)
        if failures:
            status += " " + " / ".join(failures) + ". Use Play to try your video player."
        elif dark:
            status += " This frame is very dark; move the slider to another scene."
        self.preview_status.set(status)
        self.render_wipe()

    def change_comparison_mode(self):
        if self.comparison_mode.get() == "wipe":
            self.preview_row.pack_forget()
            self.wipe_panel.pack(fill="x", padx=14, pady=8, before=self.timeline)
            self.render_wipe()
        else:
            self.wipe_panel.pack_forget()
            self.preview_row.pack(fill="x", padx=14, pady=12, before=self.timeline)

    def render_wipe(self, _value=None):
        original, colorized = self.wipe_images
        if original is None or colorized is None:
            self.wipe_photo = None
            self.wipe_label.configure(image="", text="Both video frames are needed for the wipe.")
            return
        ratio_original = original.width / original.height
        ratio_colorized = colorized.width / colorized.height
        if abs(ratio_original / ratio_colorized - 1) > .01:
            self.wipe_photo = None
            self.wipe_label.configure(image="", text="Frame shapes differ; use side-by-side comparison.")
            return
        colorized = colorized.resize(original.size, Image.Resampling.LANCZOS)
        split = round(original.width * min(100, max(0, self.wipe_position.get())) / 100)
        result = colorized.copy()
        result.paste(original.crop((0, 0, split, original.height)), (0, 0))
        if 0 < split < original.width:
            ImageDraw.Draw(result).line((split, 0, split, original.height), fill="white", width=2)
        self.wipe_photo = ImageTk.PhotoImage(result, master=self)
        self.wipe_label.configure(image=self.wipe_photo, text="")

    def move_wipe(self, event):
        if self.wipe_photo is None:
            return
        width = self.wipe_photo.width()
        left = (self.wipe_label.winfo_width() - width) / 2
        self.wipe_position.set(min(100, max(0, 100 * (event.x - left) / width)))
        self.render_wipe()

    def play_video(self, path):
        try:
            if not os.path.isfile(path):
                raise FileNotFoundError("The video file is missing: " + path)
            os.startfile(path)
        except OSError as exc:
            messagebox.showerror(APP_NAME, "Could not open the video player:\n" + str(exc), parent=self)

    def destroy(self):
        for cap in self.captures:
            cap.release()
        self.captures.clear()
        super().destroy()


from help_guide import HelpWindow






class App(tk.Frame):
    """The colorizer. With no master it opens its own window; given a master
    (for example a tab of a host program) it embeds itself as a frame."""

    def __init__(self, master=None, speed_var=None, job_completed=None):
        self._own_root = None
        self.job_completed = job_completed
        if master is None:
            self._own_root = master = tk.Tk()
            def report_callback(exc_type, exc, tb):
                message = colorizer_diagnostics.error_message(
                    exc.with_traceback(tb), "GUI callback")
                messagebox.showerror(APP_NAME, message, parent=master)
            self._own_root.report_callback_exception = report_callback
        super().__init__(master, bg="#0d0f14")
        if self._own_root is not None:
            self._own_root.title(APP_NAME)
            self._own_root.geometry("1180x820")
            self._own_root.minsize(900, 620)
            self._own_root.protocol("WM_DELETE_WINDOW", self.close)
            self.pack(fill="both", expand=True)
        self.input_path = tk.StringVar()
        self.output_path = tk.StringVar()
        self.status_text = tk.StringVar(value="Ready")
        self.progress_var = tk.DoubleVar(value=0)
        self.video_timer_text = tk.StringVar(value="Video timer: not running")
        self.video_ui_queue = queue.SimpleQueue()
        self.video_job_id = 0
        self.video_timer = None
        self.video_timer_accepting = False
        self.video_progress_value = 0.0
        self.video_progress_bars = []
        self.profile = scan_hardware()
        self.app_data_dir, self.learned_dir = data_dirs()
        os.makedirs(self.app_data_dir, exist_ok=True)
        try:
            self.learning_backup_dir = backup_directory()
            os.makedirs(self.learning_backup_dir, exist_ok=True)
        except OSError as exc:
            messagebox.showerror(APP_NAME, "Could not create the learned information backup folder:\n{}".format(exc), parent=self)
            raise
        self.output_settings_path = os.path.join(
            self.app_data_dir, "output_settings_" +
            hashlib.sha256(os.path.normcase(os.path.abspath(
                os.path.dirname(__file__))).encode("utf-8")).hexdigest()[:12] + ".json")
        try:
            with open(self.output_settings_path, "r", encoding="utf-8") as f:
                self.saved_output_settings = json.load(f)
            if not isinstance(self.saved_output_settings, dict):
                raise ValueError("Invalid output settings")
        except FileNotFoundError:
            self.saved_output_settings = {}
        self.speed_optimized_var = speed_var if speed_var is not None else tk.BooleanVar(value=True)
        self._low_light_applied = bool(self.saved_output_settings.get("low_light_enabled", True))
        self.low_light_enabled_var = tk.BooleanVar(value=self._low_light_applied)
        try:
            recover_interrupted_restore(self.learned_dir)
        except (OSError, ValueError) as exc:
            messagebox.showerror(
                APP_NAME,
                "Could not recover an interrupted learning-data restore. "
                "Your saved backup has not been deleted. Fix the file or folder "
                "permissions and restart the app.\n\n{}".format(exc),
                parent=self,
            )
            raise
        self.network_settings_path = os.path.join(
            self.app_data_dir, "network_access_settings.json"
        )
        network_enabled = self.load_network_access_setting()
        self.network_access_enabled = threading.Event()
        if network_enabled:
            self.network_access_enabled.set()
        self.network_access_var = tk.BooleanVar(value=network_enabled)
        self.video_rendering = False
        self.processing = False
        self.colorizer = VideoColorizer(
            self.learned_dir, self.profile, network_allowed=self.network_allowed,
            recovery_backup_dir=os.path.join(self.learning_backup_dir, "Recovery")
        )
        self.colorizer.set_low_light_enabled(self._low_light_applied)
        self.online_learner = WikimediaColorLearner(
            self.colorizer.color_prior, self.learned_dir, self.set_learning_status
        )
        self.learning_service = BackgroundLearningService(
            self.online_learner, self.set_learning_status,
            busy_callback=lambda: (
                self.processing or self.video_rendering
                or not self.network_access_enabled.is_set()
            ),
        )
        self.scenes = []
        self.preview_frames = []
        self.preview_scene = None
        self.source_fps = 24.0
        self.selection_window = None
        self.preview_running = False
        self.model_install_running = False
        self.live_video_preview = None
        self._closing = False
        self._workers = []
        self.model_download_cancel = threading.Event()
        self.install_all_models_button = None
        self.cancel_model_download_button = None
        self.correction_count = tk.StringVar(value="No guided object corrections")
        self.selected_model = VideoColorizer.DDCOLOR_TINY_MODEL_INDEX
        self.selected_style = None
        self.build_ui()
        try:
            cleanup_errors = cleanup_stale(self.learned_dir)
            if cleanup_errors:
                messagebox.showwarning(
                    APP_NAME,
                    "Some previous temporary video files could not be removed:\n\n"
                    + "\n".join(cleanup_errors),
                    parent=self,
                )
        except (OSError, ValueError) as exc:
            messagebox.showwarning(APP_NAME, "Could not check previous video work:\n{}".format(exc), parent=self)
        self.after(250, self.update_video_timer)
        if self.online_learner.settings["enabled"]:
            if self.online_learner.settings["paused"]:
                self.learning_status.set("Online learning is paused.")
            else:
                self.learning_status.set(
                    "Enabled; Commons learning runs quietly about once per day."
                )
            self.learning_service.start_if_enabled()
        self.poll_learning_controls()

    def poll_learning_controls(self):
        if self._closing:
            return
        self.refresh_learning_controls()
        self.after(500, self.poll_learning_controls)

    def refresh_learning_controls(self):
        state = self.learning_service.snapshot()
        enabled, running = state["enabled"], state["running"]
        color = "#8b91a5"
        if not enabled:
            label = "OFF - stopping" if running else "OFF"
        elif state["paused"]:
            label = "ON - PAUSING" if running else "ON - PAUSED"
            color = "#f0b74a"
        elif not self.network_access_enabled.is_set():
            label = "ON - stopping (internet off)" if running else "ON - waiting for internet"
            color = "#f0b74a"
        elif self.processing or self.video_rendering:
            label = "ON - stopping for video" if running else "ON - waiting for video"
            color = "#f0b74a"
        elif state["error"]:
            label = "ON - ERROR (retry scheduled)"
            color = "#f87171"
        elif running:
            label = "ON - RUNNING"
            color = "#4ade80"
        elif float(state["next_run"]) > time.time():
            label = "ON - waiting for next daily batch"
            color = "#4ade80"
        else:
            label = "ON - waiting to start"
            color = "#4ade80"
        self.learning_state_label.configure(text="Commons learning: " + label, fg=color)
        self.enable_learning_button.configure(
            text="Commons learning enabled (ON)" if enabled else "Enable Commons learning (OFF)",
            state="disabled" if enabled else "normal",
            bg="#166534" if enabled else "#6a49f0")
        self.pause_learning_button.configure(
            text="Resume" if state["paused"] else "Pause",
            state="normal" if enabled else "disabled")
        self.disable_learning_button.configure(state="normal" if enabled else "disabled")

    def set_learning_status(self, message):
        try:
            self.after(0, lambda: self.learning_status.set(message))
        except tk.TclError:
            pass

    def enable_online_learning(self):
        if self._closing:
            return
        if not self.network_access_enabled.is_set():
            messagebox.showwarning(
                APP_NAME,
                "Turn on this app's internet access before enabling Commons learning.",
                parent=self,
            )
            return
        if self.online_learner.settings["enabled"]:
            return
        if not messagebox.askyesno(
            "Enable online color learning",
            "Allow optional background downloads from Wikimedia Commons?\n\n"
            "Only images explicitly marked Public Domain, CC0, CC BY, or CC BY-SA are "
            "processed. The app stores compact color statistics and attribution, deletes "
            "each temporary image immediately after processing, and never uploads your "
            "videos or photos. DDColor neural weights are not retrained.",
            parent=self,
        ):
            return
        self.learning_service.enable()
        self.refresh_learning_controls()

    def toggle_online_learning(self):
        if self._closing:
            return
        if not self.online_learner.settings["enabled"]:
            return
        if self.online_learner.settings["paused"]:
            self.learning_service.resume()
        else:
            self.learning_service.pause()
        self.refresh_learning_controls()

    def disable_online_learning(self):
        if self._closing:
            return
        if self.online_learner.settings["enabled"]:
            self.learning_service.disable()
        self.refresh_learning_controls()

    def open_learning_folder(self):
        try:
            os.makedirs(self.learning_backup_dir, exist_ok=True)
            os.startfile(self.learning_backup_dir)
        except OSError as exc:
            messagebox.showerror(APP_NAME, "Could not open the learning folder:\n{}".format(exc), parent=self)

    def learning_data_available(self):
        if self._closing:
            return False
        if self.processing or self.preview_running or self.video_rendering:
            messagebox.showinfo(APP_NAME, "Stop video work before backing up or restoring learning data.", parent=self)
            return False
        return True

    def export_learning_data(self):
        if not self.learning_data_available():
            return
        path = os.path.join(self.learning_backup_dir, BACKUP_FILE_NAME)
        if os.path.exists(path) and not messagebox.askyesno(
            "Replace learned information backup",
            "Replace the existing backup with the current learned information?\n\n"
            "The previous backup will be replaced. Close other running copies first.\n\n{}".format(path),
            parent=self,
        ):
            return
        if not self.learning_data_available():
            return
        try:
            save_managed_backup(path, self.colorizer.color_prior, self.colorizer.learner)
        except (OSError, ValueError) as exc:
            messagebox.showerror(APP_NAME, "Backup not saved:\n{}".format(exc), parent=self)
            return
        messagebox.showinfo(APP_NAME, "Learned information saved to:\n{}".format(path), parent=self)

    def restore_learning_data(self):
        if not self.learning_data_available():
            return
        path = os.path.join(self.learning_backup_dir, BACKUP_FILE_NAME)
        if not os.path.isfile(path):
            messagebox.showerror(APP_NAME, "No learned information backup was found at:\n{}\n\n"
                                 "Save a backup first, or place an existing full backup there with this name.".format(path),
                                 parent=self)
            return
        if not messagebox.askyesno(
            "Restore learned information",
            "Replace the current learned information with this backup? A safety "
            "backup of the current data will be saved first.\n\n"
            "Backup: {}\n\n"
            "Close any other running copies of AI Video Colorizer before continuing. "
            "Restored priors guide colorization; they do not retrain neural model weights.".format(path),
            parent=self,
        ) or not self.learning_data_available():
            return
        try:
            saved = restore_learning(path, self.colorizer.color_prior, self.colorizer.learner)
        except (OSError, ValueError, RuntimeError) as exc:
            messagebox.showerror(APP_NAME, "Could not restore learned information:\n{}".format(exc), parent=self)
            return
        self.status_text.set("Learned information restored.")
        messagebox.showinfo(
            APP_NAME,
            "Learned information restored. The previous data is backed up at:\n{}\n\n"
            "Neural model weights were not changed.".format(saved),
            parent=self,
        )
        if self.scenes:
            self.refresh_style_previews()

    def close(self):
        if self._closing:
            return
        active = (
            self.processing or self.preview_running or self.video_rendering
            or self.model_install_running
            or any(worker.is_alive() for worker in self._workers)
        )
        if active and not messagebox.askyesno(
            "Exit Program",
            "Stop the current video work or model download and exit?\n\n"
            "An interrupted video must be started again. The program will wait "
            "for active work to stop and clean up before closing.",
            parent=self,
        ):
            return
        self._closing = True
        self.close_live_video_preview()
        self.model_download_cancel.set()
        self.colorizer.cancel()
        self.network_access_enabled.clear()
        self.learning_service.shutdown()
        self.status_text.set("Stopping active work before exit...")
        self._wait_for_shutdown()

    def _wait_for_shutdown(self):
        self._workers = [worker for worker in self._workers if worker.is_alive()]
        learner = self.learning_service.thread
        if (self._workers or (learner and learner.is_alive())
                or self.model_install_running or not self.video_ui_queue.empty()):
            self.after(250, self._wait_for_shutdown)
            return
        root = getattr(self, "_own_root", None)
        self.destroy()
        if root is not None:
            root.destroy()

    def shutdown_for_host(self):
        """Stop all work without asking; used when the host program exits."""
        if self._closing:
            return
        self._closing = True
        self.close_live_video_preview()
        self.model_download_cancel.set()
        self.colorizer.cancel()
        self.network_access_enabled.clear()
        self.learning_service.shutdown()
        self._wait_for_shutdown()

    def _launch_worker(self, target, args):
        worker = threading.Thread(target=target, args=args, daemon=True)
        self._workers.append(worker)
        worker.start()

    def open_live_video_preview(self):
        self.close_live_video_preview()
        frame_buffer = LiveFrameBuffer()
        try:
            self.live_video_preview = LiveVideoPreview(self, frame_buffer)
        except tk.TclError as exc:
            frame_buffer.close()
            messagebox.showwarning(
                APP_NAME,
                "Could not open the live preview; video processing will continue.\n\n"
                + str(exc),
                parent=self,
            )
            return None
        return frame_buffer

    def close_live_video_preview(self):
        window = self.live_video_preview
        self.live_video_preview = None
        if window is not None and window.winfo_exists():
            window.close()

    def build_exit_buttons(self, actions):
        exit_actions = tk.Frame(actions, bg="#0d0f14")
        exit_actions.pack(side="right")
        tk.Button(exit_actions, text="Stop processing video", command=self.cancel,
                  bg="#7f1d1d", fg="white", relief="flat", padx=18, pady=12).pack(fill="x")
        tk.Button(exit_actions, text="Exit Program", command=self.close,
                  bg="#eab308", fg="#161922", activebackground="#facc15",
                  activeforeground="#161922", relief="flat", padx=18, pady=12).pack(fill="x", pady=(6, 0))












    def _schedule_ui(self, callback):
        try:
            self.after(0, callback)
        except tk.TclError:
            pass



    def build_ui(self):
        header = tk.Frame(self, bg="#161922", height=72)
        header.pack(fill="x")
        header.pack_propagate(False)
        help_btn = tk.Button(header, text="Help me", command=lambda: HelpWindow(self),
                             bg="#262b3a", fg="white", relief="flat", padx=14, pady=7)
        help_btn.pack(side="left", padx=16, pady=16)
        ToolTip(help_btn, "Open the searchable help guide and credits.")
        tk.Label(header, text=APP_NAME, bg="#161922", fg="#e8eaf0",
                 font=("Segoe UI Semibold", 20)).pack(side="left", pady=16)
        speed_text = tk.StringVar()
        def speed_label(*_):
            speed_text.set("Speed optimized: " + ("ON" if self.speed_optimized_var.get() else "OFF"))
        self.speed_optimized_var.trace_add("write", speed_label)
        speed_label()
        speed = tk.Checkbutton(header, textvariable=speed_text, variable=self.speed_optimized_var,
                               command=self.save_speed_setting, indicatoron=False, bg="#262b3a",
                               fg="#e8eaf0", selectcolor="#3d7e5d", activebackground="#161922",
                               activeforeground="white", padx=8, pady=5)
        speed.pack(side="left", padx=12)
        ToolTip(speed, "Uses Fast processing quality for the next job; may reduce denoising quality. "
                       "Switch off to use your selected quality again.")
        shadow_text = tk.StringVar()
        def shadow_label(*_):
            shadow_text.set("Dark-scene assist: " + ("ON" if self.low_light_enabled_var.get() else "OFF"))
        self.low_light_enabled_var.trace_add("write", shadow_label)
        shadow_label()
        shadow = tk.Checkbutton(header, textvariable=shadow_text, variable=self.low_light_enabled_var,
                                command=self.save_low_light_setting, indicatoron=False, bg="#262b3a",
                                fg="#e8eaf0", selectcolor="#3d7e5d", activebackground="#161922",
                                activeforeground="white", padx=8, pady=5)
        shadow.pack(side="left", padx=4)
        ToolTip(shadow, "For dark scenes, brighten the image only for neural color prediction; original "
                        "brightness is retained. Estimated colors can improve or change. Choose before a job.")
        tk.Label(header, text="Creator: " + CREATOR, bg="#161922", fg="#8b91a5",
                 font=("Segoe UI", 10)).pack(side="right", padx=18)

        body_area = tk.Frame(self, bg="#0d0f14")
        body_area.pack(fill="both", expand=True)
        body_canvas = tk.Canvas(body_area, bg="#0d0f14", highlightthickness=0)
        body_scrollbar = ttk.Scrollbar(
            body_area, orient="vertical", command=body_canvas.yview
        )
        body_canvas.configure(yscrollcommand=body_scrollbar.set)
        body_scrollbar.pack(side="right", fill="y")
        body_canvas.pack(side="left", fill="both", expand=True)
        body = tk.Frame(body_canvas, bg="#0d0f14")
        body_window = body_canvas.create_window((24, 20), window=body, anchor="nw")
        body_canvas.bind(
            "<Configure>",
            lambda event: body_canvas.itemconfigure(
                body_window, width=max(1, event.width - 48)
            ),
        )
        body.bind(
            "<Configure>",
            lambda _event: body_canvas.configure(
                scrollregion=body_canvas.bbox("all")
            ),
        )

        self.model_var = tk.StringVar(value=VideoColorizer.MODEL_NAMES[0])
        self.install_all_models_button = None   # all 3 engines are installed by setup.bat
        self.cancel_model_download_button = None

        card = tk.Frame(body, bg="#161922", padx=18, pady=16)
        card.pack(fill="x")
        tk.Label(
            card, text="1. Choose your video and where to save the result.",
            bg="#161922", fg="#e8eaf0", anchor="w",
            font=("Segoe UI Semibold", 10),
        ).pack(fill="x")
        self.path_row(
            card, "Input video", self.input_path, self.choose_input, "Add video"
        ).pack(fill="x", pady=7)
        self.path_row(
            card, "Save output", self.output_path, self.choose_output, "Save video as"
        ).pack(fill="x", pady=7)

        actions = tk.Frame(body, bg="#0d0f14")
        actions.pack(fill="x", pady=(12, 4))
        self.process_btn = tk.Button(actions, text="2. Start: choose settings",
                                     command=self.start, bg="#7c5cff", fg="white",
                                     font=("Segoe UI Semibold", 12), relief="flat",
                                     padx=24, pady=12)
        self.process_btn.pack(side="left")
        ToolTip(self.process_btn, "Scan scenes, compare 5 variations from each of the 3 neural engines, then process locally.")
        tk.Button(actions, text="Rescan Hardware", command=self.rescan,
                  bg="#262b3a", fg="white", relief="flat", padx=18, pady=12).pack(side="left", padx=10)
        self.build_exit_buttons(actions)
        tk.Label(
            body,
            text="3. Compare 5 color variations from each of the 3 neural engines, then choose one to preview or process.",
            bg="#0d0f14", fg="#e8eaf0", anchor="w",
            font=("Segoe UI", 10),
        ).pack(fill="x", pady=(0, 12))
        tk.Label(
            body,
            text="Temporary video work is cleaned automatically. Interrupted jobs restart from the beginning.",
            bg="#0d0f14", fg="#8b91a5", anchor="w", wraplength=950, justify="left",
        ).pack(fill="x", pady=(0, 8))

        tk.Label(body, text="During colorizing: motion-matched color cleanup and small-gap filling. "
                 "Saves one final '<title> colorized' video without a separate repair scan.",
                 bg="#0d0f14", fg="#8b91a5", wraplength=950, justify="left").pack(
                     fill="x", pady=(0, 8))

        network_actions = tk.Frame(body, bg="#0d0f14")
        network_actions.pack(fill="x", pady=(0, 8))
        self.internet_switch = ToggleSwitch(
            network_actions,
            text="Allow this app to use the internet",
            variable=self.network_access_var,
            command=self.toggle_network_access,
        )
        self.internet_switch.pack(side="left", padx=(0, 10))
        self.network_status = tk.StringVar()
        self.update_network_status()
        tk.Label(
            network_actions, textvariable=self.network_status,
            bg="#0d0f14", fg="#8b91a5", anchor="w", wraplength=800,
        ).pack(side="left", fill="x", expand=True)

        learning_actions = tk.Frame(body, bg="#0d0f14")
        learning_actions.pack(fill="x", pady=(0, 4))
        self.enable_learning_button = tk.Button(
            learning_actions, text="Enable Commons learning (OFF)",
            command=self.enable_online_learning, bg="#6a49f0", fg="white",
            relief="flat", padx=12, pady=8,
        )
        self.enable_learning_button.pack(side="left", padx=(0, 8))
        self.pause_learning_button = tk.Button(
            learning_actions, text="Pause",
            command=self.toggle_online_learning, bg="#262b3a", fg="white",
            relief="flat", padx=12, pady=8,
        )
        self.pause_learning_button.pack(side="left", padx=4)
        self.disable_learning_button = tk.Button(
            learning_actions, text="Disable",
            command=self.disable_online_learning, bg="#7f1d1d", fg="white",
            relief="flat", padx=12, pady=8,
        )
        self.disable_learning_button.pack(side="left", padx=4)
        self.learning_state_label = tk.Label(
            learning_actions, text="Commons learning: OFF", font=("Segoe UI", 10, "bold"),
            bg="#0d0f14", fg="#8b91a5", anchor="w", wraplength=420)
        self.learning_state_label.pack(side="left", fill="x", expand=True, padx=12)
        self.learning_status = tk.StringVar(value="Online learning is off; no internet downloads.")
        tk.Label(
            body, textvariable=self.learning_status,
            bg="#0d0f14", fg="#8b91a5", anchor="w", wraplength=950,
        ).pack(fill="x", pady=(0, 12))

        tk.Label(
            body, text="Learned information backup folder: " + self.learning_backup_dir,
            bg="#0d0f14", fg="#e8eaf0", anchor="w", wraplength=950, justify="left",
        ).pack(fill="x", pady=(0, 4))
        backup_actions = tk.Frame(body, bg="#0d0f14")
        backup_actions.pack(fill="x", pady=(0, 4))
        for label, command in (
            ("Open learning folder", self.open_learning_folder),
            ("Save learned information backup", self.export_learning_data),
            ("Restore learned information", self.restore_learning_data),
        ):
            tk.Button(backup_actions, text=label, command=command,
                      bg="#262b3a", fg="white", relief="flat", padx=12, pady=8).pack(side="left", padx=(0, 8))
        tk.Label(
            body,
            text="Save updates the fixed Documents backup after confirmation. Restore uses that file. Color priors do not retrain model weights.",
            bg="#0d0f14", fg="#8b91a5", anchor="w", wraplength=950, justify="left",
        ).pack(fill="x", pady=(0, 10))

        status_card = tk.Frame(body, bg="#161922", padx=18, pady=14)
        status_card.pack(fill="x")
        tk.Label(status_card, textvariable=self.status_text, bg="#161922", fg="#e8eaf0",
                 anchor="w", font=("Segoe UI", 10)).pack(fill="x")
        tk.Label(status_card, textvariable=self.video_timer_text, bg="#161922",
                 fg="#e8eaf0", anchor="w", font=("Segoe UI", 10)).pack(fill="x")
        progress = VideoProgressBar(status_card)
        progress.pack(fill="x", pady=10)
        self.video_progress_bars.append(progress)
        tk.Label(status_card,
                 text=f"Hardware: {self.profile.get('cpu','Unknown CPU')} | "
                      f"{self.profile.get('ram_gb',0)} GB RAM | {self.profile.get('gpu','Unknown GPU')}",
                 bg="#161922", fg="#8b91a5", anchor="w").pack(fill="x")
        tk.Label(status_card,
                 text=f"VRAM: {self.profile.get('vram_gb') if self.profile.get('vram_gb') is not None else 'unknown'} GB | "
                      f"Windows commit limit: {self.profile.get('commit_limit_gb') if self.profile.get('commit_limit_gb') is not None else 'unknown'} GB | "
                      f"Install drive free at scan: {self.profile.get('disk_free_gb') if self.profile.get('disk_free_gb') is not None else 'unknown'} GB",
                 bg="#161922", fg="#8b91a5", anchor="w").pack(fill="x")
        tk.Label(status_card, text=f"CPU budget: {self.colorizer.cpu_thread_limit} threads; GPU chunk workers: "
                                   f"up to {self.profile.get('recommended_workers', 1)}",
                 bg="#161922", fg="#8b91a5", anchor="w").pack(fill="x", pady=(5, 0))

        bottom = tk.Label(body,
                          text="Learns locally in %APPDATA%\\AI Video Colorizer Learning",
                          bg="#0d0f14", fg="#8b91a5")
        bottom.pack(side="bottom", pady=10)



    def load_network_access_setting(self):
        try:
            with open(self.network_settings_path, "r", encoding="utf-8") as settings:
                data = json.load(settings)
            if not isinstance(data, dict) or not isinstance(data.get("enabled"), bool):
                raise ValueError("Invalid network access setting.")
            return data["enabled"]
        except FileNotFoundError:
            return True
        except (OSError, ValueError, TypeError):
            return False

    def save_network_access_setting(self, enabled):
        temporary = self.network_settings_path + ".tmp"
        try:
            with open(temporary, "w", encoding="utf-8") as settings:
                json.dump({"enabled": bool(enabled)}, settings)
            os.replace(temporary, self.network_settings_path)
        finally:
            if os.path.exists(temporary):
                os.remove(temporary)

    def network_allowed(self):
        return (
            self.network_access_enabled.is_set()
            and not self.video_rendering
        )

    def update_network_status(self):
        if self.network_access_enabled.is_set():
            message = (
                "ON: app downloads and explicitly enabled Commons learning are allowed. "
                "Learning pauses and active downloads stop during video rendering."
            )
        else:
            message = (
                "OFF: this app will not download models, access Commons, or open its "
                "online guide; Windows and other apps remain connected."
            )
        self.network_status.set(message)

    def toggle_network_access(self):
        if self._closing:
            self.network_access_var.set(False)
            return
        enabled = self.network_access_var.get()
        if enabled:
            self.network_access_enabled.set()
        else:
            self.network_access_enabled.clear()
            self.model_download_cancel.set()
        try:
            self.save_network_access_setting(enabled)
        except OSError as exc:
            messagebox.showwarning(
                APP_NAME,
                "The network setting applies for this session but could not be saved: "
                + str(exc),
                parent=self,
            )
        self.update_network_status()
        self.learning_service.start_if_enabled()
        self.refresh_learning_controls()

    def path_row(self, parent, label, variable, command, button_label):
        row = tk.Frame(parent, bg="#161922")
        tk.Label(row, text=label, width=14, anchor="w", bg="#161922", fg="#8b91a5").pack(side="left")
        tk.Entry(row, textvariable=variable, bg="#161922", fg="#e8eaf0",
                 insertbackground="white", relief="flat").pack(side="left", fill="x",
                                                                expand=True, padx=8, ipady=7)
        tk.Button(row, text=button_label, command=command, bg="#262b3a", fg="white",
                  relief="flat", padx=12).pack(side="right")
        return row

    def choose_input(self):
        path = filedialog.askopenfilename(
            title="Select Black-and-White Video",
            filetypes=[("Video", "*.mp4 *.mkv *.avi *.mov *.wmv *.mpg *.mpeg *.webm"),
                       ("All files", "*.*")]
        )
        if path:
            self.input_path.set(path)

    def choose_output(self):
        path = filedialog.asksaveasfilename(
            defaultextension=".mp4",
            filetypes=[("MP4", "*.mp4"), ("MKV", "*.mkv"), ("AVI", "*.avi"), ("MOV", "*.mov")]
        )
        if path:
            from engine import colorized_output_paths
            self.output_path.set(colorized_output_paths(path)[0])








    def save_output_settings(self):
        temporary = self.output_settings_path + ".tmp"
        with open(temporary, "w", encoding="utf-8") as f:
            json.dump(self.saved_output_settings, f, indent=2)
        os.replace(temporary, self.output_settings_path)

    def save_speed_setting(self):
        self.saved_output_settings["speed_optimized"] = bool(self.speed_optimized_var.get())
        self.save_output_settings()

    def save_low_light_setting(self):
        gallery_open = bool(self.selection_window and self.selection_window.winfo_exists())
        if (self.processing and not gallery_open) or self.preview_running or self.video_rendering:
            self.low_light_enabled_var.set(self._low_light_applied)
            messagebox.showwarning(APP_NAME, "Change dark-scene assist before starting a video job.", parent=self)
            return
        self._low_light_applied = bool(self.low_light_enabled_var.get())
        self.colorizer.set_low_light_enabled(self._low_light_applied)
        self.saved_output_settings["low_light_enabled"] = self._low_light_applied
        self.save_output_settings()
        if gallery_open:
            self.refresh_style_previews()

    def rescan(self):
        self.profile = scan_hardware(force=True)
        messagebox.showinfo(APP_NAME, "Hardware profile refreshed. Restart the program to apply its processing limits.")

    def install_ddcolor_tiny(self):
        self.install_ddcolor_model(VideoColorizer.DDCOLOR_TINY_MODEL_INDEX)

    def install_ddcolor_large(self):
        self.install_ddcolor_model(VideoColorizer.DDCOLOR_LARGE_MODEL_INDEX)

    def install_reoldify_ddcolor(self):
        self.install_ddcolor_model(VideoColorizer.REOLDIFY_DDCOLOR_MODEL_INDEX)

    def install_all_models(self):
        if self._closing:
            return
        if not self.network_allowed():
            messagebox.showinfo(
                APP_NAME,
                "Turn on this app's internet access and finish video rendering "
                "before downloading models.",
                parent=self,
            )
            return
        if self.model_install_running:
            messagebox.showinfo(
                APP_NAME, "A model download or installation is already running.",
                parent=self,
            )
            return

        neural_size = (
            MODEL_SIZE_BYTES + LARGE_MODEL_SIZE_BYTES + ARTISTIC_MODEL_SIZE_BYTES
        )
        if not messagebox.askyesno(
            "Install video models",
            "Download DDColor-Tiny, DDColor-Large and ReOldify DDColor Artistic "
            "for video colorization?\n\n"
            "Maximum download for this setup: {:.2f} GiB ({:,} bytes). "
            "Allow at least {:.2f} GiB free in the app's model folder.\n\n"
            "Existing verified models are skipped. Unverified files are never "
            "overwritten.".format(
                neural_size / (1024 ** 3), neural_size,
                neural_size / (1024 ** 3),
            ),
            parent=self,
        ):
            return
        if self._closing:
            return

        runtimes = [
            (
                "DDColor-Tiny",
                self.colorizer.neural_runtime_for_model(
                    VideoColorizer.DDCOLOR_TINY_MODEL_INDEX
                ),
            ),
            (
                "DDColor-Large",
                self.colorizer.neural_runtime_for_model(
                    VideoColorizer.DDCOLOR_LARGE_MODEL_INDEX
                ),
            ),
            (
                "ReOldify DDColor Artistic",
                self.colorizer.neural_runtime_for_model(
                    VideoColorizer.REOLDIFY_DDCOLOR_MODEL_INDEX
                ),
            ),
        ]
        installers = [
            (
                name,
                lambda progress, cancel_check, runtime=runtime:
                    runtime.download(
                        progress_cb=progress,
                        cancel_check=cancel_check,
                    ),
            )
            for name, runtime in runtimes
        ]
        self.model_download_cancel.clear()
        self.model_install_running = True
        if self.install_all_models_button is not None:
            self.install_all_models_button.configure(state="disabled")
        if self.cancel_model_download_button is not None:
            self.cancel_model_download_button.configure(state="normal")
        self.status_text.set("Preparing model downloads...")
        self._launch_worker(self.download_all_models, (installers,))

    def download_all_models(self, installers):
        cancel_check = lambda: (
            self.model_download_cancel.is_set() or not self.network_allowed()
        )

        def report_progress(name, index, count, downloaded, total):
            if downloaded is None:
                status = "Checked {} of {}: {}".format(index, count, name)
            elif total is None:
                status = "Preparing download {} of {}: {}".format(index, count, name)
            else:
                status = "Downloading {} of {} — {}: {:.0f} / {:.0f} MiB".format(
                    index, count, name,
                    downloaded / 1048576, total / 1048576,
                )
            self._schedule_ui(lambda status=status: self.status_text.set(status))

        try:
            results = install_model_bundle(
                installers,
                progress_cb=report_progress,
                cancel_check=cancel_check,
            )
            self._schedule_ui(
                lambda results=results: self.finish_model_bundle(results)
            )
        except ModelBundleCancelled as exc:
            self._schedule_ui(
                lambda completed=exc.completed:
                    self.finish_model_bundle(completed, cancelled=True)
            )
        except Exception as exc:
            error = str(exc)
            self._schedule_ui(
                lambda error=error: self.finish_model_bundle([], fatal_error=error)
            )

    def finish_model_bundle(self, results, cancelled=False, fatal_error=None):
        self.model_install_running = False
        self.model_download_cancel.clear()
        if self.install_all_models_button is not None:
            self.install_all_models_button.configure(state="normal")
        if self.cancel_model_download_button is not None:
            self.cancel_model_download_button.configure(state="disabled")
        completed = [
            "{}: {}".format(result["name"], result["path"])
            for result in results if "path" in result
        ]
        failures = [
            "{}: {}".format(result["name"], result["error"])
            for result in results if "error" in result
        ]
        if fatal_error:
            failures.append(fatal_error)
        summary = []
        if completed:
            summary.append("Downloaded or installed and verified:\n" + "\n".join(completed))
        if failures:
            summary.append("Failed:\n" + "\n".join(failures))
        if cancelled:
            summary.append(
                "Cancelled. Any models listed above remain installed only if "
                "their complete SHA-256 verification succeeded."
            )
        if not summary:
            summary.append("No model files were installed.")
        text = "\n\n".join(summary)
        if failures:
            messagebox.showerror("Model bundle result", text, parent=self)
            self.status_text.set("Model bundle finished with errors.")
        elif self._closing:
            self.status_text.set("Model downloads stopped.")
        elif cancelled:
            messagebox.showinfo("Model bundle cancelled", text, parent=self)
            self.status_text.set("Model bundle cancelled.")
        else:
            messagebox.showinfo("Model bundle complete", text, parent=self)
            if len(completed) == 3:
                self.status_text.set("All three video models are installed and verified.")
            else:
                self.status_text.set("Model bundle finished.")
        if self.scenes and completed:
            self.refresh_style_previews()

    def cancel_model_downloads(self):
        if self.model_install_running:
            self.model_download_cancel.set()
            self.status_text.set("Cancelling model bundle after the current chunk...")

    def install_ddcolor_model(self, model_index):
        if self._closing:
            return
        if not self.network_allowed():
            messagebox.showinfo(
                APP_NAME,
                "Turn on this app's internet access and finish video rendering "
                "before downloading DDColor.",
                parent=self,
            )
            return
        if self.model_install_running:
            messagebox.showinfo(APP_NAME, "A DDColor model is already downloading.")
            return
        if self.processing or self.preview_running or self.video_rendering:
            messagebox.showinfo(
                APP_NAME,
                "Close the style gallery and finish video work before downloading a model. "
                "Then select the engine again to install it.",
                parent=self.selection_window or self,
            )
            return
        runtime = self.colorizer.neural_runtime_for_model(model_index)
        state = runtime.status()
        model_name = state["model"]
        size_description = "{:.0f} MiB / {:,} bytes".format(
            state["size_bytes"] / 1048576, state["size_bytes"]
        )
        if runtime.variant == "tiny":
            performance_description = (
                "It uses the faster, smaller model. The app will store the verified "
                "checkpoint in your AI Video Colorizer Learning folder."
            )
        elif runtime.variant == "large":
            performance_description = (
                "It produces richer results than Tiny on the included local test, but "
                "runs much more slowly on CPU (about 10 seconds to load and 13 seconds "
                "per 720p frame on this test machine). It is not a temporal video model. "
                "The smaller Tiny model remains available as a faster alternative."
            )
        else:
            performance_description = (
                "This is the separate DDColor Artistic ConvNeXt-L checkpoint chosen "
                "by ReOldify's ddcolor option, not a separate ReOldify architecture "
                "or the same weights as DDColor-Large. It is expected to have similar "
                "CPU cost to DDColor-Large; this checkpoint has not been benchmarked "
                "in this app. The Hugging Face model card describes training on "
                "ImageNet plus private data and says the training omitted colorfulness "
                "loss to reduce unreasonable color artifacts."
            )
        if state.get("sha256_verified"):
            messagebox.showinfo(
                APP_NAME,
                "{} is installed and SHA-256 verified.".format(model_name),
            )
            if self.scenes:
                self.refresh_style_previews()
            return
        if not messagebox.askyesno(
            "Install {}".format(model_name),
            "Download the {} checkpoint ({})?\n\n".format(
                model_name, size_description
            )
            + "This is an Apache-2.0-licensed neural image-colorization model. "
            + performance_description
            + " The app verifies the exact published file size and SHA-256 before use.",
        ):
            return
        if self._closing:
            return
        self.model_install_running = True
        self.model_download_cancel.clear()
        if self.cancel_model_download_button is not None:
            self.cancel_model_download_button.configure(state="normal")
        self._launch_worker(self.download_ddcolor_model, (runtime, model_name))

    def download_ddcolor_tiny(self):
        self.download_ddcolor_model(self.colorizer.model_runtime, "DDColor-Tiny")

    def download_ddcolor_model(self, runtime, model_name):
        try:
            self.after(0, lambda: self.status_text.set(
                "Downloading {}; SHA-256 verification pending...".format(model_name)
            ))
            path = runtime.download(
                lambda downloaded, total: self.after(0, lambda: self.status_text.set(
                    "Downloading {}: {:.0f} MiB".format(
                        model_name, downloaded / 1048576
                    )
                    + (f" / {total / 1048576:.0f} MiB" if total else "")
                )
                ),
                cancel_check=lambda: (
                    self.model_download_cancel.is_set()
                    or not self.network_allowed()
                ),
            )
            self.after(0, lambda: self.single_model_downloaded(model_name, path))
        except Exception as exc:
            if not self.model_download_cancel.is_set() and self.network_allowed():
                error = str(exc)
                self.after(0, lambda error=error: messagebox.showerror(APP_NAME, error))
            else:
                self._schedule_ui(lambda: self.status_text.set(
                    "{} download cancelled, or app network access is off."
                    .format(model_name)
                ))
        finally:
            self._schedule_ui(self.finish_single_model_download)

    def finish_single_model_download(self):
        self.model_install_running = False
        self.model_download_cancel.clear()
        if self.cancel_model_download_button is not None:
            self.cancel_model_download_button.configure(state="disabled")

    def single_model_downloaded(self, model_name, path):
        if self._closing:
            return
        messagebox.showinfo(
            APP_NAME,
            "{} installed and SHA-256 verified:\n{}".format(model_name, path),
        )
        if self.scenes:
            self.refresh_style_previews()

    def begin_video_job(self):
        self.video_job_id += 1
        self.video_timer = None
        self.video_timer_accepting = True
        self.video_progress_value = None
        self.progress_var.set(0)
        self.video_timer_text.set("Video timer: starting...")
        return self.video_job_id

    def video_phase(self, job, name):
        self.video_ui_queue.put((job, "phase", (name, time.monotonic())))
        from color_review import repair_stage_details
        details = repair_stage_details(name)
        if details:
            self.video_detail(job, " | Now: " + details[0] + " | Next up: " + details[1])

    def video_progress(self, job, done, total):
        self.video_ui_queue.put((job, "progress", (done, total, time.monotonic())))

    def video_detail(self, job, detail):
        self.video_ui_queue.put((job, "detail", detail))

    def video_ui(self, job, callback):
        self.video_ui_queue.put((job, "call", callback))

    def finish_video_timer(self, job, text, success=False):
        self.video_ui_queue.put((job, "finish", (text, success)))

    def update_video_timer(self):
        while True:
            try:
                job, kind, value = self.video_ui_queue.get_nowait()
            except queue.Empty:
                break
            if job != self.video_job_id:
                continue
            if kind == "call":
                value()
            elif kind == "finish":
                value, success = value
                self.video_timer = None
                if not self.video_timer_accepting:
                    value = "Video operation stopped."
                    success = False
                self.video_timer_accepting = False
                self.video_progress_value = 1.0 if success else 0.0
                self.video_timer_text.set(value)
            elif self.video_timer_accepting and kind == "phase":
                self.video_timer = StageTimer(*value)
                self.status_text.set(value[0] + "...")
                self.video_progress_value = None
                self.progress_var.set(0)
            elif self.video_timer_accepting and kind == "progress" and self.video_timer:
                self.video_timer.update(*value)
                done, _, _ = value
                total = self.video_timer.total
                if total:
                    self.progress_var.set(min(100, max(0, 100 * done / total)))
                    self.video_progress_value = min(1.0, max(0.0, done / total))
                else:
                    self.video_progress_value = None
            elif self.video_timer_accepting and kind == "detail" and self.video_timer:
                self.video_timer.detail = value
        now = time.monotonic()
        if self.video_timer:
            self.video_timer_text.set(self.video_timer.text(now))
        self.video_progress_bars = [
            bar for bar in self.video_progress_bars if bar.winfo_exists()
        ]
        for bar in self.video_progress_bars:
            bar.draw(self.video_progress_value, now)
        self.after(250, self.update_video_timer)

    def refresh_style_previews(self):
        if self._closing:
            return
        if getattr(self, "preview_running", False):
            messagebox.showwarning(APP_NAME, "Wait for the scene color preview to finish.", parent=self)
            return
        if self.selection_window and self.selection_window.winfo_exists():
            self.selection_window.destroy()
        self.status_text.set("Rendering colorization previews...")
        self.colorizer.cancelled = False
        job = self.begin_video_job()
        work_dir = os.path.join(
            os.path.dirname(self.output_path.get()), "_AI_Video_Colorizer_Previews"
        )
        self._launch_worker(
            self._render_style_previews, (job, work_dir, self.selected_model)
        )

    def _render_style_previews(self, job, work_dir, model_index):
        try:
            self.video_phase(job, "Generating style previews")
            frame = self.preview_scene.representative
            previews = self.colorizer.generate_engine_previews(
                frame, work_dir,
                progress_cb=lambda done, total: self.video_progress(job, done, total),
            )
            if self.colorizer.cancelled:
                raise RuntimeError("Style preview generation cancelled.")
            self.finish_video_timer(job, "Style previews ready.", success=True)
            self.video_ui(job, lambda: self.show_completed_previews(previews))
        except Exception as exc:
            error = (str(exc) if self.colorizer.cancelled else
                     colorizer_diagnostics.error_message(exc, "Generating style previews"))
            self.finish_video_timer(job, "Style preview generation stopped." if
                                    self.colorizer.cancelled else "Style preview generation failed.")
            self.video_ui(job, lambda: self.video_preparation_failed(error))

    def cancel(self):
        if self.model_install_running:
            self.cancel_model_downloads()
            return
        self.colorizer.cancel()
        self.video_timer = None
        self.video_timer_accepting = False
        self.video_progress_value = 0.0
        self.video_timer_text.set("Video timer: stopping...")
        self.progress_var.set(0)
        self.status_text.set("Cancelling...")

    def start(self):
        if self._closing:
            return
        if self.processing or self.preview_running or self.video_rendering:
            messagebox.showinfo(APP_NAME, "Processing is already running.")
            return
        if self.model_install_running:
            messagebox.showwarning(
                APP_NAME,
                "A model download is active. Wait for it to finish or turn off this "
                "app's internet access to cancel it before starting a video job.",
                parent=self,
            )
            return
        if not self.input_path.get() or not os.path.isfile(self.input_path.get()):
            messagebox.showwarning(APP_NAME, "Choose a valid input video.")
            return
        if not any(self.colorizer.neural_runtime_for_model(i).verify() for i in (
                VideoColorizer.DDCOLOR_TINY_MODEL_INDEX, VideoColorizer.DDCOLOR_LARGE_MODEL_INDEX,
                VideoColorizer.REOLDIFY_DDCOLOR_MODEL_INDEX)):
            self.install_ddcolor_model(VideoColorizer.DDCOLOR_TINY_MODEL_INDEX)
            return
        settings = SettingsDialog(self, self.profile, self.saved_output_settings)
        self.wait_window(settings)
        if self._closing or not settings.result:
            return
        if not self.output_path.get():
            messagebox.showwarning(APP_NAME, "Choose an output video location.")
            return
        self.saved_output_settings.update(settings.result)
        self.save_output_settings()
        self.settings = dict(settings.result)
        if self.speed_optimized_var.get():
            self.settings["quality_mode"] = "Fast"
        self.processing = True
        self.colorizer.cancelled = False
        self.learning_service.start_if_enabled()
        job = self.begin_video_job()
        input_path = self.input_path.get()
        work_dir = os.path.join(
            os.path.dirname(self.output_path.get()), "_AI_Video_Colorizer_Previews"
        )
        self._launch_worker(
            self.scan_and_preview,
            (job, input_path, work_dir, self.selected_model),
        )

    def scan_and_preview(self, job, input_path, work_dir, model_index):
        try:
            self.video_ui(job, lambda: self.status_text.set(
                "Scanning scenes for automatic local colorization..."
            ))
            self.colorizer.guided_corrections = {}
            self.colorizer.object_guides = {}
            self.video_ui(job, lambda: self.correction_count.set(
                "No guided object corrections"
            ))
            phase = lambda name: self.video_phase(job, name)
            progress = lambda done, total: self.video_progress(job, done, total)
            fps, total, scenes = self.colorizer.detect_scenes(
                input_path, phase_cb=phase, progress_cb=progress,
                scene_count_cb=lambda count: self.video_detail(
                    job, " | Scenes found: {}".format(count)
                ),
            )
            self.source_fps = fps
            self.source_total = total
            self.scene_plan = self.colorizer.automatic_scene_plan(input_path, fps, total, phase, progress)
            self.scenes = scenes
            self.colorizer.scenes = scenes
            if not scenes:
                raise RuntimeError("No scenes were detected.")
            phase("Analyzing scene objects")
            self.colorizer.analyze_scene_objects(scenes, progress_cb=progress)
            yolo_warning = self.colorizer.object_recognizer.yolo_warning
            if yolo_warning:
                self.colorizer.object_recognizer.yolo_warning = None
                self.video_ui(
                    job,
                    lambda warning=yolo_warning: messagebox.showwarning(
                        APP_NAME,
                        warning
                        + "\n\nColorization will continue with the available "
                        "face detection and manual object-guidance tools.",
                    ),
                )
            self.preview_scene = self.colorizer.choose_preview_frame(
                input_path, total, scenes
            )
            preview_source = self.preview_scene.representative
            phase("Generating style previews")
            previews = self.colorizer.generate_engine_previews(
                preview_source, work_dir, progress_cb=progress
            )
            if self.colorizer.cancelled:
                raise RuntimeError("Video preparation cancelled.")
            self.finish_video_timer(job, "Scene scan and style previews ready.", success=True)
            self.video_ui(job, lambda: self.show_completed_previews(previews))
        except Exception as exc:
            error = (str(exc) if self.colorizer.cancelled else
                     colorizer_diagnostics.error_message(exc, "Video preparation"))
            self.finish_video_timer(job, "Video preparation stopped." if
                                    self.colorizer.cancelled else "Video preparation failed.")
            self.video_ui(job, lambda: self.video_preparation_failed(error))

    def video_preparation_failed(self, error):
        self.processing = False
        self.learning_service.start_if_enabled()
        if self.colorizer.cancelled:
            self.status_text.set("Video preparation stopped.")
        else:
            self.status_text.set("Video preparation failed.")
            messagebox.showerror(APP_NAME, error)

    def show_completed_previews(self, previews):
        if self.colorizer.cancelled:
            self.processing = False
            self.learning_service.start_if_enabled()
            self.status_text.set("Video preparation stopped.")
            return
        self.open_preview_window(previews)

    def open_preview_window(self, previews):
        if self.selection_window and self.selection_window.winfo_exists():
            self.selection_window.destroy()
        window = tk.Toplevel(self)
        self.selection_window = window
        window.title("Choose a Colorization Option")
        try:
            window_width = min(1700, int(window.winfo_screenwidth()) - 40)
            window_height = min(920, int(window.winfo_screenheight()) - 80)
        except (TypeError, ValueError):
            window_width, window_height = 1240, 760
        window.geometry("%dx%d" % (window_width, window_height))
        tile_width = max(200, (window_width - 90) // 5 - 28)
        self._tile_size = (tile_width, tile_width * 9 // 16)
        window.configure(bg="#0d0f14")
        window.protocol("WM_DELETE_WINDOW", self.close_preview_window)
        self._tile_buttons = {}
        self._tile_entries = {}
        self._live_job = None
        tk.Label(
            window,
            text="Neural Color Variations - 5 from each engine",
            bg="#0d0f14", fg="#e8eaf0", font=("Segoe UI Semibold", 18),
        ).pack(pady=12)
        tk.Label(
            window,
            text="Rows are ordered by still-preview speed, not video speed. Colors are plausible estimates. Github AI Colorize uses Tiny for the still; its motion consistency appears in video. Select a variation and press Start.",
            bg="#0d0f14", fg="#8b91a5", wraplength=950, justify="center",
        ).pack(pady=(0, 8))
        palette_controls = tk.Frame(window, bg="#0d0f14")
        palette_controls.pack(fill="x", padx=18, pady=(0, 8))
        tk.Label(palette_controls, text="Color saturation (0 = no color, 100 = full)", bg="#0d0f14", fg="#e8eaf0").grid(
            row=0, column=0, sticky="w"
        )
        self.chroma_boost = tk.Scale(
            palette_controls, from_=0, to=100, orient="horizontal", length=180,
            showvalue=True, bg="#0d0f14", fg="#e8eaf0", highlightthickness=0,
            troughcolor="#262b3a", command=self._set_chroma_boost,
        )
        engine = getattr(self, "colorizer", None)
        self.chroma_boost.set(int(round(getattr(engine, "chroma_gain", 0.9) / CHROMA_FULL * 100)))
        self.chroma_boost.grid(row=0, column=1, padx=8)
        tk.Label(palette_controls, text="Object category", bg="#0d0f14", fg="#e8eaf0").grid(
            row=0, column=2, sticky="w", padx=(12, 0)
        )
        self.palette_category = tk.StringVar(value="Stone / masonry")
        ttk.Combobox(
            palette_controls, textvariable=self.palette_category,
            values=list(DEFAULT_PALETTES), state="readonly", width=25,
        ).grid(row=0, column=3, padx=8)
        tk.Button(
            palette_controls, text="Edit palette color", command=self.edit_palette_color,
            bg="#262b3a", fg="white", relief="flat", padx=8, pady=5,
        ).grid(row=0, column=4, padx=6)
        tk.Label(palette_controls, text="Mask blend", bg="#0d0f14", fg="#e8eaf0").grid(
            row=1, column=0, sticky="w"
        )
        self.object_strength = tk.Scale(
            palette_controls, from_=10, to=100, orient="horizontal", length=180,
            showvalue=True, bg="#0d0f14", fg="#e8eaf0", highlightthickness=0,
            troughcolor="#262b3a", command=self._set_object_strength,
        )
        self.object_strength.set(55)
        self.object_strength.grid(row=1, column=1, padx=8)
        tk.Label(palette_controls, text="Variation saturation", bg="#0d0f14", fg="#e8eaf0").grid(
            row=1, column=2, sticky="w", padx=(12, 0)
        )
        self.style_strength_scale = tk.Scale(
            palette_controls, from_=0, to=100, orient="horizontal", length=180,
            showvalue=True, bg="#0d0f14", fg="#e8eaf0", highlightthickness=0,
            troughcolor="#262b3a", command=self._set_style_strength,
        )
        self.style_strength_scale.set(int(round(getattr(engine, "style_strength", 0.6) * 100)))
        self.style_strength_scale.grid(row=1, column=3, padx=8)
        tk.Label(palette_controls, text="Brightness (darker ← → lighter)", bg="#0d0f14", fg="#e8eaf0").grid(
            row=2, column=0, sticky="w"
        )
        self.brightness_scale = tk.Scale(
            palette_controls, from_=-50, to=50, orient="horizontal", length=180,
            showvalue=True, bg="#0d0f14", fg="#e8eaf0", highlightthickness=0,
            troughcolor="#262b3a", command=self._set_brightness,
        )
        self.brightness_scale.set(int(getattr(engine, "brightness", 10)))
        self.brightness_scale.grid(row=2, column=1, padx=8)
        tk.Label(palette_controls, text="Reduce red-orange cast", bg="#0d0f14", fg="#e8eaf0").grid(
            row=2, column=2, sticky="w", padx=(12, 0)
        )
        self.warm_cast_scale = tk.Scale(
            palette_controls, from_=0, to=100, orient="horizontal", length=180,
            showvalue=True, bg="#0d0f14", fg="#e8eaf0", highlightthickness=0,
            troughcolor="#262b3a", command=self._set_warm_cast_reduction,
        )
        self.warm_cast_scale.set(int(round(getattr(engine, "warm_cast_reduction", 0.4) * 100)))
        self.warm_cast_scale.grid(row=2, column=3, padx=8)
        tk.Label(
            palette_controls,
            text="Adjustments affect the full video; red-orange reduction also mutes genuinely warm objects.",
            bg="#0d0f14", fg="#8b91a5",
        ).grid(row=3, column=0, columnspan=5, sticky="w")
        guide_row = tk.Frame(window, bg="#0d0f14")
        guide_row.pack(fill="x", padx=12)
        tk.Button(guide_row, text="Guide an object color in a scene",
                  command=self.start_guided_correction, bg="#6a49f0", fg="white",
                  relief="flat", padx=12, pady=7).pack(side="left", padx=6)
        tk.Button(guide_row, text="Clear guided corrections",
                  command=self.clear_guided_corrections, bg="#2f3547", fg="white",
                  relief="flat", padx=12, pady=7).pack(side="left", padx=6)
        tk.Button(guide_row, text="Preview a dark scene", command=self.preview_dark_scene,
                  bg="#2f3547", fg="white", relief="flat", padx=12, pady=7).pack(side="left", padx=6)
        tk.Checkbutton(guide_row, text="Dark-scene assist (rebuild previews)",
                       variable=self.low_light_enabled_var, command=self.save_low_light_setting,
                       bg="#0d0f14", fg="#e8eaf0", selectcolor="#262b3a",
                       activebackground="#0d0f14", activeforeground="white").pack(side="left", padx=6)
        self.correction_count = tk.StringVar(value="No guided object corrections")
        tk.Label(guide_row, textvariable=self.correction_count,
                 bg="#0d0f14", fg="#8b91a5").pack(side="left", padx=8)
        scene_row = tk.Frame(window, bg="#0d0f14")
        scene_row.pack(fill="x", padx=12)
        tk.Button(scene_row, text="Review scene treatments", command=self.review_scene_treatments,
                  bg="#2f3547", fg="white", relief="flat", padx=12, pady=7).pack(side="left", padx=6)
        tk.Button(scene_row, text="Install / run automatic scene detection", command=self.suggest_scene_treatments,
                  bg="#2f3547", fg="white", relief="flat", padx=12, pady=7).pack(side="left", padx=6)
        if not os.path.isdir(os.path.join(self.learned_dir, "models", "siglip-scene")):
            tk.Label(scene_row, text="Automatic evening/night detection is off until the optional model is installed.",
                     bg="#0d0f14", fg="#e8eaf0").pack(side="left", padx=6)
        self.variation_choice = tk.IntVar(value=-1)
        start_button = tk.Button(
            window, text="Start processing selected video", state="disabled",
            command=self.start_selected_video, bg="#6a49f0", fg="white",
            disabledforeground="#e8eaf0", relief="flat",
            font=("Segoe UI Semibold", 12), padx=16, pady=8,
        )
        start_button.pack(fill="x", padx=18, pady=(4, 6), before=guide_row)
        self.start_selected_button = start_button

        def on_tick():
            index = self.variation_choice.get()
            entry = self._tile_entries.get(index)
            if entry and self.select_variation(entry[1], entry[0]):
                start_button.config(state="normal")
            else:
                start_button.config(state="disabled")

        gallery = tk.Frame(window, bg="#0d0f14")
        gallery.pack(fill="both", expand=True)
        canvas = tk.Canvas(gallery, bg="#0d0f14", highlightthickness=0)
        scrollbar = ttk.Scrollbar(gallery, orient="vertical", command=canvas.yview)
        canvas.configure(yscrollcommand=scrollbar.set)
        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        canvas.bind(
            "<Enter>",
            lambda _event: canvas.bind_all(
                "<MouseWheel>",
                lambda event: canvas.yview_scroll(
                    -int(event.delta / 120), "units"
                ),
            ),
        )
        canvas.bind("<Leave>", lambda _event: canvas.unbind_all("<MouseWheel>"))
        frame = tk.Frame(canvas, bg="#0d0f14")
        canvas.create_window((0, 0), window=frame, anchor="nw")
        for column_index in range(5):
            frame.grid_columnconfigure(column_index, weight=1)

        engine_rows = {}
        for position, preview in enumerate(previews):
            model_index = preview.get("model_index", self.selected_model)
            if model_index not in engine_rows:
                row_number = len(engine_rows) * 2
                engine_rows[model_index] = [row_number, 0]
                tk.Label(
                    frame, bg="#0d0f14", fg="#a78bfa",
                    text="#{} {}{}".format(
                        preview.get("speed_rank", len(engine_rows) + 1),
                        VideoColorizer.MODEL_NAMES[model_index],
                        " - fastest" if preview.get("speed_rank") == 1 else
                        "  ({:.1f}s on this frame)".format(preview["engine_seconds"])
                        if "engine_seconds" in preview else ""),
                    font=("Segoe UI Semibold", 12), anchor="w",
                ).grid(row=row_number, column=0, columnspan=5, sticky="w", padx=12, pady=(8, 0))
            row_number, column = engine_rows[model_index]
            engine_rows[model_index][1] += 1
            gallery_id = position
            self._tile_entries[gallery_id] = (model_index, preview["index"])
            card = tk.Frame(frame, bg="#161922", padx=6, pady=6)
            with Image.open(preview["path"]) as original:
                img = original.copy()
            img.thumbnail(self._tile_size, Image.Resampling.LANCZOS)
            photo = ImageTk.PhotoImage(img)
            card.image = photo
            image_button = tk.Button(
                card, image=photo, bg="#161922", relief="flat",
                command=lambda p=preview: self.open_large_preview(window, p),
            )
            image_button.pack()
            self._tile_buttons[gallery_id] = image_button
            tk.Checkbutton(
                card, text="Select " + preview["name"], variable=self.variation_choice,
                onvalue=gallery_id, offvalue=-1, command=on_tick,
                bg="#161922", fg="#e8eaf0", selectcolor="#0d0f14",
                activebackground="#161922", activeforeground="#ffffff",
            ).pack(pady=(4, 0))
            name_label = tk.Label(card, text=preview["name"], bg="#161922", fg="#e8eaf0",
                                  font=("Segoe UI", 9))
            name_label.pack(pady=5)
            category_label = tk.Label(card, text="Engine: " + VideoColorizer.MODEL_NAMES[model_index],
                                      bg="#161922", fg="#a78bfa",
                                      font=("Segoe UI", 8))
            category_label.pack()
            description_label = tk.Label(
                card, text=preview.get("description", ""), bg="#161922",
                fg="#8b91a5", font=("Segoe UI", 8), wraplength=self._tile_size[0],
                justify="center",
            )
            description_label.pack(pady=(2, 0))
            for widget in (card, name_label, category_label, description_label):
                widget.bind("<Button-1>", lambda _e, p=preview: self.open_large_preview(window, p))
            card.grid(row=row_number + 1, column=column, padx=8, pady=6)
        frame.update_idletasks()
        canvas.configure(scrollregion=canvas.bbox("all"))

    def close_preview_window(self):
        if getattr(self, "preview_running", False):
            messagebox.showwarning(APP_NAME, "Wait for the current preview or scene analysis to finish.", parent=self)
            return
        if self.selection_window and self.selection_window.winfo_exists():
            self.selection_window.destroy()
        self.selection_window = None
        self.processing = False
        self.learning_service.start_if_enabled()

    def suggest_scene_treatments(self):
        if self.preview_running:
            messagebox.showwarning(APP_NAME, "Wait for the current preview or scene analysis to finish.", parent=self)
            return
        directory = os.path.join(self.learned_dir, "models", "siglip-scene")
        if not os.path.isdir(directory):
            if not self.network_allowed():
                messagebox.showwarning(APP_NAME, "Enable this app's internet access to install the optional scene model.",
                                       parent=self.selection_window)
                return
            if not messagebox.askyesno(
                    APP_NAME,
                    "Download the optional local SigLIP scene classifier (about 775 MiB)? "
                    "The model files are verified. Your video stays on this computer. "
                    "Detected evening and night scenes will be treated automatically; classifications are estimates.",
                    parent=self.selection_window):
                return
        self.preview_running = True
        self.colorizer.cancelled = False
        job = self.begin_video_job()
        input_path = self.input_path.get()
        ranges = list(self.colorizer.all_scene_ranges)

        def worker():
            try:
                from scene_classifier import SceneClassifier, download
                self.video_phase(job, "Preparing optional scene classifier")
                download(directory, self.network_allowed,
                         progress=lambda done, total: self.video_progress(job, done, total),
                         cancel_check=lambda: self.colorizer.cancelled)
                self.video_rendering = True
                if self.colorizer._file_sha256(input_path, cancel_check=lambda: self.colorizer.cancelled) != self.colorizer.scene_source_digest:
                    raise RuntimeError("The input video changed since the scan. Scan it again.")
                classifier = SceneClassifier(directory)
                capture = self.colorizer._open_capture(input_path)
                suggestions = {}
                try:
                    if not capture.isOpened():
                        raise RuntimeError("Could not open the scanned video.")
                    self.video_phase(job, "Suggesting treatments for all scene ranges")
                    for count, scene in enumerate(ranges, 1):
                        if self.colorizer.cancelled:
                            raise RuntimeError("Scene analysis cancelled.")
                        capture.set(cv2.CAP_PROP_POS_FRAMES,
                                    scene.start_frame + (scene.end_frame - scene.start_frame) // 2)
                        ok, frame = capture.read()
                        if not ok:
                            raise RuntimeError("Could not read scene %d." % (scene.index + 1))
                        suggestions[scene.index] = classifier.classify(frame)
                        self.video_progress(job, count, len(ranges))
                finally:
                    capture.release()
                if self.colorizer._file_sha256(input_path, cancel_check=lambda: self.colorizer.cancelled) != self.colorizer.scene_source_digest:
                    raise RuntimeError("The input video changed during scene analysis. Scan it again.")
                error = None
            except Exception as exc:
                suggestions = None
                error = colorizer_diagnostics.error_message(exc, "Scene treatment suggestions")

            def finish():
                self.preview_running = False
                self.video_rendering = False
                if self._closing:
                    return
                if error:
                    messagebox.showerror(APP_NAME, error, parent=self)
                elif self.selection_window and self.selection_window.winfo_exists():
                    from scene_plan import build
                    self.scene_plan = build(self.colorizer.scene_source_digest, self.source_fps,
                                            self.source_total, ranges, suggestions)
                    self.status_text.set("Automatic scene treatments ready for %d ranges."
                                         % len(self.scene_plan["ranges"]))
            self.finish_video_timer(job, "Scene suggestions failed." if error else "Scene suggestions ready.",
                                    success=not error)
            self.video_ui(job, finish)
        self._launch_worker(worker, ())

    def review_scene_treatments(self, suggestions=None):
        if self.preview_running:
            messagebox.showwarning(APP_NAME, "Wait for the current preview or scene analysis to finish.", parent=self)
            return
        ranges = self.colorizer.all_scene_ranges
        if not ranges:
            messagebox.showwarning(APP_NAME, "Scan a video before reviewing scene treatments.", parent=self)
            return
        window = tk.Toplevel(self.selection_window)
        window.title("Review scene treatments")
        window.geometry("900x600")
        tk.Label(window, text="Suggestions are estimates, not recovered original colors. "
                 "Uncertain ranges use your selected baseline. Select rows to change them.").pack(pady=8)
        frame = ttk.Frame(window)
        frame.pack(fill="both", expand=True, padx=10)
        preview = ttk.Label(frame, text="Select a range to see its source frame.")
        preview.pack(side="right", padx=10)
        table = ttk.Treeview(frame, columns=("time", "suggestion", "choice"), show="headings", selectmode="extended")
        for key, title, width in (("time", "Time range", 260), ("suggestion", "Suggestion", 180),
                                  ("choice", "Treatment", 220)):
            table.heading(key, text=title)
            table.column(key, width=width)
        scroll = ttk.Scrollbar(frame, orient="vertical", command=table.yview)
        table.configure(yscrollcommand=scroll.set)
        table.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")
        old_choices = {item["start"]: item["look"] for item in (getattr(self, "scene_plan", None) or {}).get("ranges", [])}
        choices = {}

        def timestamp(number):
            seconds = number / self.source_fps
            return "%02d:%02d:%06.3f" % (int(seconds // 3600), int(seconds // 60) % 60, seconds % 60)

        for scene in ranges:
            suggestion = (suggestions or {}).get(scene.index, "unchanged")
            choice = old_choices.get(scene.start_frame, suggestion if suggestions is not None else "unchanged")
            choices[scene.index] = choice
            table.insert("", "end", iid=str(scene.index),
                         values=(timestamp(scene.start_frame) + " - " + timestamp(scene.end_frame + 1),
                                 suggestion if suggestions is not None else "not analyzed", choice))
        by_index = {scene.index: scene for scene in ranges}
        def show_frame(_event):
            selection = table.selection()
            if not selection:
                return
            scene = by_index[int(selection[0])]
            capture = self.colorizer._open_capture(self.input_path.get())
            try:
                capture.set(cv2.CAP_PROP_POS_FRAMES,
                            scene.start_frame + (scene.end_frame - scene.start_frame) // 2)
                ok, image = capture.read()
            finally:
                capture.release()
            if not ok:
                preview.configure(image="", text="Could not read the selected frame.")
                return
            image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            image.thumbnail((360, 260), Image.Resampling.LANCZOS)
            preview.image = ImageTk.PhotoImage(image)
            preview.configure(image=preview.image, text="")
        table.bind("<<TreeviewSelect>>", show_frame)
        controls = ttk.Frame(window)
        controls.pack(fill="x", padx=10, pady=10)
        def assign(look):
            for row in table.selection():
                choices[int(row)] = look
                table.set(row, "choice", look)
        for label, look in (("Use baseline", "unchanged"), ("Evening: Artistic 40", "evening"),
                            ("Night: Large 80", "night")):
            ttk.Button(controls, text=label, command=lambda value=look: assign(value)).pack(side="left", padx=4)
        def apply():
            from scene_plan import build
            self.scene_plan = build(self.colorizer.scene_source_digest, self.source_fps,
                                    self.source_total, ranges, choices)
            self.status_text.set("Scene treatments approved for %d ranges." % len(self.scene_plan["ranges"]))
            window.destroy()
        ttk.Button(controls, text="Apply reviewed plan", command=apply).pack(side="right", padx=4)
        ttk.Button(controls, text="Cancel", command=window.destroy).pack(side="right", padx=4)

    def preview_dark_scene(self):
        if getattr(self, "preview_running", False):
            messagebox.showwarning(APP_NAME, "Wait for the scene color preview to finish.", parent=self)
            return
        candidates = []
        for scene in self.scenes:
            frame = scene.representative
            if frame is None or not frame.size:
                continue
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
            brightness = float(np.mean(gray))
            if 4 <= brightness <= 90:
                candidates.append((brightness, scene))
        if not candidates:
            messagebox.showinfo(APP_NAME, "No dark scene was found among the scanned scene images.",
                                parent=self.selection_window)
            return
        self.preview_scene = min(candidates, key=lambda item: item[0])[1]
        self.refresh_style_previews()

    def select_variation(self, style_index, model_index=None):
        if self._closing:
            return False
        if model_index is not None:
            self.selected_model = model_index
        if not isinstance(style_index, int) or not 0 <= style_index < len(self.colorizer.STYLES):
            messagebox.showerror(APP_NAME, "The selected color variation is invalid.", parent=self)
            return False
        self.selected_style = style_index
        self.status_text.set(
            "Selected {} variation: {}".format(
                VideoColorizer.MODEL_NAMES[self.selected_model],
                self.colorizer.STYLES[style_index],
            )
        )
        return True

    def start_guided_correction(self):
        if not self.scenes:
            messagebox.showwarning(APP_NAME, "Scan a video before adding a scene correction.")
            return
        if self.preview_running:
            messagebox.showwarning(APP_NAME, "Wait for the current preview to finish.", parent=self)
            return
        if self.selected_style is None:
            messagebox.showwarning(APP_NAME, "Select a color variation first.", parent=self.selection_window)
            return
        time_text = simpledialog.askstring(
            "Choose scene", "Enter the time of the object (HH:MM:SS or seconds):",
            parent=self.selection_window,
        )
        if time_text is None:
            return
        try:
            frame_number = int(parse_scene_time(time_text) * self.source_fps)
            selected_range = next(
                scene for scene in self.colorizer.all_scene_ranges
                if scene.start_frame <= frame_number <= scene.end_frame
            )
        except (ValueError, StopIteration):
            messagebox.showwarning(APP_NAME, "Enter a valid time within the scanned video.",
                                   parent=self.selection_window)
            return
        input_path = self.input_path.get()

        def save_correction(scene, correction):
            if not any(item.index == scene.index for item in self.colorizer.scenes):
                self.colorizer.scenes.append(scene)
                self.colorizer.scenes.sort(key=lambda item: item.start_frame)
            existing = self.colorizer.guided_corrections.get(scene.index, [])
            if isinstance(existing, dict):
                existing = [existing]
            existing.append(correction)
            self.colorizer.guided_corrections[scene.index] = existing
            count = sum(
                len(value) if isinstance(value, list) else 1
                for value in self.colorizer.guided_corrections.values()
            )
            self.correction_count.set(
                "%d object correction%s ready" % (count, "" if count == 1 else "s")
            )
            self.status_text.set("Object color guide saved for scene %d." % (scene.index + 1))

        window = self.selection_window
        category = self.palette_category.get()
        model_index, style_index = self.selected_model, self.selected_style
        self.preview_running = True
        self.status_text.set("Preparing scene for the color-matching guide...")

        def prepare_guide():
            try:
                engine = self.colorizer
                if engine._file_sha256(input_path, cancel_check=lambda: engine.cancelled) != engine.scene_source_digest:
                    raise RuntimeError("The input video changed since the scan. Scan it again.")
                capture = engine._open_capture(input_path)
                try:
                    if not capture.isOpened():
                        raise RuntimeError("Could not open the scanned video.")
                    capture.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
                    ok, source_frame = capture.read()
                    if not ok:
                        raise RuntimeError("Could not read the selected video frame.")
                finally:
                    capture.release()
                scene = Scene(selected_range.index, selected_range.start_frame,
                              selected_range.end_frame, engine._limit_scene_frame(source_frame))
                gray = cv2.cvtColor(scene.representative, cv2.COLOR_BGR2GRAY)
                from scene_plan import look_for
                look = look_for(getattr(self, "scene_plan", None), frame_number)
                actual_model = look["model_index"] if look else model_index
                actual_style = look["style_index"] if look else style_index
                runtime = engine.neural_runtime_for_model(actual_model)
                previous_low_light = runtime.low_light_enabled
                try:
                    if look:
                        runtime.low_light_enabled = look["low_light"]
                    color = engine.colorize_neural_frame(scene.representative, actual_model)
                finally:
                    runtime.low_light_enabled = previous_low_light
                color = engine.apply_style(color, actual_style,
                                           chroma_gain=look["chroma_gain"] if look else engine.chroma_gain)
                color = engine._reduce_warm_cast(
                    color, look["warm_cast_reduction"] if look else engine.warm_cast_reduction)
                color = engine._apply_brightness(color, engine.brightness)
                color = engine._apply_object_guidance(
                    gray, color, engine.object_guides.get(scene.index)
                )
                color = engine._apply_guided_corrections(
                    gray, color, engine.guided_corrections.get(scene.index)
                )
                error = None
            except Exception as exc:
                color = None
                error = colorizer_diagnostics.error_message(exc, "Scene color guide")

            def finish():
                self.preview_running = False
                if self._closing or not window or not window.winfo_exists():
                    return
                if error:
                    self.status_text.set("Scene color guide failed.")
                    messagebox.showerror(APP_NAME, error, parent=window)
                    return
                self.status_text.set("Scene color guide ready.")
                GuidedCorrectionDialog(
                    window, scene, lambda correction: save_correction(scene, correction),
                    self.colorizer.category_palettes, category, color_frame=color,
                )
            self._schedule_ui(finish)

        self._launch_worker(prepare_guide, ())

    def _set_chroma_boost(self, value):
        self.colorizer.chroma_gain = float(value) / 100.0 * CHROMA_FULL
        self._schedule_live_update()

    def _set_object_strength(self, value):
        self.colorizer.category_strength = float(value) / 100.0

    def _set_brightness(self, value):
        self.colorizer.brightness = int(float(value))
        self._schedule_live_update()

    def _set_style_strength(self, value):
        self.colorizer.style_strength = float(value) / 100.0
        self._schedule_live_update()

    def _set_warm_cast_reduction(self, value):
        self.colorizer.warm_cast_reduction = float(value) / 100.0
        self._schedule_live_update()

    def _schedule_live_update(self):
        if not getattr(self, "_tile_buttons", None) or getattr(self, "_live_job", None):
            return
        self._live_job = self.after(30, self._apply_live_update)

    def _apply_live_update(self):
        self._live_job = None
        buttons = getattr(self, "_tile_buttons", None)
        if not buttons or not self.selection_window or not self.selection_window.winfo_exists():
            return
        try:
            entries = getattr(self, "_tile_entries", {})
            order = sorted(entries)
            frames = self.colorizer.live_thumbnails(size=self._tile_size, entries=[entries[g] for g in order]) if order \
                else self.colorizer.live_thumbnails(size=getattr(self, '_tile_size', (210, 118)))
            for index, bgr in zip(order or range(len(frames)), frames):
                button = buttons.get(index)
                if button is None or not button.winfo_exists():
                    continue
                photo = ImageTk.PhotoImage(
                    Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                )
                button.configure(image=photo)
                button.image = photo
        except Exception as exc:
            self.status_text.set("Live preview update failed: " + str(exc))

    def open_large_preview(self, window, preview):
        PreviewWindow(
            window, preview,
            lambda style, p=preview: self.select_variation(style, p.get("model_index")),
            lambda: self.start_selected_video(from_preview=True),
            engine=self.colorizer, on_change=self._sync_gallery_after_large_change,
        )

    def _sync_gallery_after_large_change(self):
        """Keep the gallery sliders and the 20 tiles matching the enlarged view."""
        engine = self.colorizer
        for scale, value in (
            (getattr(self, "chroma_boost", None), int(round(engine.chroma_gain / CHROMA_FULL * 100))),
            (getattr(self, "brightness_scale", None), int(engine.brightness)),
            (getattr(self, "style_strength_scale", None), int(round(engine.style_strength * 100))),
            (getattr(self, "warm_cast_scale", None), int(round(engine.warm_cast_reduction * 100))),
        ):
            if scale is not None and scale.winfo_exists() and int(scale.get()) != value:
                scale.set(value)
        self._apply_live_update()

    def edit_palette_color(self):
        category = self.palette_category.get()
        bgr = self.colorizer.category_palettes.get(
            category, DEFAULT_PALETTES["Other object"]
        )
        picked = colorchooser.askcolor(
            color="#%02x%02x%02x" % (bgr[2], bgr[1], bgr[0]),
            title="Set " + category + " palette color", parent=self.selection_window,
        )
        if picked and picked[0]:
            rgb = tuple(int(value) for value in picked[0])
            self.colorizer.category_palettes[category] = (
                rgb[2], rgb[1], rgb[0]
            )

    def clear_guided_corrections(self):
        self.colorizer.guided_corrections = {}
        self.correction_count.set("No guided object corrections")
        self.status_text.set("Guided object corrections cleared.")

    def start_selected_video(self, from_preview=False):
        if self._closing:
            return False
        if self.preview_running:
            messagebox.showwarning(APP_NAME, "Wait for the short preview to finish before processing.", parent=self)
            return False
        choice = getattr(self, "variation_choice", None)
        if from_preview:
            if self.selected_style is None or self.selected_style < 0:
                messagebox.showwarning(APP_NAME, "Choose a color variation first.", parent=self)
                return False
        elif choice is not None and choice.get() >= 0:
            entry = getattr(self, "_tile_entries", {}).get(choice.get())
            if not entry or not self.select_variation(entry[1], entry[0]):
                return False
        elif choice is not None or self.selected_style is None or self.selected_style < 0:
            messagebox.showwarning(APP_NAME, "Tick one color variation first.", parent=self)
            return False
        if self.selection_window and self.selection_window.winfo_exists():
            self.selection_window.destroy()
        self.selection_window = None
        self.show_clip_choice(start_full=True)
        return True

    def show_clip_choice(self, start_full=False):
        dialog = None

        def preview_clip(set_status):
            if self._closing:
                return
            self.processing = True
            if self.preview_running:
                set_status("A short preview is already rendering.")
                return
            self.preview_running = True
            self.video_rendering = True
            self.learning_service.start_if_enabled()
            preview_dir = os.path.join(
                os.path.dirname(self.output_path.get()), "_AI_Video_Colorizer_Previews"
            )
            os.makedirs(preview_dir, exist_ok=True)
            preview_path = os.path.join(
                preview_dir, "selected_style_preview." + self.settings["container"]
            )
            set_status("Rendering a 5-second preview...")
            self.status_text.set("Rendering short preview...")
            self.colorizer.cancelled = False
            job = self.begin_video_job()
            input_path = self.input_path.get()
            settings = dict(self.settings)
            style = self.selected_style
            model_index = self.selected_model
            max_frames = max(1, int(self.source_fps * 5))

            def preview_finished(path, error=None):
                stopped = self.colorizer.cancelled
                self.finish_video_timer(
                    job, "Short preview stopped." if stopped else
                    "Short preview failed." if error else "Short preview ready.",
                    success=not stopped and not error,
                )
                def finish_on_ui():
                    self.preview_running = False
                    self.video_rendering = False
                    self.learning_service.start_if_enabled()
                    if stopped and error and "Could not remove temporary video files:" in error:
                        messagebox.showwarning(APP_NAME, error, parent=self)
                    if not dialog or not dialog.winfo_exists():
                        return
                    if stopped or self.colorizer.cancelled:
                        if error and "Could not remove temporary video files:" in error:
                            set_status("Preview stopped; temporary file cleanup failed.")
                        else:
                            set_status("Preview stopped.")
                        return
                    if error:
                        set_status("Preview failed: " + error)
                        return
                    set_status("Preview opened. Adjust the style or process the full video.")
                    try:
                        os.startfile(path)
                    except OSError as exc:
                        set_status("Preview saved to %s (could not open player: %s)" % (path, exc))
                self.video_ui(job, finish_on_ui)

            def render_preview():
                self.colorizer.process_video(
                    input_path, preview_path, style,
                    settings["codec"], settings["size_gb"],
                    progress_cb=lambda done, total: self.video_progress(job, done, total),
                    finished_cb=preview_finished,
                    quality_mode=settings["quality_mode"], max_frames=max_frames,
                    phase_cb=lambda name: self.video_phase(job, "Short preview: " + name),
                    scene_plan=getattr(self, "scene_plan", None),
                    model_index=model_index,
                )

            self._launch_worker(render_preview, ())

        def process_full():
            if self._closing:
                return
            if self.preview_running:
                if dialog:
                    dialog.set_status("Wait for the short preview to finish before full processing.")
                else:
                    self.status_text.set("Wait for the short preview to finish before full processing.")
                return
            if dialog and dialog.winfo_exists():
                dialog.destroy()
            self.video_rendering = True
            self.learning_service.start_if_enabled()
            self.colorizer.cancelled = False
            job = self.begin_video_job()
            input_path = self.input_path.get()
            output = self.output_path.get()
            settings = dict(self.settings)
            if hasattr(self, "automatic_settings_var"):
                settings["automatic_settings"] = bool(self.automatic_settings_var.get())
            settings.update(auto_review=False, repair_incomplete=False)
            ext = "." + settings["container"]
            if not output.lower().endswith(ext):
                output = os.path.splitext(output)[0] + ext
            from engine import colorized_output_paths
            title = os.path.splitext(os.path.basename(input_path))[0]
            output, _ = colorized_output_paths(os.path.join(os.path.dirname(output), title + ext))
            self.output_path.set(output)
            frame_buffer = self.open_live_video_preview()
            self._launch_worker(
                self.process_selected,
                (
                    job, input_path, output, settings, self.selected_style,
                    self.selected_model, frame_buffer,
                ),
            )

        def cancel_choice():
            self.processing = False
            self.learning_service.start_if_enabled()
            if self.preview_running:
                self.colorizer.cancel()
                self.video_timer = None
                self.video_timer_accepting = False
                self.video_progress_value = 0.0
                self.video_timer_text.set("Video timer: stopping...")
                self.progress_var.set(0)
            else:
                self.video_timer = None
                self.video_timer_accepting = False
                self.video_progress_value = 0.0
                self.video_timer_text.set("Video timer: not running")
                self.progress_var.set(0)

        if start_full:
            process_full()
            return
        dialog = ClipChoiceDialog(self, preview_clip, process_full, cancel_choice)

    def notify_video_completed(self, path, warnings):
        message = "Video completed successfully.\nSaved to:\n" + str(path)
        if warnings:
            message += "\n\nReview the diagnostics window for warnings."
        try:
            if winsound is None:
                self.bell()
            else:
                winsound.MessageBeep(winsound.MB_ICONASTERISK)
        except (OSError, RuntimeError, tk.TclError) as exc:
            message += "\n\nNotification sound could not be played: " + str(exc)
        messagebox.showinfo(APP_NAME, message, parent=self)

    def process_selected(self, job, input_path, output, settings, style, model_index,
                         frame_buffer=None):
        started = time.monotonic()
        original_finishing = None

        def phase(name):
            self.video_phase(job, name)

        try:
            def progress(frame_no, frame_total):
                self.video_progress(job, frame_no, frame_total)

            def finished(path, error=None):
                stopped = self.colorizer.cancelled
                if not stopped and not error and not path:
                    error = "Video processing finished without an output file."
                if not stopped and not error and path and self.job_completed:
                    self.job_completed(input_path, path, settings, style, model_index,
                                       time.monotonic() - started)
                self.finish_video_timer(
                    job, "Video processing stopped." if stopped else
                    "Video processing failed." if error else "Video processing complete.",
                    success=not stopped and not error,
                )
                def show_result():
                    if frame_buffer is not None:
                        self.close_live_video_preview()
                    self.processing = False
                    self.video_rendering = False
                    self.learning_service.start_if_enabled()
                    if stopped or self.colorizer.cancelled:
                        self.progress_var.set(0)
                        self.status_text.set("Video processing stopped.")
                        if error and "Could not remove temporary video files:" in error:
                            messagebox.showwarning(APP_NAME, error, parent=self)
                    elif error:
                        self.status_text.set("Video processing failed.")
                        try:
                            if winsound is None:
                                self.bell()
                            else:
                                winsound.MessageBeep(winsound.MB_ICONHAND)
                        except (OSError, RuntimeError, tk.TclError):
                            pass
                        messagebox.showerror(APP_NAME, "Video processing finished with an error.\n\n" + error)
                    else:
                        self.progress_var.set(100)
                        self.status_text.set("Complete: " + path)
                        warnings = self.colorizer.last_diagnostics.get("warnings", [])
                        self.notify_video_completed(path, warnings)
                        ComparisonDiagnosticsWindow(
                            self, input_path, path,
                            self.colorizer.last_diagnostics,
                        )
                self.video_ui(job, show_result)

            def preview_frame(frame, number, total):
                frame_buffer.publish(frame, number, total)

            if getattr(self, "prepare_video_job", None) and settings.get("automatic_settings"):
                tuned = self.prepare_video_job(
                    input_path, settings, lambda **data: phase(data["stage"]))
                original_finishing = {
                    key: getattr(self.colorizer, key) for key in
                    ("chroma_gain", "warm_cast_reduction", "brightness")}
                for key in original_finishing:
                    setattr(self.colorizer, key, getattr(tuned, key))
            self.colorizer.process_video(
                input_path, output, style, settings["codec"], settings["size_gb"],
                progress, finished, quality_mode=settings["quality_mode"],
                phase_cb=phase,
                model_index=model_index,
                scene_plan=getattr(self, "scene_plan", None),
                frame_cb=preview_frame if frame_buffer is not None else None,
                auto_review=False, repair_incomplete=False,
            )
        except Exception as exc:
            error = (str(exc) if self.colorizer.cancelled else
                     colorizer_diagnostics.error_message(exc, "Video processing worker"))
            finished(None, error)
        finally:
            if original_finishing is not None:
                for key, value in original_finishing.items():
                    setattr(self.colorizer, key, value)


if __name__ == "__main__":
    app = App()
    app.mainloop()
