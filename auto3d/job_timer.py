# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""⏱ Job timer: time left (estimate) and average FPS for every step of every tab, plus a small window that
shows them while a job runs (like the Colorize tab's video timer).

Steps that report frames (fps / frame / total) are shown as they are. Steps that only report how far they
are (fraction) get an estimate from their own progress so far; their speed is not counted in frames, so
the FPS box then says so instead of inventing a number."""
import time


def fmt_time(s):
    if s is None:
        return "Estimating…"
    s = max(0, int(round(s)))
    h, r = divmod(s, 3600)
    m, sec = divmod(r, 60)
    return f"{h}:{m:02d}:{sec:02d}" if h else f"{m}:{sec:02d}"


class StageEstimator:
    """Feed it every progress message; it returns what to show (fps / eta may be estimated)."""

    MIN_SECONDS = 2.0        # no guesses in the first moments of a step
    MIN_FRACTION = 0.005

    def __init__(self):
        self.job_t0 = None
        self.stage = None
        self.t0 = self.f0 = self.f_last = self.frame0 = None

    def start_job(self, now=None):
        self.job_t0 = time.time() if now is None else now
        self.stage = None

    def feed(self, d, now=None):
        now = time.time() if now is None else now
        if self.job_t0 is None:
            self.job_t0 = now
        stage = d.get("stage", "")
        f = max(0.0, min(1.0, float(d.get("fraction", 0) or 0)))
        frame, total = d.get("frame"), d.get("total")
        if stage != self.stage or (self.f_last is not None and f < self.f_last - 1e-6):
            self.stage, self.t0, self.f0, self.frame0 = stage, now, f, frame
        self.f_last = f
        if self.frame0 is None and frame is not None:
            self.frame0 = frame
        dt = now - self.t0
        fps, eta = d.get("fps"), d.get("eta")
        if fps is None and frame is not None and self.frame0 is not None and dt >= 1.0 and frame > self.frame0:
            fps = (frame - self.frame0) / dt
        if eta is None and f < 1.0:
            if fps and frame is not None and total:
                eta = max(0.0, (total - frame) / fps)
            elif dt >= self.MIN_SECONDS and f - self.f0 >= self.MIN_FRACTION:
                eta = dt * (1.0 - f) / (f - self.f0)
        if f >= 1.0 and eta is None:
            eta = 0.0
        return dict(stage=stage, fraction=f, fps=fps, eta=eta, frame=frame, total=total,
                    frame_based=fps is not None or frame is not None,
                    elapsed=now - self.job_t0, step_elapsed=dt)


def speed_text(est):
    if est.get("fps") is not None:
        return f"{est['fps']:.1f} fps"
    if est.get("step_elapsed", 0) < StageEstimator.MIN_SECONDS:
        return "Measuring…"
    return "Not frame-based"


def frames_text(est):
    if est.get("frame") is not None and est.get("total"):
        return f"{int(est['frame']):,} / {int(est['total']):,}"
    return "–"


def apply_labels(labels, est):
    """Fill a tab's Average FPS / Time left / Frames boxes."""
    labels["speed"].configure(text=speed_text(est))
    labels["eta"].configure(text=fmt_time(est.get("eta")))
    labels["frames"].configure(text=frames_text(est))


class TimerWindow:
    """Small always-available window: video, step, bar, elapsed, time left (counts down), FPS, frames."""

    def __init__(self, parent, title, accent="#7c5cff"):
        import customtkinter as ctk
        from .tutorial import BG, CARD, CARD_2, MUTED, TEXT
        self.top = top = ctk.CTkToplevel(parent)
        top.title("⏱ " + title + " – progress")
        top.configure(fg_color=BG)
        top.resizable(False, False)
        try:
            top.transient(parent.winfo_toplevel())
        except Exception:       # noqa
            pass
        top.protocol("WM_DELETE_WINDOW", self.hide)
        card = ctk.CTkFrame(top, fg_color=CARD, corner_radius=14)
        card.pack(fill="both", expand=True, padx=12, pady=12)
        self.movie = ctk.CTkLabel(card, text="", text_color=MUTED, font=ctk.CTkFont(size=12), wraplength=460,
                                  justify="left", anchor="w")
        self.movie.pack(fill="x", padx=16, pady=(12, 0))
        self.stage = ctk.CTkLabel(card, text="Starting…", text_color=TEXT, wraplength=460, justify="left",
                                  anchor="w", font=ctk.CTkFont(size=15, weight="bold"))
        self.stage.pack(fill="x", padx=16, pady=(2, 6))
        self.bar = ctk.CTkProgressBar(card, height=12, progress_color=accent, fg_color=CARD_2, width=460)
        self.bar.set(0)
        self.bar.pack(fill="x", padx=16)
        self.total = ctk.CTkLabel(card, text="", text_color=accent, font=ctk.CTkFont(size=12, weight="bold"),
                                  anchor="w")
        self.total.pack(fill="x", padx=16, pady=(4, 0))
        grid = ctk.CTkFrame(card, fg_color="transparent")
        grid.pack(fill="x", padx=16, pady=(8, 4))
        self.labels = {}
        for i, (k, t) in enumerate((("elapsed", "Elapsed"), ("eta", "Time left (estimate)"),
                                    ("speed", "Average FPS"), ("frames", "Frames"))):
            bx = ctk.CTkFrame(grid, fg_color=CARD_2, corner_radius=10)
            bx.grid(row=0, column=i, sticky="nsew", padx=(0, 6) if i < 3 else 0)
            grid.grid_columnconfigure(i, weight=1)
            ctk.CTkLabel(bx, text=t, text_color=MUTED, font=ctk.CTkFont(size=11)).pack(padx=8, pady=(6, 0))
            lab = ctk.CTkLabel(bx, text="–", text_color=TEXT, font=ctk.CTkFont(size=14, weight="bold"))
            lab.pack(padx=8, pady=(0, 6))
            self.labels[k] = lab
        ctk.CTkLabel(card, text="Times are estimates and settle after the first moments of each step.",
                     text_color=MUTED, font=ctk.CTkFont(size=11)).pack(anchor="w", padx=16)
        ctk.CTkButton(card, text="Hide", width=90, fg_color=CARD_2, command=self.hide).pack(
            anchor="e", padx=16, pady=(6, 12))
        self.job_t0 = time.time()
        self.deadline = None
        self.closed = False
        self._tick()

    def alive(self):
        try:
            return not self.closed and bool(self.top.winfo_exists())
        except Exception:       # noqa
            return False

    def show(self):
        try:
            self.top.deiconify()
            self.top.lift()
        except Exception:       # noqa
            pass

    def hide(self):
        try:
            self.top.withdraw()
        except Exception:       # noqa
            pass

    def set_movie(self, text):
        self.movie.configure(text=text)
        self.stage.configure(text="Starting…")
        self.bar.set(0)
        self.deadline = None
        for k in ("eta", "speed", "frames"):
            self.labels[k].configure(text="–")

    def update(self, est, total_text=""):
        self.stage.configure(text=est.get("stage") or "Working…")
        self.bar.set(est.get("fraction", 0))
        self.total.configure(text=f"{est.get('fraction', 0):.1%} of this step"
                                  + (f"   ·   {total_text}" if total_text else ""))
        eta = est.get("eta")
        self.deadline = None if eta is None else time.time() + eta
        apply_labels(self.labels, est)

    def _tick(self):
        if self.closed:
            return
        try:
            self.labels["elapsed"].configure(text=fmt_time(time.time() - self.job_t0))
            if self.deadline is not None:      # counts down between progress messages
                self.labels["eta"].configure(text=fmt_time(max(0.0, self.deadline - time.time())))
            self.top.after(1000, self._tick)
        except Exception:       # noqa - window closed
            self.closed = True

    def close(self):
        self.closed = True
        try:
            self.top.destroy()
        except Exception:       # noqa
            pass


class JobTimer:
    """One per tab: estimator + its window. Every call is safe to make from the tab's UI poll loop."""

    def __init__(self, parent, title, accent="#7c5cff"):
        self.parent, self.title, self.accent = parent, title, accent
        self.est = StageEstimator()
        self.win = None

    def start_movie(self, text, job_t0=None):
        if self.win is None or not self.win.alive():
            self.est.start_job(job_t0)
            try:
                self.win = TimerWindow(self.parent, self.title, self.accent)
                if job_t0:
                    self.win.job_t0 = job_t0
            except Exception:       # noqa - the tab's own boxes still show everything
                self.win = None
        if self.win is not None:
            self.win.set_movie(text)
            self.win.show()

    def progress(self, d, labels=None, total_text=""):
        est = self.est.feed(d)
        if labels:
            apply_labels(labels, est)
        if self.win is not None and self.win.alive():
            self.win.update(est, total_text)
        return est

    def finish(self):
        if self.win is not None:
            self.win.close()
        self.win = None
        self.est = StageEstimator()
