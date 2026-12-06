# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""Per-operation progress: one bar + status + time readout for every operation of a job,
plus an overall bar with the total estimated time left."""
import time

import customtkinter as ctk

BG2 = "#1d212d"
BORDER = "#262b3a"
TEXT = "#e8eaf0"
MUTED = "#8b91a5"
GOOD = "#22c55e"

# friendly names for the stage labels the engines report
FRIENDLY = {
    "Analysing": "Analysing movie",
    "Converting": "Creating 3D (depth + stereo)",
    "Finishing": "Saving file (audio, subtitles)",
    "Recompressing to size": "Fitting file size",
    "Colorizing": "Colorizing frames",
    "Restoring": "Restoring frames",
    "Upscaling": "Upscaling frames",
    "Analysing film": "Analysing film (noise, dust, scratches)",
    "Stabilising: analysing motion": "Stabilising - pass 1: camera motion",
    "Stabilising: smoothing camera": "Stabilising - pass 2: smoothing",
    "Changing frame rate": "Changing frame rate",
}


# relative cost of each kind of operation (used to estimate the total time left)
WEIGHTS = {"Changing frame rate": 0.4, "Converting": 3.0, "Colorizing": 1.0, "Restoring": 1.3, "Upscaling": 1.6,
           "Stabilising: smoothing camera": 0.5, "Stabilising: analysing motion": 0.3}
LIGHT = 0.02   # analysing, saving, fitting size ...


def weight(stage):
    tail = stage.rsplit(": ", 1)[-1] if ": " in stage else stage
    if stage.endswith("Stabilising: smoothing camera") or stage.endswith("Stabilising: analysing motion"):
        tail = "Stabilising: " + stage.rsplit("Stabilising: ", 1)[-1]
    return WEIGHTS.get(tail, LIGHT)


def friendly(stage):
    if ": " in stage:
        head, tail = stage.rsplit(": ", 1)
        return f"{head}: {FRIENDLY.get(tail, tail)}"
    return FRIENDLY.get(stage, stage)


def done_at(sec):
    """⏱ ' · done about 11:40 PM' (the clock time it will be finished; + the day when it is not today)."""
    try:
        import time
        if sec is None or sec != sec or sec < 0:
            return ""
        t = time.time() + float(sec)
        s = time.strftime("%I:%M %p", time.localtime(t)).lstrip("0")
        if time.strftime("%Y%m%d", time.localtime(t)) != time.strftime("%Y%m%d"):
            s = time.strftime("%a ", time.localtime(t)) + s
        return f" · done about {s}"
    except Exception:       # noqa
        return ""


def fmt(sec):
    """⏱ A processing time: 0D 01H 23M 45S (timefmt.py)."""
    from .timefmt import dhms
    return dhms(sec)


class _Row:
    def __init__(self, master, name, accent):
        self.name = name
        self.frac = 0.0
        self.state = "waiting"   # waiting | running | done
        self.started = None
        self.ended = None
        self.eta = None
        self.frame = ctk.CTkFrame(master, fg_color="transparent")
        self.frame.pack(fill="x", pady=2)
        top = ctk.CTkFrame(self.frame, fg_color="transparent")
        top.pack(fill="x")
        self.icon = ctk.CTkLabel(top, text="○", width=16, text_color=MUTED, font=ctk.CTkFont(size=12))
        self.icon.pack(side="left")
        self.label = ctk.CTkLabel(top, text=friendly(name), text_color=MUTED, anchor="w",
                                  font=ctk.CTkFont(size=12))
        self.label.pack(side="left", padx=(4, 0))
        self.time = ctk.CTkLabel(top, text="waiting", text_color=MUTED, font=ctk.CTkFont(size=11))
        self.time.kw_text = "waiting"
        self.time.pack(side="right")
        self.pct = ctk.CTkLabel(top, text="", width=48, text_color=MUTED, font=ctk.CTkFont(size=11))
        self.pct.pack(side="right")
        self.bar = ctk.CTkProgressBar(self.frame, height=6, corner_radius=3, progress_color=accent, fg_color=BORDER)
        self.bar.set(0)
        self.bar.pack(fill="x", padx=(20, 0), pady=(1, 2))

    def run(self, frac, eta=None):
        now = time.time()
        if self.state != "running":
            self.state, self.started = "running", self.started or now
            self.icon.configure(text="●", text_color=TEXT)
            self.label.configure(text_color=TEXT)
        self.frac = max(0.0, min(1.0, frac))
        el = now - self.started
        if eta is None and self.frac > 0.01:
            eta = el * (1 - self.frac) / self.frac
        self.eta = eta
        self.bar.set(self.frac)
        self.pct.configure(text=f"{self.frac:.0%}", text_color=TEXT)
        self.time.configure(text=f"{fmt(eta)} left{done_at(eta)}" if self.frac < 0.999 else "finishing…",
                            text_color=TEXT)

    def done(self):
        if self.state == "done":
            return
        if self.started is None:
            self.started = time.time()
        self.state, self.ended, self.frac, self.eta = "done", time.time(), 1.0, 0
        self.bar.set(1)
        self.icon.configure(text="✓", text_color=GOOD)
        self.label.configure(text_color=MUTED)
        self.pct.configure(text="100%", text_color=MUTED)
        self.time.configure(text=f"took {fmt(self.ended - self.started)}", text_color=GOOD)

    def skip(self):
        self.done()
        self.time.configure(text="skipped", text_color=MUTED)
        self.time.kw_text = "skipped"
        self.icon.configure(text="–", text_color=MUTED)

    def destroy(self):
        self.frame.destroy()


class OpsPanel(ctk.CTkFrame):
    def __init__(self, master, accent):
        super().__init__(master, fg_color=BG2, corner_radius=12)
        self.accent = accent
        head = ctk.CTkFrame(self, fg_color="transparent")
        head.pack(fill="x", padx=12, pady=(10, 2))
        self.title = ctk.CTkLabel(head, text="Operations", text_color=TEXT, font=ctk.CTkFont(size=13, weight="bold"))
        self.title.pack(side="left")
        self.total_time = ctk.CTkLabel(head, text="", text_color=accent, font=ctk.CTkFont(size=13, weight="bold"))
        self.total_time.pack(side="right")
        self.total = ctk.CTkProgressBar(self, height=10, corner_radius=5, progress_color=accent, fg_color=BORDER)
        self.total.set(0)
        self.total.pack(fill="x", padx=12, pady=(2, 6))
        self.activity = ctk.CTkLabel(self, text="", text_color=TEXT, wraplength=640, justify="left",
                                    anchor="w", font=ctk.CTkFont(size=12))
        self.activity.pack(fill="x", padx=12, pady=(0, 6))
        self.list = ctk.CTkFrame(self, fg_color="transparent")
        self.list.pack(fill="x", padx=12, pady=(0, 10))
        self.rows = []
        self.t0 = None
        self.movie = ""
        self.empty = ctk.CTkLabel(self.list, text="Operations appear here when a job starts.", text_color=MUTED,
                                  font=ctk.CTkFont(size=11))
        self.empty.pack(anchor="w")

    def start_movie(self, index, count, name, planned=()):
        for r in self.rows:
            r.destroy()
        self.rows = []
        self.empty.pack_forget()
        self.t0 = time.time()
        self.movie = f"Movie {index} of {count}: {name}" if count > 1 else name
        self.title.configure(text=self.movie)
        self.activity.configure(text="Next up: Preparing the planned operations")
        for p in planned:
            self.rows.append(_Row(self.list, p, self.accent))
        self._refresh_total()

    def update(self, stage, fraction, eta=None, activity="", next_stage=None):
        if not stage:
            return
        if self.t0 is None:
            self.start_movie(1, 1, "")
        row = next((r for r in self.rows if r.name == stage), None)
        if row is None:
            # insert before the first operation that hasn't started yet
            idx = next((i for i, r in enumerate(self.rows) if r.state == "waiting"), len(self.rows))
            row = _Row(self.list, stage, self.accent)
            for r in self.rows[idx:]:            # keep visual order
                r.frame.pack_forget()
                r.frame.pack(fill="x", pady=2)
            self.rows.insert(idx, row)
        for r in self.rows[:self.rows.index(row)]:
            if r.state == "running":
                r.done()
        for r in self.rows[:self.rows.index(row)]:
            if r.state == "waiting":            # skipped (e.g. nothing to stabilise)
                r.skip()
        row.run(fraction, eta)
        following = next_stage or next(
            (friendly(r.name) for r in self.rows[self.rows.index(row) + 1:] if r.state == "waiting"),
            "Final checks and completion confirmation")
        self.activity.configure(text=(("Now: " + activity + "\n") if activity else "") +
                                "Next up: " + following)
        self._refresh_total()

    def complete(self, stopped=False):
        for r in self.rows:
            if stopped:
                continue
            if r.state == "running":
                r.done()
            elif r.state == "waiting":           # never needed (e.g. film was already steady / in colour)
                r.skip()
        self._refresh_total(final=not stopped)
        if stopped:
            self.total_time.configure(text="Paused - progress saved")
        self.activity.configure(
            text="Stopped; remaining operations were not run." if stopped else
            "No more processing for this job. See the saved results or error report.")

    def _refresh_total(self, final=False):
        if not self.rows:
            self.total.set(0)
            self.total_time.configure(text="")
            return
        done = sum(1 for r in self.rows if r.state == "done")
        cur = sum(r.frac for r in self.rows if r.state == "running")
        p = (done + cur) / len(self.rows)
        self.total.set(p)
        el = time.time() - (self.t0 or time.time())
        if final or done == len(self.rows):
            self.total_time.configure(text=f"✓ Done in {fmt(el)}")
            return
        # remaining = ETA of the running op + waiting ops scaled by their relative cost
        running = [r for r in self.rows if r.state == "running"]
        rem = sum((r.eta or 0) for r in running)
        unit = None   # seconds per unit of weight, learned from heavy operations
        for r in self.rows:
            w = weight(r.name)
            if w < 0.1 or r.started is None:
                continue
            if r.state == "done" and r.ended and r.time.kw_text != "skipped":
                unit = (r.ended - r.started) / w
            elif r.state == "running" and r.frac > 0.02:
                unit = (time.time() - r.started) / r.frac / w
        waiting = [r for r in self.rows if r.state == "waiting"]
        if waiting and unit:
            rem += sum(weight(r.name) for r in waiting) * unit
        elif waiting and p > 0.02:
            rem += el / p * (1 - p)
        self.total_time.configure(text=f"{p:.0%} · total {fmt(rem)} left{done_at(rem)}" if rem else f"{p:.0%}")
