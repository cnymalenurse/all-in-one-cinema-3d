# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""Live preview: re-render the preview frame by itself whenever a setting changes.

It watches a 'fingerprint' of the page (all its settings + the video + the chosen moment). Any change -
a slider you drag, a switch, a menu, or settings changed automatically (Smart analyse, One-click fix,
Fix All, presets, recipes) - starts a new preview once the controls have been still for a moment.
Nothing runs while a job is processing, while a preview is already rendering, or on a hidden tab."""
import json
import time

POLL_MS = 400
SETTLE_S = 0.9         # wait until the slider has stopped moving


class LivePreview:
    def __init__(self, page, signature, start, button, enabled):
        """signature() -> anything comparable; start() renders quietly; button = the Preview button
        (disabled while busy/rendering); enabled() -> bool."""
        self.page, self.signature, self.start, self.button, self.enabled = page, signature, start, button, enabled
        self.last = None          # fingerprint of the preview currently shown (or being made)
        self.seen, self.changed_at = None, 0.0
        page.after(1500, self._tick)

    def _ready(self):
        try:
            if str(self.button.cget("state")) == "disabled":          # job running or preview rendering
                return False
            win = getattr(self.page, "_compare", None)                 # its own window is open
            if win is not None and win.winfo_exists():
                return True
            return bool(self.page.winfo_ismapped())                    # only the tab you are looking at
        except Exception:
            return False

    def _tick(self):
        try:
            if self.enabled():
                sig = self.signature()
                if sig is not None:
                    if sig != self.seen:
                        self.seen, self.changed_at = sig, time.time()
                    elif sig != self.last and time.time() - self.changed_at >= SETTLE_S and self._ready():
                        self.last = sig
                        self.start()
        except Exception:
            pass
        try:
            self.page.after(POLL_MS, self._tick)
        except Exception:
            pass

    def mark_current(self):
        """The preview on screen now matches the current settings (e.g. after a manual Preview)."""
        try:
            self.last = self.seen = self.signature()
        except Exception:
            pass


def open_window(page, master, title, auto=False):
    """Live preview in its own window (can go full screen, also on a second monitor).
    auto=True: opened by a live update - not again if you closed it yourself."""
    w = getattr(page, "_compare", None)
    if w is not None and w.winfo_exists():
        if not auto:
            w.lift()
        return w
    if auto and (getattr(page, "_live_win_closed", False) or not page.app_extra().get("live_window", True)):
        return None
    from .viewer import CompareWindow

    def closed():
        page._live_win_closed = True
    page._live_win_closed = False
    page._compare = CompareWindow(master, page, title, on_close=closed)
    return page._compare


def fingerprint(settings, path, moment):
    try:
        d = settings.to_dict()
    except Exception:
        d = getattr(settings, "__dict__", {})
    return json.dumps([d, path, round(float(moment), 3)], sort_keys=True, default=str)
