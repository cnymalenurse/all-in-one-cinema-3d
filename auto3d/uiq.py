# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""Thread-safe screen updates: background threads post functions, the window runs them on its own
(main) thread. Tk widgets must not be touched from other threads - on Windows that can silently kill
the thread, which leaves a window stuck on 'waiting…'."""
import queue


class UIQueue:
    def __init__(self, widget, ms=80):
        self.w, self.ms, self.q = widget, ms, queue.Queue()
        widget.after(ms, self._poll)

    def put(self, fn, *args):
        self.q.put((fn, args))

    def _poll(self):
        try:
            while True:
                fn, args = self.q.get_nowait()
                try:
                    fn(*args)
                except Exception:
                    pass
        except queue.Empty:
            pass
        try:
            if self.w.winfo_exists():
                self.w.after(self.ms, self._poll)
        except Exception:
            pass
