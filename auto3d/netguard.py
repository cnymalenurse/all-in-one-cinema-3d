# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""🚦 No uploads or downloads while a video job runs (version 1.3.4) - all memory, graphics card and disk go to the
video. Update checks, the 🔭 model scout, 🌐 publishing, 🌐 web learning, AI-photo and example
downloads and finish notifications WAIT and carry on by themselves when the job is done.
(A model the job itself needs is fetched by that job before its video work starts - nothing else.)"""
import threading
import time

_BUSY = [None]                       # the program's busy check (gui.App.busy_tool) - set at start
_JOB_THREADS = set()


def set_busy_check(fn):
    _BUSY[0] = fn


def video_running():
    """What video job is running now (None = nothing)."""
    fn = _BUSY[0]
    if fn is None:
        return None
    try:
        return fn()
    except Exception:       # noqa
        return None


def is_job_thread():
    """True inside a job's own thread (its own model downloads are allowed)."""
    t = threading.current_thread()
    return t.name in _JOB_THREADS or getattr(t, "_aio3d_job", False)


def wait(what="the internet", log=None, stop=None, poll=5.0, timeout=None):
    """Block (background work) until no video job runs. -> True when allowed, False when stopped / timed out."""
    if is_job_thread():
        return True
    said = False
    t0 = time.time()
    while True:
        busy = video_running()
        if not busy:
            if said and log:
                log(f"🚦 The video job has finished - {what} carries on.")
            return True
        if not said and log:
            log(f"🚦 {busy} is running - {what} waits until it has finished (no uploads or downloads during a job).")
            said = True
        if stop is not None and stop.is_set():
            return False
        if timeout is not None and time.time() - t0 > timeout:
            return False
        time.sleep(poll)


def later(fn, what="sending", log=None):
    """Run fn in the background as soon as no video job runs (never holds up the job)."""
    def go():
        if wait(what, log):
            try:
                fn()
            except Exception:       # noqa
                pass
    threading.Thread(target=go, daemon=True, name="net-later").start()
