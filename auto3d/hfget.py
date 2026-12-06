# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""Reliable model downloads (Hugging Face / GitHub) that never hang silently.

* straight HTTPS download into "<file>.part", resumed where it stopped (HTTP Range)
* a 30 s timeout on every read - a stalled connection is retried (5 times) instead of waiting forever
* progress in the log: percent, MB and speed every few seconds
* one download per file: a preview, the gallery and a job asking for the same model at the same time
  share ONE download instead of blocking each other
* old Hugging Face lock files left by an interrupted download are removed (they made the next download
  wait forever)
* last resort: huggingface_hub
"""
import glob
import os
import threading
import time
import urllib.error
import urllib.request

UA = "AllInOneCinema3DDeluxe (model download)"
TIMEOUT = 30
RETRIES = 5
CHUNK = 1 << 20

_locks, _guard = {}, threading.Lock()


def _lock_for(dest):
    with _guard:
        return _locks.setdefault(os.path.abspath(dest).lower(), threading.Lock())


def clear_stale_locks(folder, older_than_s=120):
    """Remove huggingface_hub *.lock / *.incomplete files left behind by a stopped download."""
    n = 0
    for p in glob.glob(os.path.join(folder, ".cache", "huggingface", "**", "*"), recursive=True):
        if p.endswith((".lock", ".incomplete")):
            try:
                if time.time() - os.path.getmtime(p) > older_than_s:
                    os.remove(p)
                    n += 1
            except OSError:
                pass
    return n


def _mb(n):
    return n / 1e6


def fetch_url(url, dest, log=print, what="model", min_bytes=100_000, stop=None, timeout=TIMEOUT):
    """Download url -> dest (resumable, with progress). Returns dest. Raises after RETRIES failed tries."""
    if os.path.exists(dest) and os.path.getsize(dest) >= min_bytes:
        return dest
    lock = _lock_for(dest)
    if not lock.acquire(blocking=False):
        log(f"  {what}: already downloading - waiting for that download to finish...")
        lock.acquire()
    try:
        if os.path.exists(dest) and os.path.getsize(dest) >= min_bytes:
            return dest                                   # the other download finished it
        os.makedirs(os.path.dirname(os.path.abspath(dest)), exist_ok=True)
        part = dest + ".part"
        last_err = None
        for attempt in range(1, RETRIES + 1):
            if stop is not None and stop.is_set():
                raise RuntimeError("download stopped")
            have = os.path.getsize(part) if os.path.exists(part) else 0
            req = urllib.request.Request(url, headers={"User-Agent": UA, **({"Range": f"bytes={have}-"} if have else {})})
            try:
                with urllib.request.urlopen(req, timeout=timeout) as r:
                    code = getattr(r, "status", 200)
                    if have and code != 206:                   # server ignored the resume: start again
                        have = 0
                    size = r.headers.get("Content-Length")
                    total = (int(size) + have) if size and size.isdigit() else 0
                    if attempt == 1 and not have:
                        log(f"Downloading {what}" + (f" ({_mb(total):.0f} MB)" if total else "") + "...")
                    elif have:
                        log(f"  {what}: continuing at {_mb(have):.0f} MB")
                    done, t0, shown = have, time.time(), time.time()
                    with open(part, "ab" if have else "wb") as f:
                        while True:
                            if stop is not None and stop.is_set():
                                raise RuntimeError("download stopped")
                            b = r.read(CHUNK)
                            if not b:
                                break
                            f.write(b)
                            done += len(b)
                            if time.time() - shown >= 3:
                                shown = time.time()
                                speed = _mb(done - have) / max(time.time() - t0, 1e-3)
                                pct = f"{done * 100 // total}% · " if total else ""
                                log(f"  {what}: {pct}{_mb(done):.0f}"
                                    + (f" / {_mb(total):.0f}" if total else "") + f" MB · {speed:.1f} MB/s")
                if total and os.path.getsize(part) < total:
                    raise IOError(f"connection closed at {_mb(os.path.getsize(part)):.0f} of {_mb(total):.0f} MB")
                if os.path.getsize(part) < min_bytes:
                    raise IOError("the downloaded file is too small (an error page?)")
                os.replace(part, dest)
                log(f"  ✓ {what} downloaded ({_mb(os.path.getsize(dest)):.0f} MB)")
                return dest
            except urllib.error.HTTPError as e:
                last_err = f"HTTP {e.code}"
                if e.code == 416 and os.path.exists(part):       # bad resume point: start over
                    os.remove(part)
                elif e.code in (401, 403, 404):
                    break                                        # not a network hiccup - don't retry
            except Exception as e:      # noqa  (timeouts, resets, DNS)
                last_err = f"{type(e).__name__}: {e}"
                if "stopped" in str(e):
                    raise
            if attempt < RETRIES:
                wait = min(30, 3 * attempt)
                log(f"  {what}: download interrupted ({last_err}) - trying again in {wait} s "
                    f"({attempt}/{RETRIES - 1})")
                time.sleep(wait)
        raise RuntimeError(f"Could not download {what} ({last_err}). Check the internet connection and try again "
                           "- it continues where it stopped.")
    finally:
        lock.release()


def hf_file(repo, filename, dest, log=print, what=None, min_bytes=1_000_000, stop=None):
    """A Hugging Face file -> dest. Direct download first; huggingface_hub only as the last resort."""
    what = what or filename
    if os.path.exists(dest) and os.path.getsize(dest) >= min_bytes:
        return dest
    folder = os.path.dirname(os.path.abspath(dest))
    n = clear_stale_locks(folder)
    if n:
        log(f"  removed {n} leftover lock file(s) from an interrupted download")
    url = f"https://huggingface.co/{repo}/resolve/main/{filename}?download=true"
    try:
        return fetch_url(url, dest, log, what, min_bytes, stop)
    except RuntimeError as e:
        if "stopped" in str(e):
            raise
        first = e
    try:
        log(f"  {what}: trying the Hugging Face downloader instead...")
        from huggingface_hub import hf_hub_download
        p = hf_hub_download(repo, filename, local_dir=folder, etag_timeout=TIMEOUT)
        if os.path.abspath(p) != os.path.abspath(dest):
            os.replace(p, dest)
        return dest
    except Exception:
        raise first
