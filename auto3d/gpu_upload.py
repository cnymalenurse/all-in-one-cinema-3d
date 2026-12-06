# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""⚡ Faster copies of video frames to the graphics card through pinned (page-locked) memory.

Ordinary memory can be moved to the page file by Windows at any time, so the graphics card cannot copy from it
directly: the driver first copies the frames into its own locked buffer, then the card copies them (two copies, and
the program waits). With a reused *pinned* buffer the card copies straight from it (DMA) while the program goes on -
the technique from the virtual-memory and GPU-video-pipeline readings.

Pinned memory can never be paged out, so it is used carefully: at most PIN_BUDGET_MB in total, two buffers per frame
size (one being filled while the other is copied), only when plenty of Windows virtual memory is free, and plain
copies otherwise. Any problem -> plain copies for the rest of the run."""
import threading

PIN_BUDGET_MB = 512          # pinned memory for frame uploads, all buffers together
MIN_FREE_GB = 6.0            # pin only when at least this much virtual memory is free
SLOTS = 2

_local = threading.local()


class Uploader:
    def __init__(self, device):
        self.device = device
        self.bufs, self.events, self.slot = {}, {}, 0
        self.pinned_mb = 0.0
        self.ok = None           # None = not decided yet

    def _allowed(self):
        if self.ok is not None:
            return self.ok
        self.ok = False
        try:
            import torch
            if not (str(self.device).startswith("cuda") and torch.cuda.is_available()):
                return False
            from .safety_guard import read_commit
            c = read_commit()
            self.ok = c is None or c[0] >= MIN_FREE_GB
        except Exception:       # noqa
            self.ok = False
        return self.ok

    def __call__(self, arr):
        import torch
        if not self._allowed():
            return torch.from_numpy(arr).to(self.device)
        mb = arr.nbytes / 1024 ** 2
        key = (self.slot, tuple(arr.shape), str(arr.dtype))
        buf = self.bufs.get(key)
        try:
            if buf is None:
                if self.pinned_mb + mb > PIN_BUDGET_MB:
                    return torch.from_numpy(arr).to(self.device)        # too big for the budget: plain copy
                buf = torch.from_numpy(arr.copy()).pin_memory()
                self.bufs[key] = buf
                self.pinned_mb += mb
            else:
                ev = self.events.get(key)
                if ev is not None:
                    ev.synchronize()                 # the card has finished reading this buffer
                buf.numpy()[...] = arr
            out = buf.to(self.device, non_blocking=True)
            ev = torch.cuda.Event()
            ev.record()
            self.events[key] = ev
            self.slot = (self.slot + 1) % SLOTS
            return out
        except Exception:       # noqa - pinned memory refused etc.: plain copies from now on
            self.ok = False
            self.release()
            return torch.from_numpy(arr).to(self.device)

    def release(self):
        self.bufs.clear()
        self.events.clear()
        self.pinned_mb = 0.0


def upload(arr, device):
    """numpy array -> tensor on `device` (pinned fast path on CUDA). One uploader per thread and device."""
    ups = getattr(_local, "ups", None)
    if ups is None:
        ups = _local.ups = {}
    u = ups.get(str(device))
    if u is None:
        u = ups[str(device)] = Uploader(device)
    return u(arr)


def release():
    """Give the pinned memory back (end of a job)."""
    for u in getattr(_local, "ups", {}).values():
        u.release()
    _local.ups = {}
