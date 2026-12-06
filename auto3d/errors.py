# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""Plain-English error messages: turn technical failures into what to do about them."""

RULES = [
    (("out of memory", "outofmemory", "not enough gpu memory", "cuda error: out of memory",
      "failed to allocate", "e_outofmemory", "887a0005"),
     "Not enough graphics-card memory. Close other programs/games, choose a smaller GPU batch size "
     "(Advanced settings) or a lighter depth model, then press Start again - it resumes where it stopped."),
    (("no space left", "disk full", "errno 28", "there is not enough space"),
     "The hard drive is full. Free some space (🧹 Clear temporary files helps) or save to another drive, "
     "then press Start again - finished parts are kept."),
    (("permission denied", "access is denied", "errno 13", "winerror 5"),
     "Windows blocked access to a file or folder. Pick another “Save to” folder (e.g. Videos), close any "
     "player that has the file open, or check your antivirus."),
    (("invalid data found", "moov atom not found", "could not find codec parameters", "end of file",
      "error while decoding", "corrupt"),
     "The video file looks damaged or incomplete. Try playing it first, or re-download / re-rip it."),
    (("no such file", "errno 2", "cannot find the file", "filenotfounderror"),
     "A file could not be found - it may have been moved, renamed, or is on a drive that was unplugged."),
    (("ffmpeg not found", "ffprobe not found"),
     "FFmpeg is missing. Run “Repair All In One Cinema 3D Deluxe components” from the Start Menu."),
    (("connection", "timed out", "temporary failure in name resolution", "getaddrinfo", "urlopen error",
      "max retries exceeded", "ssl"),
     "Could not download an AI model - check the internet connection, then try again. Each model is "
     "downloaded only once."),
    (("no module named", "dll load failed", "importerror", "procedure could not be found"),
     "A program component is missing or damaged. Run “Repair All In One Cinema 3D Deluxe components” from the "
     "Start Menu."),
    (("encoder", "nvenc", "amf", "openencodesessionex", "no capable devices found", "error initializing output"),
     "The graphics card's video encoder failed. Update the graphics driver, or set Encoder to “libx265” "
     "(Advanced settings) to encode on the CPU."),
    (("cudnn", "cublas", "cuda driver", "driver version is insufficient", "no cuda gpus"),
     "The NVIDIA driver is too old or not working. Install the latest Game Ready / Studio driver from "
     "nvidia.com and restart the PC."),
]


def friendly(exc):
    """One short sentence the user can act on (plus the technical text in brackets)."""
    raw = f"{type(exc).__name__}: {exc}" if isinstance(exc, BaseException) else str(exc)
    low = raw.lower()
    for keys, msg in RULES:
        if any(k in low for k in keys):
            return msg
    short = raw.strip().splitlines()[-1] if raw.strip() else type(exc).__name__
    return f"Something went wrong ({short[:160]}). The full details are in the log - 🩺 Self-test can help find the cause."
