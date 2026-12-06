# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""⏱ Where the time of a job went - reading the video, the AI, or writing the video.

A video job is a pipeline: reading, the AI and writing run at the same time, and the slowest of them sets the
speed (the stage-timing idea from the real-time video-processing reading). The AI loop measures how long it waited
for frames (reading is slower) and how long it waited for the encoder (writing is slower); the rest is AI time.
The log then says which part held the job up and what helps."""

TIPS = {
    "reading": "the video is decoded / read slower than the AI works - a faster drive (SSD) for the film, or a "
               "lighter source format, helps",
    "writing": "the encoder is the slowest part - the NVIDIA (NVENC) encoder or a lower quality setting helps",
    "AI": "the graphics card is the slowest part, as it should be - everything else keeps up with it",
}


def split(total, read_wait, write_wait):
    """-> {"reading": s, "AI": s, "writing": s} (seconds), and which one held the job up."""
    total = max(float(total), 1e-6)
    r, w = max(0.0, read_wait), max(0.0, write_wait)
    ai = max(0.0, total - r - w)
    parts = {"reading": r, "AI": ai, "writing": w}
    return parts, max(parts, key=parts.get)


def report(total, read_wait, write_wait, min_seconds=20):
    """One log line, or "" for very short jobs."""
    if total < min_seconds:
        return ""
    parts, slow = split(total, read_wait, write_wait)
    pct = {k: 100 * v / total for k, v in parts.items()}
    return (f"⏱ Where the time went: AI {pct['AI']:.0f}% · waiting for the video reader {pct['reading']:.0f}% · "
            f"waiting for the encoder {pct['writing']:.0f}% → {TIPS[slow]}.")
