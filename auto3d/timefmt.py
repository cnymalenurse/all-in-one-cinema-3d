# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""⏱ Every processing time in the program (time left, time taken, expected time) is written the same way:
days, hours, minutes and seconds - 0D 01H 23M 45S. (Places IN a movie - "the scene at 0:12:03" - keep the
player's clock format, because that is what a video player shows.)"""


def dhms(sec, unknown="--"):
    """Seconds -> '0D 01H 23M 45S'."""
    try:
        if sec is None or sec != sec or sec < 0:
            return unknown
        sec = int(round(float(sec)))
    except (TypeError, ValueError):
        return unknown
    d, rest = divmod(sec, 86400)
    h, rest = divmod(rest, 3600)
    m, s = divmod(rest, 60)
    return f"{d}D {h:02d}H {m:02d}M {s:02d}S"
