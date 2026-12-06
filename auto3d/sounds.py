# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""Finish sounds: a short chime when a job completes (softer two-note sound if something failed)."""
import os
import sys

from .config import FOLDERS

ENABLED = True       # set from settings ("🔔 Sound when finished")
VOLUME_NOTE = "Uses the Windows volume of the program."


def play(kind="done"):
    """kind: 'done' or 'error'. Never blocks and never raises."""
    if not ENABLED:
        return
    path = os.path.join(FOLDERS["assets"], "error.wav" if kind == "error" else "done.wav")
    try:
        if sys.platform == "win32":
            import winsound
            if os.path.exists(path):
                winsound.PlaySound(path, winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_NODEFAULT)
            else:
                winsound.MessageBeep(winsound.MB_ICONHAND if kind == "error" else winsound.MB_OK)
    except Exception:
        pass
