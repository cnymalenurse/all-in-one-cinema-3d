# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""Opens a double-clicked .ac3d project in All In One Cinema 3D Deluxe (works from any folder)."""
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
if len(sys.argv) > 1:
    sys.argv[1] = os.path.abspath(sys.argv[1])
os.chdir(ROOT)
from auto3d.__main__ import main  # noqa: E402

main()
