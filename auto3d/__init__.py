# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""All In One Cinema 3D Deluxe - automatic 2D to Full SBS 3D movie converter."""
import os as _os

from .config import FOLDERS as _FOLDERS, ensure_folders as _ensure

_ensure()
# keep downloaded depth models inside the app's models folder
_os.environ.setdefault("HF_HOME", _FOLDERS["models"])
_os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
_os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")
# ⚡🛡 graphics-card memory for long jobs (set before torch loads): free unused blocks early and don't split big
# blocks into small pieces - fewer "out of memory" crashes after hours of video, same speed. (expandable segments
# are better still, but only on Linux - Windows' driver doesn't have them.)
_os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "garbage_collection_threshold:0.8,max_split_size_mb:512"
                       if _os.name == "nt" else "expandable_segments:True,garbage_collection_threshold:0.8")
# 🧵 math libraries use the processor's cores, but leave room for ffmpeg reading / writing the video
if "OMP_NUM_THREADS" not in _os.environ:
    _os.environ["OMP_NUM_THREADS"] = str(max(2, min(16, (_os.cpu_count() or 4) - 2)))
