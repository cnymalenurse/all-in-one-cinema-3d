# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""The engine that colorizes ONE clear frame of a black & white video to make its colour profile
(colorizer option "Reference Image"): 🤖 Claude Colorizer AI on this PC - free, private, no internet.
(Qwen-Image-Edit was removed.)"""
import numpy as np

from .color_profiles import COLORIZE_PROMPT

CLAUDE_REF = "🤖 Claude Colorizer AI (this PC, recommended)"
ENGINES = [CLAUDE_REF]
DEFAULT_ENGINE = CLAUDE_REF

INFO = {
    CLAUDE_REF: "Colours the frame with 🤖 Claude Colorizer AI on this PC. Free, private, no internet needed.",
}


def engine_name(value):
    """Settings may hold an old value (e.g. a removed Qwen engine) -> Claude Colorizer AI."""
    return value if value in ENGINES else DEFAULT_ENGINE


def short(engine):
    return "Claude Colorizer AI"


def _claude(gray_rgb, log=print):
    """Claude Colorizer AI on one frame (same engine as a video, with automatic colour correction)."""
    import torch
    from .claude_color import NAME
    from .colorize import ColorSettings, Colorizer
    from .colorspace import DEFAULT_STYLE
    c = Colorizer(ColorSettings(model=NAME, style=DEFAULT_STYLE, profile="", force_gray=True), log=log)
    x = torch.from_numpy(np.ascontiguousarray(gray_rgb)).to(c.device).permute(2, 0, 1)[None].float() / 255.0
    x = x.mean(1, keepdim=True).expand(-1, 3, -1, -1)
    c.reset()
    y = c.colorize_batch(x, [True])
    return (y[0].clamp(0, 1) * 255 + 0.5).to(torch.uint8).permute(1, 2, 0).cpu().numpy()


def colorize_frame(engine, gray_rgb, log=print, prompt=COLORIZE_PROMPT, fallback=True):
    """-> (colour uint8 HxWx3, engine used)."""
    return _claude(gray_rgb, log), CLAUDE_REF
