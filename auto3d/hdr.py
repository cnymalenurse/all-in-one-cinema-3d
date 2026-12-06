# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""SDR → HDR10 (inverse tone mapping), for HDR TVs and projectors.

Each frame is converted with a 3D colour table (LUT) built here from the standard formulas:
  1. undo the SDR gamma (BT.1886, gamma 2.4) -> linear light
  2. inverse tone map: SDR "paper white" lands at 203 nits (ITU-R BT.2408) and only the
     brightest parts of the picture (sky, lamps, reflections) are expanded towards the peak
     brightness - faces and mid-tones stay natural, nothing looks neon
  3. BT.709 colours -> BT.2020 container (same colours, no over-saturation)
  4. PQ (SMPTE ST 2084) encoding, 10-bit, tagged as HDR10 with static metadata.
This is a careful free conversion - not new detail - but it lets bright parts really shine on an
HDR screen."""
import os

import numpy as np

from .config import FOLDERS

PEAKS = {"600 nits (most HDR TVs)": 600, "1000 nits (bright HDR TVs, recommended)": 1000,
         "300 nits (projectors)": 300}
M709_TO_2020 = np.array([[0.6274, 0.3293, 0.0433],
                         [0.0691, 0.9195, 0.0114],
                         [0.0164, 0.0880, 0.8956]], np.float64)


def pq_encode(nits):
    m1, m2, c1, c2, c3 = 2610 / 16384, 2523 / 4096 * 128, 3424 / 4096, 2413 / 4096 * 32, 2392 / 4096 * 32
    y = np.clip(nits / 10000.0, 0, 1) ** m1
    return ((c1 + c2 * y) / (1 + c3 * y)) ** m2


def itm(y, peak, white=203.0, knee=0.65, power=2.2):
    """Relative SDR luminance 0..1 -> nits. Linear up to the knee, smooth highlight expansion above."""
    base = y * white
    over = np.clip((y - knee) / (1 - knee), 0, 1) ** power
    return base + over * (peak - white)


def build_lut(peak=1000, size=33):
    path = os.path.join(FOLDERS["models"], f"sdr2hdr_{int(peak)}.cube")
    if os.path.exists(path):
        return path
    os.makedirs(os.path.dirname(path), exist_ok=True)
    g = np.linspace(0, 1, size)
    b, gg, r = np.meshgrid(g, g, g, indexing="ij")          # .cube order: red changes fastest
    rgb = np.stack([r, gg, b], -1).reshape(-1, 3)
    lin = rgb ** 2.4
    y = lin @ np.array([0.2126, 0.7152, 0.0722])
    nits = itm(y, peak)
    scale = np.where(y > 1e-6, nits / np.maximum(y, 1e-6), 203.0)
    hdr = (lin * scale[:, None]) @ M709_TO_2020.T
    hdr = np.clip(hdr, 0, peak)
    out = pq_encode(hdr)
    with open(path, "w") as f:
        f.write(f"TITLE \"SDR to HDR10 {peak} nits\"\nLUT_3D_SIZE {size}\n")
        np.savetxt(f, out, fmt="%.6f")
    return path


def writer_args(encoder, peak=1000):
    """Extra FFmpeg output args for HDR10: LUT, 10-bit and HDR tags / metadata."""
    lut = build_lut(peak).replace("\\", "/").replace(":", "\\:")
    vf = ["-vf", f"format=rgb48le,lut3d=file='{lut}':interp=tetrahedral,format=yuv420p10le"]
    tags = ["-color_primaries", "bt2020", "-color_trc", "smpte2084", "-colorspace", "bt2020nc",
            "-color_range", "tv"]
    extra = []
    if encoder == "libx265":
        extra = ["-x265-params", f"hdr10=1:hdr10-opt=1:repeat-headers=1:colorprim=bt2020:transfer=smpte2084:"
                                 f"colormatrix=bt2020nc:master-display=G(13250,34500)B(7500,3000)R(34000,16000)"
                                 f"WP(15635,16450)L({int(peak) * 10000},1):max-cll={int(peak)},{int(peak * 0.4)}:"
                                 "log-level=error"]
    elif encoder.startswith("hevc_") or encoder.startswith("av1_"):
        extra = ["-profile:v", "main10"] if encoder.startswith("hevc_") else []
    return vf, tags, extra
