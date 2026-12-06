# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""FFmpeg clean-up filters shared by the Upscale tab, One-click fix and Fix All (no GUI)."""

# FFmpeg cleaning filters offered on the Upscale page (all free, built into FFmpeg)
DENOISE = {
    "Off": "",
    "Light (hqdn3d)": "hqdn3d=2:1.5:3:2.5",
    "Medium (hqdn3d)": "hqdn3d=4:3:6:4.5",
    "Strong temporal (atadenoise)": "atadenoise=0a=0.04:0b=0.06:1a=0.04:1b=0.06:2a=0.04:2b=0.06:s=9",
    "Best quality, slow (nlmeans)": "nlmeans=s=3:p=7:r=15",
    "Wavelet, keeps detail (vaguedenoiser)": "vaguedenoiser=threshold=3:method=soft:nsteps=5",
    "Frequency-domain (fftdnoiz)": "fftdnoiz=sigma=6:amount=0.9:overlap=0.5",
    "Film-grain friendly (bm3d, very slow)": "bm3d=sigma=3:block=8:bstep=4:group=16:estim=basic",
}
# extra FFmpeg filters for advanced users: key -> (label, filter, tip, default)
EXTRA_FILTERS = {
    "dedot": ("Remove dot crawl / rainbows (analog)", "dedot",
              "Removes crawling dots and rainbow colours along edges from old VHS / TV composite video.", False),
    "levels": ("Auto levels (fix washed-out picture)", "normalize=smoothing=48:independence=0",
               "Stretches faded contrast to full black-to-white, smoothly over time.", False),
    "cas": ("Contrast-adaptive sharpen (CAS)", "cas=strength=0.5",
            "AMD FidelityFX CAS sharpening: crisper detail without the halos of normal sharpening.", False),
    "chroma": ("Reduce colour noise (chromanr)", "chromanr=thres=20:sizew=5:sizeh=5",
               "Reduces colour noise and blotchy colour typical of old tapes.", False),
    "grain": ("Add fine film grain (pre-upscale)", "noise=alls=5:allf=t",
              "Adds synthetic fine grain after FFmpeg cleanup but before AI upscaling, which can smooth it.", False),
}




def build(flags, den_name, has_filter=None):
    """flags {deint, deblock, deband, dedot, levels, cas, chroma, grain} + denoise name -> FFmpeg chain."""
    if has_filter is None:
        from .ffmpeg_io import has_filter
    parts, tail = [], []
    if flags.get("deint") and has_filter("bwdif"):
        parts.append("bwdif=mode=send_frame:deint=interlaced")
    if flags.get("deblock") and has_filter("deblock"):
        parts.append("deblock")
    d = DENOISE.get(den_name, "")
    if d and has_filter(d.split("=")[0]):
        parts.append(d)
    if flags.get("deband") and has_filter("deband"):
        parts.append("deband")
    for key, (_, flt, _, _) in EXTRA_FILTERS.items():
        if flags.get(key) and has_filter(flt.split("=")[0]):
            (tail if key == "grain" else parts).append(flt)
    return ",".join(parts + tail)
