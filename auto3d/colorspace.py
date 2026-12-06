# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""sRGB <-> CIE Lab (D65), matching OpenCV's float conversion (L 0..100, a/b about -127..127).
Written with operations that exist in both NumPy and PyTorch so the same code runs on CPU and GPU.
Images are channel-first: (..., 3, H, W)."""

_RGB2XYZ = [[0.412453, 0.357580, 0.180423],
            [0.212671, 0.715160, 0.072169],
            [0.019334, 0.119193, 0.950227]]
_XYZ2RGB = [[3.240479, -1.53715, -0.498535],
            [-0.969256, 1.875991, 0.041556],
            [0.055648, -0.204043, 1.057311]]
_WHITE = (0.950456, 1.0, 1.088754)
_EPS = 0.008856
_KAPPA = 903.3


def _xp(x):
    import numpy as np
    return np if isinstance(x, np.ndarray) else __import__("torch")


def _matrix(m, like):
    xp = _xp(like)
    if xp.__name__ == "numpy":
        return xp.asarray(m, dtype=like.dtype)
    return xp.tensor(m, dtype=like.dtype, device=like.device)


def _apply(mat, img):
    # mat (3,3) @ img (...,3,H,W)
    return _xp(img).einsum("ij,...jhw->...ihw", _matrix(mat, img), img)


def _split(img):
    return img[..., 0:1, :, :], img[..., 1:2, :, :], img[..., 2:3, :, :]


def _cat(parts):
    xp = _xp(parts[0])
    return xp.concatenate(parts, axis=-3) if xp.__name__ == "numpy" else xp.cat(parts, dim=-3)


def rgb_to_lab(rgb):
    """rgb in 0..1 -> Lab."""
    xp = _xp(rgb)
    rgb = rgb.clip(0, 1)
    lin = xp.where(rgb > 0.04045, ((rgb + 0.055) / 1.055) ** 2.4, rgb / 12.92)
    x, y, z = _split(_apply(_RGB2XYZ, lin))
    x, z = x / _WHITE[0], z / _WHITE[2]

    def f(t):
        return xp.where(t > _EPS, t.clip(_EPS, None) ** (1.0 / 3.0), 7.787 * t + 16.0 / 116.0)
    fx, fy, fz = f(x), f(y), f(z)
    L = xp.where(y > _EPS, 116.0 * fy - 16.0, _KAPPA * y)
    return _cat([L, 500.0 * (fx - fy), 200.0 * (fy - fz)])


def lab_to_rgb(lab):
    """Lab -> rgb 0..1 (clipped)."""
    xp = _xp(lab)
    L, a, b = _split(lab)
    fy = (L + 16.0) / 116.0
    fx = fy + a / 500.0
    fz = fy - b / 200.0

    def finv(t):
        return xp.where(t ** 3 > _EPS, t ** 3, (t - 16.0 / 116.0) / 7.787)
    y = xp.where(L > _KAPPA * _EPS, fy ** 3, L / _KAPPA)
    x = finv(fx) * _WHITE[0]
    z = finv(fz) * _WHITE[2]
    lin = _apply(_XYZ2RGB, _cat([x, y, z])).clip(0, 1)
    rgb = xp.where(lin > 0.0031308, 1.055 * lin.clip(0.0031308, None) ** (1 / 2.4) - 0.055, 12.92 * lin)
    return rgb.clip(0, 1)


def gray_rgb_from_L(L):
    """Grey RGB image carrying only the lightness L (a = b = 0). L shape (...,1,H,W)."""
    xp = _xp(L)
    zeros = L * 0
    return lab_to_rgb(_cat([L, zeros, zeros]))


# ---------------------------------------------------------------- colorization styles
# Each style is a grade applied to the AI's colour (a/b) and the original lightness (L).
STYLES = {
    "Natural (AI)": dict(sat=1.0, warmth=0.0, shadow=(0, 0), high=(0, 0), contrast=1.0, lift=0.0,
                         desc="Exactly what the AI predicts - realistic, balanced colour."),
    # 🎨 Colorizer's four main styles (own settings): Vivid cinema · Muted documentary · Warm nostalgia · Custom
    "Vivid cinema": dict(sat=1.35, warmth=0.1, shadow=(-2, -4), high=(2, 5), contrast=1.07, lift=0.0, cap=70.0,
                         knee=45.0, desc="Bold, rich cinema colour with deeper contrast - skies, costumes and "
                                         "sets really glow, neon colours are kept in check."),
    "Muted documentary": dict(sat=0.7, warmth=0.05, shadow=(0, 1), high=(0, 1), contrast=0.98, lift=2.0, cap=40.0,
                              knee=22.0, desc="Calm, believable, slightly desaturated colour for archive and "
                                              "documentary footage - nothing looks painted on."),
    "Warm nostalgia": dict(sat=0.9, warmth=0.6, shadow=(2, 5), high=(1, 4), contrast=0.97, lift=5.0,
                           mid_warm=(1.0, 3.0), desc="Soft, golden home-movie warmth with gentle blacks - like "
                                                     "a treasured old colour photo."),
    "Custom": dict(sat=1.0, warmth=0.0, shadow=(0, 0), high=(0, 0), contrast=1.0, lift=0.0,
                   desc="Your own look: natural AI colour shaped only by the Colour strength and Warmth sliders "
                        "on the Colorize tab."),
    "Vivid Technicolor": dict(sat=1.5, warmth=0.15, shadow=(0, 0), high=(0, 0), contrast=1.08, lift=0.0,
                              desc="Rich, saturated 1950s Hollywood colour."),
    "Warm Vintage": dict(sat=0.8, warmth=0.8, shadow=(2, 6), high=(0, 0), contrast=0.97, lift=4.0,
                         desc="Faded, warm old-photo look with soft blacks."),
    "Cinematic Teal & Orange": dict(sat=1.15, warmth=0.0, shadow=(-6, -10), high=(6, 12), contrast=1.06, lift=0.0,
                                    desc="Modern blockbuster grade: teal shadows, warm skin and highlights."),
    "Soft Pastel": dict(sat=0.6, warmth=0.1, shadow=(0, 0), high=(0, 0), contrast=0.92, lift=8.0,
                        desc="Gentle, hand-tinted colours with a light airy feel."),
    "Golden Age Hollywood": dict(sat=1.2, warmth=0.4, shadow=(0, 0), high=(3, 8), contrast=1.05, lift=0.0,
                                 desc="Warm glowing skin tones and rich contrast, like a studio classic."),
    "Realistic": dict(sat=0.92, warmth=0.12, shadow=(1, 3), high=(1, 2), contrast=1.02, lift=0.0, cap=55.0, knee=30.0,
                      mid_warm=(1.5, 4.0),
                      desc="Earth tones and believable colour for historical realism - over-bright AI "
                           "colours are gently toned down."),
    "Fresh": dict(sat=1.25, warmth=-0.55, shadow=(-1, -3), high=(0, 0), contrast=1.03, lift=0.0, gamma=0.92,
                  desc="Clean, bright and airy - crisp, slightly cool colours like a modern photo."),
}
DEFAULT_STYLE = "Natural (AI)"


def grade(L, ab, style, saturation=1.0, warmth=0.0):
    """Apply a colorization style. L (...,1,H,W) 0..100, ab (...,2,H,W). Returns (L, ab).
    `saturation` and `warmth` are the user's sliders and are combined with the style."""
    st = STYLES.get(style, STYLES[DEFAULT_STYLE])
    xp = _xp(L)
    a, b = ab[..., 0:1, :, :], ab[..., 1:2, :, :]
    s = st["sat"] * saturation
    a, b = a * s, b * s
    w = st["warmth"] + warmth
    a, b = a + 2.0 * w, b + 6.0 * w
    sh = ((50.0 - L) / 50.0).clip(0, 1)
    hi = ((L - 50.0) / 50.0).clip(0, 1)
    a = a + sh * st["shadow"][0] + hi * st["high"][0]
    b = b + sh * st["shadow"][1] + hi * st["high"][1]
    if "mid_warm" in st:   # gentle warmth in the midtones (earth tones)
        mid = (1.0 - (L - 50.0).clip(-50, 50) ** 2 / 2500.0).clip(0, 1)
        a = a + mid * st["mid_warm"][0]
        b = b + mid * st["mid_warm"][1]
    if "cap" in st:        # soft knee: normal colours untouched, neon colours rolled off toward `cap`
        chroma = (a * a + b * b) ** 0.5 + 1e-6
        knee, cap = st.get("knee", 30.0), st["cap"]
        rolled = knee + (cap - knee) * xp.tanh((chroma - knee) / (cap - knee))
        k = xp.where(chroma > knee, rolled / chroma, chroma * 0 + 1.0)
        a, b = a * k, b * k
    L2 = (50.0 + (L - 50.0) * st["contrast"]).clip(0, 100)
    if "gamma" in st:      # brighter, airier midtones
        L2 = 100.0 * (L2 / 100.0).clip(0, 1) ** st["gamma"]
    if st["lift"]:
        L2 = L2 * (1 - st["lift"] / 100.0) + st["lift"]
    return L2, _cat([a, b]).clip(-127, 127)
