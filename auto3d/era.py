# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""🎞 Era-aware colour - the colour of the film stock of the film's decade.

Colour film looked different in every era: early two-colour Technicolor could only show reds/oranges and
blue-greens; 1940s-50s three-strip Technicolor was rich and saturated with deep reds; 1950s-70s Eastmancolor was
softer and warmer and its blacks a little lifted; 1980s stocks were punchier; modern film is neutral. A colorized
film looks most believable with the colour of ITS era. The era is found automatically from a year in the file name
or the file's information - e.g. "Casablanca (1942).mkv" - or chosen by you. The look is applied on top of the
style you chose (Realistic, Golden Age …), gently."""
import os
import re

import numpy as np

AUTO, OFF = "Auto (from the file name / year)", "Off"
# sat = colour strength, warm = warmth (-1 cool .. +1 warm), shadow / high = (a, b) tint of shadows / highlights,
# lift = blacks lifted (0..), contrast, two_strip = only red-orange and blue-green colours (early Technicolor)
ERAS = {
    "1920s and earlier (two-colour)": dict(sat=0.85, warm=0.25, shadow=(1, 2), high=(2, 6), lift=3.0, contrast=0.96,
                                           two_strip=0.75, note="early two-colour film: red-orange and blue-green"),
    "1930s (two-strip Technicolor)": dict(sat=0.9, warm=0.2, shadow=(1, 1), high=(2, 5), lift=2.0, contrast=0.98,
                                          two_strip=0.55, note="two-strip Technicolor: rosy skin, teal skies"),
    "1940s (three-strip Technicolor)": dict(sat=1.18, warm=0.15, shadow=(1, -1), high=(1, 4), lift=0.5,
                                            contrast=1.06, two_strip=0.0, note="rich, saturated Technicolor"),
    "1950s (Technicolor / Eastmancolor)": dict(sat=1.12, warm=0.2, shadow=(0, 1), high=(2, 5), lift=1.0,
                                               contrast=1.04, two_strip=0.0, note="glowing 1950s colour"),
    "1960s (Eastmancolor)": dict(sat=1.0, warm=0.15, shadow=(-1, 2), high=(2, 6), lift=1.5, contrast=1.0,
                                 two_strip=0.0, note="softer, warm Eastmancolor"),
    "1970s (warm, soft film)": dict(sat=0.9, warm=0.3, shadow=(-1, 4), high=(3, 8), lift=3.0, contrast=0.96,
                                    two_strip=0.0, note="warm, slightly faded 1970s film"),
    "1980s (punchy colour)": dict(sat=1.1, warm=0.05, shadow=(-1, -2), high=(1, 3), lift=0.5, contrast=1.05,
                                  two_strip=0.0, note="punchy, clean 1980s colour"),
    "1990s and later (modern, neutral)": dict(sat=1.0, warm=0.0, shadow=(0, 0), high=(0, 0), lift=0.0,
                                              contrast=1.0, two_strip=0.0, note="neutral modern colour"),
}

# 🎞 film-stock looks, chosen by name. Besides the overall settings above they have "bands": for 5 brightness bands
# (shadows .. highlights) the colour shift (a, b) and colour strength - the way each stock is known to render dark,
# middle and bright tones (built-in starting values, set by hand from the stocks' well-known character). 🎞 Learn a
# film look from photos… MEASURES a look from real colour photos / film frames you give it (Lab averages per
# brightness band compared with neutral modern photos).
BAND_CENTERS = (10.0, 30.0, 50.0, 70.0, 90.0)
STOCKS = {
    "🎞 Look: Technicolor three-strip": dict(
        sat=1.15, warm=0.1, shadow=(0, 0), high=(0, 0), lift=0.0, contrast=1.07, two_strip=0.0,
        bands=((1.0, -2.0, 1.25), (2.5, 1.0, 1.3), (3.0, 3.0, 1.25), (2.0, 4.0, 1.15), (0.5, 3.0, 1.0)),
        note="three-strip Technicolor: dense saturated reds and blues, deep blacks, glowing skin"),
    "🎞 Look: Eastmancolor": dict(
        sat=0.95, warm=0.15, shadow=(0, 0), high=(0, 0), lift=2.0, contrast=0.98, two_strip=0.0,
        bands=((-1.0, 2.0, 0.9), (0.5, 3.0, 0.95), (1.5, 4.0, 1.0), (2.0, 5.5, 0.95), (1.5, 6.0, 0.85)),
        note="Eastmancolor: softer, warm-yellow highlights, slightly lifted greenish shadows"),
    "🎞 Look: Kodachrome-style": dict(
        sat=1.12, warm=0.05, shadow=(0, 0), high=(0, 0), lift=0.0, contrast=1.08, two_strip=0.0,
        bands=((0.0, -3.0, 1.1), (1.5, -0.5, 1.2), (2.5, 2.0, 1.2), (2.0, 4.0, 1.1), (0.5, 2.5, 0.95)),
        note="Kodachrome-style slide film: crisp, contrasty, rich reds and true blues, cool shadows"),
}
BASE_BANDS = ((0.5, 1.0, 6.0), (1.5, 4.0, 12.0), (2.0, 6.0, 16.0), (1.5, 7.0, 16.0), (0.5, 5.0, 10.0))
# ^ (mean a, mean b, mean colour strength) of neutral modern colour photos per brightness band
LOOKS_FILE = None


def _looks_file():
    from .config import FOLDERS
    return os.path.join(FOLDERS["models"], "colorize", "film_looks.json")


def learned_looks():
    """Film looks made from your photos {name: settings}."""
    import json
    try:
        with open(LOOKS_FILE or _looks_file(), encoding="utf-8") as f:
            d = json.load(f)
        out = {}
        for k, v in d.items():
            v = dict(v)
            v["bands"] = tuple(tuple(float(x) for x in b) for b in v["bands"])
            out[str(k)] = v
        return out
    except (OSError, ValueError, KeyError, TypeError):
        return {}


def band_stats(labs):
    """Lab pictures [(3,H,W)] -> per brightness band (mean a, mean b, mean colour strength)."""
    sums = np.zeros((5, 4))
    for lab in labs:
        L, a, b = (np.asarray(x, np.float64).ravel() for x in lab[:3])
        keep = (L > 3) & (L < 98)
        L, a, b = L[keep], a[keep], b[keep]
        idx = np.clip((L / 20.0).astype(int), 0, 4)
        sums[:, 0] += np.bincount(idx, a, 5)
        sums[:, 1] += np.bincount(idx, b, 5)
        sums[:, 2] += np.bincount(idx, np.hypot(a, b), 5)
        sums[:, 3] += np.bincount(idx, None, 5)
    n = np.maximum(sums[:, 3], 1)
    return np.stack([sums[:, 0] / n, sums[:, 1] / n, sums[:, 2] / n], -1), sums[:, 3]


def look_from_photos(name, paths, log=print, size=256):
    """🎞 a film look from real colour photos / frames of a film stock: how its shadows, middle tones and
    highlights differ from neutral modern photos. Saved and offered in the 🎞 Film era menu. -> the look's name."""
    import json
    from PIL import Image
    from .colorspace import rgb_to_lab
    labs = []
    for p in paths:
        try:
            with Image.open(p) as im:
                im = im.convert("RGB")
                im.thumbnail((size, size))
                rgb = np.asarray(im, np.float32) / 255.0
            lab = rgb_to_lab(np.ascontiguousarray(rgb.transpose(2, 0, 1))[None])[0]
            if float(np.hypot(lab[1], lab[2]).mean()) < 4:      # black & white / sepia: says nothing about colour
                continue
            labs.append(lab)
        except Exception:       # noqa
            continue
    if len(labs) < 5:
        raise ValueError("at least 5 real COLOUR photos or film frames of that stock are needed")
    st, n = band_stats(labs)
    bands = []
    for k in range(5):
        ba, bb, bc = BASE_BANDS[k]
        if n[k] < 500:
            bands.append((0.0, 0.0, 1.0))
            continue
        bands.append((float(np.clip(st[k, 0] - ba, -8, 8)), float(np.clip(st[k, 1] - bb, -10, 10)),
                      float(np.clip(st[k, 2] / max(bc, 1e-3), 0.6, 1.5))))
    title = "🎞 Look: " + (str(name).strip() or "my film stock")[:40]
    looks = learned_looks()
    looks[title] = dict(sat=1.0, warm=0.0, shadow=(0, 0), high=(0, 0), lift=0.0, contrast=1.0, two_strip=0.0,
                        bands=bands, note=f"learned from {len(labs)} of your photos")
    path = LOOKS_FILE or _looks_file()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        json.dump(looks, f, indent=1)
    os.replace(path + ".tmp", path)
    ERAS[title] = looks[title]
    if title not in CHOICES:
        CHOICES.append(title)
    log(f"🎞 Film look '{title}' made from {len(labs)} photo(s).")
    return title


ERAS.update(STOCKS)
ERAS.update(learned_looks())
CHOICES = [AUTO, OFF] + list(ERAS)


def era_for_year(year):
    if year is None:
        return OFF
    y = int(year)
    if y < 1930:
        return "1920s and earlier (two-colour)"
    for start, name in ((1940, "1930s (two-strip Technicolor)"), (1950, "1940s (three-strip Technicolor)"),
                        (1960, "1950s (Technicolor / Eastmancolor)"), (1970, "1960s (Eastmancolor)"),
                        (1980, "1970s (warm, soft film)"), (1990, "1980s (punchy colour)")):
        if y < start:
            return name
    return "1990s and later (modern, neutral)"


def year_of(path, info=None):
    """A film year from the file name ("Casablanca (1942)", "Casablanca.1942.1080p") or its information."""
    name = os.path.basename(path or "")
    m = re.findall(r"(?<!\d)(18[89]\d|19\d\d|20[0-4]\d)(?!\d)", name)
    m = [y for y in m if not re.search(y + r"\s*p", name)]        # not "1080p"-like numbers
    if m:
        return int(m[0])
    tags = getattr(info, "tags", None) or {}
    for k in ("date", "year", "creation_time", "DATE", "YEAR"):
        v = str(tags.get(k, ""))
        mm = re.search(r"(18[89]\d|19\d\d|20[0-4]\d)", v)
        if mm and k != "creation_time":                            # creation_time = when the FILE was made
            return int(mm.group(1))
    return None


def resolve(choice, path=None, info=None):
    """The era to use (a key of ERAS) or None."""
    if choice in ERAS:
        return choice
    if choice == AUTO:
        e = era_for_year(year_of(path, info))
        return e if e in ERAS and e != "1990s and later (modern, neutral)" else None
    return None


def grade(L, ab, era, strength=1.0):
    """Era look on Lab (works on numpy or torch). L (...,1,H,W), ab (...,2,H,W) -> (L, ab)."""
    p = ERAS.get(era)
    if not p or strength <= 0:
        return L, ab
    k = float(strength)
    a, b = ab[..., 0:1, :, :], ab[..., 1:2, :, :]
    if p["two_strip"] > 0:              # two-colour film: colours squeezed onto the red-orange / blue-green axis
        ang = np.deg2rad(40.0)
        ux, uy = float(np.cos(ang)), float(np.sin(ang))
        along = a * ux + b * uy
        t = p["two_strip"] * k
        a, b = a * (1 - t) + along * ux * t, b * (1 - t) + along * uy * t
    s = 1 + (p["sat"] - 1) * k
    a, b = a * s, b * s
    w = p["warm"] * k
    a, b = a + 2.0 * w, b + 6.0 * w
    sh = ((50.0 - L) / 50.0).clip(0, 1)
    hi = ((L - 50.0) / 50.0).clip(0, 1)
    a = a + (sh * p["shadow"][0] + hi * p["high"][0]) * k
    b = b + (sh * p["shadow"][1] + hi * p["high"][1]) * k
    if p.get("bands"):                  # 🎞 the stock's own shadows / middle tones / highlights
        wsum, da, db, dc = 0.0, 0.0, 0.0, 0.0
        for cen, (ba, bb, bc) in zip(BAND_CENTERS, p["bands"]):
            w = (1.0 - abs(L - cen) / 20.0).clip(0, 1)
            wsum = wsum + w
            da, db, dc = da + w * ba, db + w * bb, dc + w * (bc - 1.0)
        wsum = wsum + 1e-6
        cs = 1.0 + k * dc / wsum
        a = a * cs + k * da / wsum
        b = b * cs + k * db / wsum
    c = 1 + (p["contrast"] - 1) * k
    L2 = (L - 50.0) * c + 50.0
    L2 = L2 + p["lift"] * k * (1 - L2 / 100.0).clip(0, 1)           # lifted blacks
    L2 = L2.clip(0, 100)
    if hasattr(ab, "new_tensor") or type(ab).__module__.startswith("torch"):
        import torch
        return L2, torch.cat([a, b], -3)
    return L2, np.concatenate([a, b], -3)
