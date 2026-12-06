# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""📋 All-in-One plan: every video is analysed and gets its own list of steps - only what it really needs is
suggested (e.g. no colorizing for a film that is already in colour), each with the reason. The user can switch
every suggested step on or off per video, including the 🎬 3D conversion at the end; switched-off steps are
skipped."""
from .smart import SHAKY, _noisy, _true_h, needs_audio

STEPS = ("restore", "stabilize", "colorize", "upscale", "audio", "3d")
LABELS = {"restore": "🧹 Restore", "stabilize": "〰 Stabilise", "colorize": "🎨 Colorize",
          "upscale": "⬆ Upscale", "audio": "🔊 Sound", "3d": "🎬 3D"}
UPSCALE_TO = ("Full HD 1080p", "2K 1440p", "4K 2160p")


def suggest(a, want_3d=False, upscale_default="Full HD 1080p"):
    """Analysis (smart.analyse) -> {step: {"on": bool, "why": str}} plus "upscale_to"."""
    up = a["upscale"]
    th = _true_h(a)
    p = {}
    r = []
    if a["bw"]:
        r.append("old black & white film (dust, scratches, flicker)")
    if _noisy(a):
        r.append("grainy / noisy picture")
    if th < a["height"] * 0.8:
        r.append(f"real detail only about {th}p in a {a['height']}p file")
    if a["interlaced"]:
        r.append("interlaced (combing lines)")
    if up["flags"].get("deblock"):
        r.append("compression blocks")
    if a["shake"] >= SHAKY:
        r.append("shaky camera")
    p["restore"] = dict(on=bool(r), why=("needed: " + ", ".join(r)) if r else "not needed - clean picture")
    shaky = a["shake"] >= SHAKY
    p["stabilize"] = dict(on=shaky, why=f"camera shake {a['shake']:.2f}% of the width - "
                                        + ("smooth it" if shaky else "steady, not needed"))
    p["colorize"] = dict(on=bool(a["bw"]), why="black & white - colorize it" if a["bw"]
                         else "already in colour - skip")
    res = up["upscale"]
    to = res if res in UPSCALE_TO else ("Full HD 1080p" if res == "HD 720p" else None)
    p["upscale"] = dict(on=to is not None,
                        why=(f"real detail {th}p → {to}" if to else
                             f"already {a['height']}p with real detail - not needed"))
    p["upscale_to"] = to or upscale_default
    if not a["has_audio"]:
        p["audio"] = dict(on=False, why="no sound track", disabled=True)
    else:
        au = a.get("audio") or {}
        bits = []
        if a.get("channels") and a["channels"] < 6:
            bits.append({1: "mono", 2: "stereo"}.get(a["channels"], f"{a['channels']} ch") + " → 5.1 surround")
        if au.get("hum"):
            bits.append(f"{au['hum']} Hz hum")
        if au and au.get("floor_db", -99) > -55:
            bits.append("hiss")
        if au.get("clicks", 0) > 4:
            bits.append("clicks / crackle")
        need = needs_audio(a)
        p["audio"] = dict(on=need, why=("needed: " + ", ".join(bits)) if need and bits else
                          "needed" if need else "already clean surround - not needed")
    p["3d"] = dict(on=bool(want_3d), why="optional: also make a 3D version at the end (🎬 3D tab settings, "
                                         "🎬 Studio 3D)" + (" - on, as last time" if want_3d else ""))
    return p


def summary(plan):
    on = [LABELS[k] for k in STEPS if plan.get(k, {}).get("on")]
    return " → ".join(on) if on else "nothing to do"


def apply(s, plan):
    """Put a video's plan into the All-in-One settings (a copy is expected)."""
    if not plan:
        return s
    on = {k: bool(plan.get(k, {}).get("on")) for k in STEPS}
    s.restore = on["restore"] or on["stabilize"]          # stabilising runs inside the restore step
    if on["stabilize"] and not on["restore"]:
        cfg = dict(getattr(s, "restore_cfg", {}) or {})
        cfg.update(auto=False, dust=0, scratches=0, deflicker=0, denoise=0.0,
                   detailed_damage_scan=False)   # only the stabiliser
        s.restore_cfg = cfg
    s.stabilize = on["stabilize"]
    s.colorize = "Always" if on["colorize"] else "Never"
    s.upscale = plan.get("upscale_to", "Full HD 1080p") if on["upscale"] else "Off"
    s.audio = on["audio"]
    s.then_3d = on["3d"]
    s.plan = {k: on[k] for k in STEPS}
    s.plan["upscale_to"] = plan.get("upscale_to")
    return s
