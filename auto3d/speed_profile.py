"""Temporary, opt-in speed tradeoffs; never alter saved user settings."""
import copy


def apply(settings, tool, enabled):
    settings = copy.deepcopy(settings)
    if not enabled:
        return settings
    if tool == "3d":
        settings.speed = "Turbo"
    elif tool in ("restore", "upscale"):
        settings.turbo = True
    elif tool == "audio":
        settings.method = "classic"
    elif tool == "color":
        settings.quality_mode = "Fast"
    elif tool == "allinone":
        settings.restore_cfg["turbo"] = True
        settings.upscale_cfg["turbo"] = True
        settings.audio_cfg["method"] = "classic"
        settings.color_cfg["quality_mode"] = "Fast"
    return settings
