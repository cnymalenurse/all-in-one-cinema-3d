"""First-run defaults, applied only when no saved settings exist."""


def defaults(profile):
    limited = profile["tier"] == "conservative"
    return {
        "job": {"batch_size": profile["batch_size"],
                "depth_resolution": 392 if limited else 518},
        "extra": {
            "defaults_v3": True,
            "faces_on_v5": True,
            "restore": {"upscale": "Keep original size", "faces": 0.4},
            "upscale": {"upscale": profile["upscale"], "model": "general", "faces": 0.4},
            "audio": {"method": profile["audio_method"]},
            "allinone": {"upscale": profile["upscale"], "one_pass": not limited},
        },
    }
