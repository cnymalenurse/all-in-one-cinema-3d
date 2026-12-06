# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""Current local help topics, shared with the embedded colorizer's parser."""
import os

from video_colorizer.help_guide import IMG_RE, load_topics, match_terms, search

CATEGORIES = ["Start here", "3D", "Colorize", "Restore", "Upscale", "All-in-One",
              "Audio", "Tools", "Problems & fixes", "Full reference"]
ALIASES = {
    "scout": "tools", "publish": "tools", "updates": "tools", "cleanup": "tools",
    "sharing": "brain", "community": "brain", "tutor": "brain",
    "coloureditor": "scenecolour", "areafix": "scenecolour", "colorsmart": "scenecolour",
    "colourcheck": "scenecolour", "colourqc": "scenecolour", "pctune": "memory", "pcneeds": "memory",
    "lowpower": "memory", "netquiet": "brain", "repairall": "allinone",
    "repair3d": "3dswitches", "recipes": "allinone", "savedfiles": "files", "times": "memory",
}


def all_topics():
    return load_topics(os.path.join(os.path.dirname(os.path.dirname(__file__)), "HELP.md"))
