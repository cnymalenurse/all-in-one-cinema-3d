# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""🧩 "Know what things are" for 🤖 Claude Colorizer AI - semantic segmentation.

A free scene-segmentation model (UperNet ConvNeXt-small, MIT licence, trained on the 150 ADE20K classes - sky,
tree, grass, water, person, car, wall, road …) labels every pixel of a frame. The labels are grouped into kinds of
things whose colours behave alike (sky, plants, grass, water, ground, road, buildings, indoor surfaces, vehicles,
furniture, fabrics, food, animals …). Claude Colorizer AI learns the real colours of each kind - per brightness -
from the example photos (your own, downloaded and AI photos) and, where its colour models disagree or give a kind
of thing an unreal colour (brown sky, blue grass), steers it toward the colours that kind really has.

The model (about 330 MB) is installed by the installer / download_models.bat - never while colorizing. Without it
Claude Colorizer AI works as before."""
import os
import threading

import numpy as np

from .config import FOLDERS

REPO = "openmmlab/upernet-convnext-small"
SEG_DIR = os.path.join(FOLDERS["models"], "segmentation", "upernet-convnext-small")
FILES = ["config.json", "preprocessor_config.json", "pytorch_model.bin"]
SIZE_MB = 330
IN_SIZE = 512

# kinds of things (index = group id; 0 = other / unknown)
GROUPS = ["other", "sky", "plants", "grass", "water", "ground", "road", "building", "indoor", "person",
          "vehicle", "furniture", "fabric", "food", "animal", "metal & glass"]
_WORDS = [  # (group, words found in the ADE20K label)
    ("sky", ("sky",)),
    ("plants", ("tree", "plant", "palm", "flower", "bush", "leaves", "hedge")),
    ("grass", ("grass", "field", "lawn")),
    ("water", ("water", "sea", "river", "lake", "waterfall", "pool", "fountain")),
    ("ground", ("earth", "sand", "mountain", "hill", "rock", "stone", "dirt", "land", "snow")),
    ("road", ("road", "sidewalk", "path", "runway", "crosswalk", "pavement")),
    ("building", ("building", "house", "skyscraper", "tower", "hovel", "bridge", "fence", "column", "awning",
                  "booth", "stairway", "steps", "pier")),
    ("indoor", ("wall", "floor", "ceiling", "door", "windowpane", "window", "stairs", "railing", "screen door",
                "countertop", "fireplace", "bannister")),
    ("person", ("person",)),
    ("vehicle", ("car", "bus", "truck", "van", "boat", "airplane", "bicycle", "minibike", "train", "ship",
                 "tractor", "motorbike", "vehicle")),
    ("furniture", ("bed", "cabinet", "table", "chair", "sofa", "shelf", "desk", "wardrobe", "bench", "stool",
                   "chest of drawers", "bookcase", "counter", "armchair", "seat", "case", "drawer", "buffet")),
    ("fabric", ("curtain", "rug", "pillow", "blanket", "cushion", "towel", "apparel", "tent", "canopy", "flag")),
    ("food", ("food", "fruit", "plate", "bowl", "cake", "vegetable")),
    ("animal", ("animal", "dog", "cat", "horse", "cow", "bird")),
    ("metal & glass", ("lamp", "light", "chandelier", "sconce", "mirror", "glass", "bottle", "car", "pole",
                       "streetlight", "signboard", "sign", "monitor", "television", "radiator", "oven", "stove",
                       "refrigerator", "microwave", "washer", "dishwasher", "kitchen", "sink", "bathtub", "toilet")),
]
G = len(GROUPS)


def group_of(label):
    """ADE20K label -> group id (whole words only: "seat" is furniture, not "sea")."""
    import re
    t = (label or "").strip().lower()
    for name, words in _WORDS:
        if any(re.search(r"(?<![a-z])" + re.escape(w) + r"(?![a-z])", t) for w in words):
            return GROUPS.index(name)
    return 0


def is_installed():
    return all(os.path.exists(os.path.join(SEG_DIR, f)) for f in FILES)


def download(log=print, stop=None):
    """Model files -> models/segmentation (resumable). Run by the installer / download_models.bat."""
    if is_installed():
        return SEG_DIR
    from .hfget import hf_file
    log(f"Scene segmentation model (UperNet ConvNeXt-small, MIT licence, about {SIZE_MB} MB)")
    for f in FILES:
        hf_file(REPO, f, os.path.join(SEG_DIR, f), log=log, what=f"segmentation {f}", min_bytes=1, stop=stop)
    return SEG_DIR


class Segmenter:
    """Labels every pixel: (H,W) uint8 group ids."""

    def __init__(self, device="cuda", log=print):
        import json
        import torch
        from transformers import UperNetForSemanticSegmentation
        self.torch = torch
        self.device = device
        self.half = str(device).startswith("cuda")
        m = UperNetForSemanticSegmentation.from_pretrained(SEG_DIR)
        m.eval()
        self.model = (m.half() if self.half else m).to(device)
        with open(os.path.join(SEG_DIR, "config.json"), encoding="utf-8") as f:
            id2label = json.load(f).get("id2label", {})
        n = max(int(k) for k in id2label) + 1 if id2label else 150
        self.lut = np.array([group_of(id2label.get(str(i), "")) for i in range(n)], np.uint8)
        self.lut_t = torch.from_numpy(self.lut.astype(np.int64)).to(device)
        self.lock = threading.Lock()
        log("  🧩 Claude Colorizer AI knows what things are (scene segmentation ready)")

    def groups_torch(self, gray, out_size):
        """gray (B,1 or 3,H,W) torch 0..1 on the device -> (B,out,out) long group ids (on the device)."""
        torch = self.torch
        F = torch.nn.functional
        x = gray.float()
        if x.shape[1] == 1:
            x = x.expand(-1, 3, -1, -1)
        x = F.interpolate(x, size=(IN_SIZE, IN_SIZE), mode="bilinear", align_corners=False)
        mean = torch.tensor([0.485, 0.456, 0.406], device=x.device).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=x.device).view(1, 3, 1, 1)
        x = (x - mean) / std
        with self.lock, torch.inference_mode():
            logits = self.model(pixel_values=x.half() if self.half else x).logits
            logits = F.interpolate(logits.float(), size=(out_size, out_size), mode="bilinear", align_corners=False)
            return self.lut_t[logits.argmax(1)]

    def groups(self, gray_u8, out_size=None):
        """gray (H,W) uint8 (numpy) -> (out,out) uint8 group ids."""
        torch = self.torch
        g = torch.from_numpy(np.ascontiguousarray(gray_u8)).float().div(255.0)[None, None].to(self.device)
        size = out_size or gray_u8.shape[0]
        return self.groups_torch(g, size)[0].to(torch.uint8).cpu().numpy()


_SEG = {}


def get(device="cuda", log=print):
    """The shared segmenter, or None when the model is not installed / cannot be loaded."""
    if "s" in _SEG:
        return _SEG["s"]
    s = None
    if is_installed():
        try:
            s = Segmenter(device, log)
        except Exception as e:      # noqa
            log(f"  🧩 scene segmentation not used ({type(e).__name__}: {str(e)[:80]})")
    else:
        log("  🧩 scene segmentation not installed - run download_models.bat to let Claude Colorizer AI know "
            "what things are")
    _SEG["s"] = s
    return s


def release():
    _SEG.clear()
