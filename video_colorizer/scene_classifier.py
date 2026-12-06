"""Optional, local-only scene classification; predictions are estimates."""
import hashlib
import os
import shutil
import tempfile
import urllib.request


MODEL_ID = "google/siglip-base-patch16-224"
REVISION = "7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed"
MODEL_BYTES = 812672320
FILES = {
    "config.json": (432, "git", "54bbd19bf5ee8f3dad513be4042dfa5dd9d85f15"),
    "model.safetensors": (MODEL_BYTES, "sha256", "2c63cb7d1f2e95ba501893cbb8faeb4ea9a3af295498d35097126228659c2af8"),
    "preprocessor_config.json": (368, "git", "3c352ecee4198efe2f6c6ba7446892b86203ed32"),
    "special_tokens_map.json": (409, "git", "6555f2261d409dea394d6b6973129a53b8725803"),
    "spiece.model": (798330, "sha256", "1e5036bed065526c3c212dfbe288752391797c4bb1a284aa18c9a0b23fcaf8ec"),
    "tokenizer.json": (2399357, "git", "6d6fd0bd6cc263099dc98e4fa383f90c9baa3521"),
    "tokenizer_config.json": (711, "git", "70741c5c1f6d21423ebf51ee77ef2fce868c33f2"),
}
LABELS = {
    "night": ("a black and white movie scene outdoors at night",
              "a black and white film still showing a dark outdoor scene at night"),
    "evening": ("a black and white movie scene outdoors at dusk",
                "a black and white film still outdoors in the evening at sunset"),
    "day": ("a black and white movie scene outdoors during the day",
            "a black and white film still outdoors in daylight"),
    "interior": ("a black and white movie scene inside a dimly lit room",
                 "a black and white film still of people indoors"),
}
LOOKS = {
    "evening": {"model_index": 2, "style_index": 0, "chroma_gain": 1.0,
                "warm_cast_reduction": 0.4, "low_light": True},
    "night": {"model_index": 1, "style_index": 0, "chroma_gain": 1.35,
              "warm_cast_reduction": 0.8, "low_light": True},
}


def _digest(path, kind, size):
    digest = hashlib.sha256() if kind == "sha256" else hashlib.sha1()
    if kind == "git":
        digest.update(("blob %d\0" % size).encode("ascii"))
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify(directory):
    for name, (size, kind, expected) in FILES.items():
        path = os.path.join(directory, name)
        if not os.path.isfile(path) or os.path.getsize(path) != size:
            return False
        if _digest(path, kind, size) != expected:
            return False
    return True


def download(directory, network_allowed, progress=None, cancel_check=None):
    if os.path.exists(directory):
        if verify(directory):
            return directory
        raise FileExistsError("The scene model folder already exists but failed verification: " + directory)
    if not network_allowed():
        raise RuntimeError("Enable app internet access before downloading the optional scene model.")
    parent = os.path.dirname(directory)
    os.makedirs(parent, exist_ok=True)
    if shutil.disk_usage(parent).free < sum(info[0] for info in FILES.values()) + 256 * 1024 ** 2:
        raise OSError("Not enough disk space for the optional scene model.")
    total = sum(info[0] for info in FILES.values())
    done = 0
    with tempfile.TemporaryDirectory(prefix=".scene-model-", dir=parent) as temporary:
        for name, (size, kind, expected) in FILES.items():
            if not network_allowed() or (cancel_check and cancel_check()):
                raise RuntimeError("The scene model download was cancelled.")
            url = f"https://huggingface.co/{MODEL_ID}/resolve/{REVISION}/{name}"
            request = urllib.request.Request(url, headers={"User-Agent": "AI-Video-Colorizer/1.0"})
            path = os.path.join(temporary, name)
            received = 0
            with urllib.request.urlopen(request, timeout=60) as response, open(path, "xb") as file:
                while True:
                    if not network_allowed() or (cancel_check and cancel_check()):
                        raise RuntimeError("The scene model download was cancelled.")
                    block = response.read(1024 * 1024)
                    if not block:
                        break
                    received += len(block)
                    if received > size:
                        raise RuntimeError("Scene model download exceeded its expected size: " + name)
                    file.write(block)
                    if progress:
                        progress(done + received, total)
            if received != size or _digest(path, kind, size) != expected:
                raise RuntimeError("Scene model file failed integrity verification: " + name)
            done += received
        os.rename(temporary, directory)
    return directory


def suggest(scores, min_margin=0.02):
    """Return a review suggestion, not a calibrated probability or a ground truth."""
    ordered = sorted(scores, key=scores.get, reverse=True)
    if ordered[0] in LOOKS and scores[ordered[0]] - scores[ordered[1]] >= min_margin:
        return ordered[0]
    return "unchanged"


class SceneClassifier:
    def __init__(self, directory):
        if not verify(directory):
            raise RuntimeError("The optional scene model is missing or failed verification.")
        import torch
        import torch.nn.functional as functional
        from transformers import AutoModel, AutoProcessor
        self.torch = torch
        self.functional = functional
        self.processor = AutoProcessor.from_pretrained(directory, local_files_only=True, use_fast=False)
        self.model = AutoModel.from_pretrained(
            directory, local_files_only=True, use_safetensors=True
        ).to("cpu").eval()
        text = self.processor(text=[prompt for prompts in LABELS.values() for prompt in prompts],
                              padding="max_length", return_tensors="pt")
        with torch.inference_mode():
            self.text_features = functional.normalize(self.model.get_text_features(**text), dim=-1)

    def classify(self, frame):
        import cv2
        from PIL import Image
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        inputs = self.processor(images=Image.fromarray(rgb), return_tensors="pt")
        with self.torch.inference_mode():
            image = self.functional.normalize(self.model.get_image_features(**inputs), dim=-1)
            raw = (image @ self.text_features.T)[0].tolist()
        scores = {label: sum(raw[i * 2:i * 2 + 2]) / 2
                  for i, label in enumerate(LABELS)}
        return suggest(scores)
