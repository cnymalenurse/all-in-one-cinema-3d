import hashlib
import gc
import os
import sys
import tempfile
import threading
import urllib.request
import shutil
import warnings

from color_utils import lab_to_bgr_preserving_luminance

try:
    import cv2
    import numpy as np
    import torch
    import torch.nn.functional as functional
except Exception:
    cv2 = None
    np = None
    torch = None
    functional = None


MODEL_NAME = "DDColor-Tiny"
MODEL_REPOSITORY = "piddnad/ddcolor_paper_tiny"
MODEL_REVISION = "cf9fd99c1d7472689ec7413441c1b799a51866a3"
MODEL_URL = (
    "https://huggingface.co/piddnad/ddcolor_paper_tiny/resolve/"
    + MODEL_REVISION
    + "/pytorch_model.bin"
)
MODEL_SHA256 = "8a1277bc90a1bfbb6d2d83933a9a6bc821931879ca93e26e4fcec12165d41fce"
MODEL_SIZE_BYTES = 220372845
MODEL_INPUT_SIZE = 512
LARGE_MODEL_NAME = "DDColor-Large"
LARGE_MODEL_REPOSITORY = "piddnad/ddcolor_modelscope"
LARGE_MODEL_REVISION = "060f67494e31883a4b13cb27f889f3154847ada4"
LARGE_MODEL_URL = (
    "https://huggingface.co/piddnad/ddcolor_modelscope/resolve/"
    + LARGE_MODEL_REVISION
    + "/pytorch_model.bin"
)
LARGE_MODEL_SHA256 = "d81711971ec59200da26d5e8a1afae8dd3778d495ea8ad7a7dadc769f403f7e7"
LARGE_MODEL_SIZE_BYTES = 911914869
LARGE_MODEL_INPUT_SIZE = 512
ARTISTIC_MODEL_NAME = "ReOldify DDColor (Artistic)"
ARTISTIC_MODEL_REPOSITORY = "piddnad/ddcolor_artistic"
ARTISTIC_MODEL_REVISION = "aa10f72fffc89a6658e37b48556050b4d9a26f63"
ARTISTIC_MODEL_URL = (
    "https://huggingface.co/piddnad/ddcolor_artistic/resolve/"
    + ARTISTIC_MODEL_REVISION
    + "/pytorch_model.bin"
)
ARTISTIC_MODEL_SHA256 = "5a076e84efce59848394f572a105f7b78f7f6e917f615d1ee88537241b96dca3"
ARTISTIC_MODEL_SIZE_BYTES = 911914869
ARTISTIC_MODEL_INPUT_SIZE = 512


class ModelRuntime:
    def __init__(
        self, learned_dir, color_prior=None, variant="tiny", network_allowed=None
    ):
        if variant not in ("tiny", "large", "artistic"):
            raise ValueError(
                "DDColor model variant must be 'tiny', 'large', or 'artistic'."
            )
        self.learned_dir = learned_dir
        self.color_prior = color_prior
        self.variant = variant
        self.low_light_enabled = False
        self.network_allowed = network_allowed or (lambda: True)
        self.models_dir = os.path.join(learned_dir, "models")
        os.makedirs(self.models_dir, exist_ok=True)
        filename = (
            {
                "tiny": "ddcolor_paper_tiny.pth",
                "large": "ddcolor_modelscope_large.pth",
                "artistic": "ddcolor_artistic_reoldify.pth",
            }[variant]
        )
        self.model_path = os.path.join(self.models_dir, filename)
        self.model = None
        self.device = self._select_device()
        self._lock = threading.RLock()
        self._cuda_graph = None
        self._cuda_graph_disabled = False

    def _metadata(self):
        if self.variant == "tiny":
            return {
                "name": MODEL_NAME,
                "repository": MODEL_REPOSITORY,
                "revision": MODEL_REVISION,
                "url": MODEL_URL,
                "sha256": MODEL_SHA256,
                "size_bytes": MODEL_SIZE_BYTES,
                "input_size": MODEL_INPUT_SIZE,
                "encoder_name": "convnext-t",
            }
        if self.variant == "large":
            return {
                "name": LARGE_MODEL_NAME,
                "repository": LARGE_MODEL_REPOSITORY,
                "revision": LARGE_MODEL_REVISION,
                "url": LARGE_MODEL_URL,
                "sha256": LARGE_MODEL_SHA256,
                "size_bytes": LARGE_MODEL_SIZE_BYTES,
                "input_size": LARGE_MODEL_INPUT_SIZE,
                "encoder_name": "convnext-l",
            }
        return {
            "name": ARTISTIC_MODEL_NAME,
            "repository": ARTISTIC_MODEL_REPOSITORY,
            "revision": ARTISTIC_MODEL_REVISION,
            "url": ARTISTIC_MODEL_URL,
            "sha256": ARTISTIC_MODEL_SHA256,
            "size_bytes": ARTISTIC_MODEL_SIZE_BYTES,
            "input_size": ARTISTIC_MODEL_INPUT_SIZE,
            "encoder_name": "convnext-l",
        }

    @staticmethod
    def _select_device():
        if torch is None:
            return "cpu"
        return "cuda" if torch.cuda.is_available() else "cpu"

    def status(self):
        verified = self.verify()
        metadata = self._metadata()
        return {
            "installed": verified,
            "sha256_verified": verified,
            "device": self.device,
            "variant": self.variant,
            "model": metadata["name"],
            "repository": metadata["repository"],
            "revision": metadata["revision"],
            "size_bytes": metadata["size_bytes"],
        }

    def verify(self):
        return self.verify_hash(self.model_path) if os.path.isfile(self.model_path) else False

    def verify_hash(self, path):
        expected_hash = self._metadata()["sha256"]
        digest = hashlib.sha256()
        with open(path, "rb") as model_file:
            for block in iter(lambda: model_file.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest() == expected_hash

    def download(self, progress_cb=None, cancel_check=None):
        if self.verify():
            return self.model_path
        if os.path.exists(self.model_path):
            raise FileExistsError(
                "The existing {} file failed verification and was not overwritten: "
                "{}. Move it elsewhere before retrying.".format(
                    self._metadata()["name"], self.model_path
                )
            )

        if not self.network_allowed() or (cancel_check and cancel_check()):
            raise RuntimeError(
                "The DDColor download was cancelled because app network access is "
                "disabled or video processing is active."
            )
        metadata = self._metadata()
        if shutil.disk_usage(self.models_dir).free < metadata["size_bytes"]:
            raise OSError(
                "There is not enough free space to download {} into the app's "
                "model store.".format(metadata["name"])
            )
        fd, temp_path = tempfile.mkstemp(
            prefix="ddcolor-{}-".format(self.variant),
            suffix=".download",
            dir=self.models_dir,
        )
        os.close(fd)
        try:
            request = urllib.request.Request(
                metadata["url"],
                headers={"User-Agent": "AI-Video-Colorizer/1.0"},
            )
            with urllib.request.urlopen(request, timeout=60) as response:
                total = int(
                    response.headers.get("Content-Length", metadata["size_bytes"])
                )
                if total != metadata["size_bytes"]:
                    raise RuntimeError(
                        "{} download size did not match the published checkpoint.".format(
                            metadata["name"]
                        )
                    )
                downloaded = 0
                with open(temp_path, "wb") as output:
                    while True:
                        if not self.network_allowed() or (
                            cancel_check and cancel_check()
                        ):
                            raise RuntimeError(
                                "The DDColor download was cancelled because app network "
                                "access is disabled or video processing is active."
                            )
                        block = response.read(1024 * 1024)
                        if not block:
                            break
                        output.write(block)
                        downloaded += len(block)
                        if progress_cb:
                            progress_cb(downloaded, total)
            if os.path.getsize(temp_path) != metadata["size_bytes"]:
                raise RuntimeError("{} download was incomplete.".format(metadata["name"]))
            if not self.verify_hash(temp_path):
                raise RuntimeError(
                    "{} SHA-256 mismatch; download rejected.".format(metadata["name"])
                )
            if not self.network_allowed() or (cancel_check and cancel_check()):
                raise RuntimeError("The DDColor download was cancelled.")
            # A different file may have appeared while the download was running.
            if os.path.exists(self.model_path):
                raise FileExistsError(
                    "A file appeared at the model destination during download; "
                    "it was not overwritten: " + self.model_path
                )
            os.rename(temp_path, self.model_path)
        finally:
            if os.path.exists(temp_path):
                os.remove(temp_path)
        return self.model_path

    def load(self):
        with self._lock:
            if self.model is not None:
                return
            if torch is None or cv2 is None or np is None:
                raise RuntimeError(
                    "{} requires the PyTorch, OpenCV, and NumPy dependencies.".format(
                        self._metadata()["name"]
                    )
                )
            if not self.verify():
                model_name = self._metadata()["name"]
                raise RuntimeError(
                    "{} is not installed or its checkpoint failed SHA-256 verification. "
                    "Use Install video models to download the verified model.".format(
                        model_name
                    )
                )

            metadata = self._metadata()
            vendor_dir = os.path.join(
                os.path.dirname(os.path.abspath(__file__)),
                "third_party",
                "ddcolor",
            )
            if vendor_dir not in sys.path:
                sys.path.insert(0, vendor_dir)
            from ddcolor import DDColor

            model = DDColor(
                encoder_name=metadata["encoder_name"],
                decoder_name="MultiScaleColorDecoder",
                input_size=(metadata["input_size"], metadata["input_size"]),
                num_output_channels=2,
                last_norm="Spectral",
                do_normalize=False,
                num_queries=100,
                num_scales=3,
                dec_layers=9,
            )
            try:
                state_dict = torch.load(
                    self.model_path, map_location="cpu", weights_only=True
                )
            except TypeError as exc:
                raise RuntimeError(
                    "This PyTorch version cannot safely load the {} checkpoint. ".format(
                        metadata["name"]
                    )
                    + "Upgrade PyTorch to a version that supports weights_only=True."
                ) from exc
            if isinstance(state_dict, dict) and "params" in state_dict:
                state_dict = state_dict["params"]
            model.load_state_dict(state_dict, strict=True)
            model.to(self.device)
            if self.device == "cpu" and torch.backends.mkldnn.is_available() and torch.backends.mkldnn.enabled:
                model.to(memory_format=torch.channels_last)
            model.eval()
            self.model = model

    def unload(self):
        with self._lock:
            self._cuda_graph = None
            self._cuda_graph_disabled = False
            self.model = None
        gc.collect()
        if torch is not None and self.device == "cuda":
            torch.cuda.empty_cache()

    # Half precision roughly doubles GPU speed; it is turned off for good if it ever produces invalid output.
    use_half = True

    def _capture_cuda_graph(self, input_tensor):
        free_bytes, _ = torch.cuda.mem_get_info(input_tensor.device)
        if free_bytes < 2 * 1024 ** 3:
            raise RuntimeError("Less than 2 GiB of GPU memory is available for graph capture.")
        static_input = torch.empty_like(input_tensor)
        static_input.copy_(input_tensor)
        stream = torch.cuda.Stream(device=input_tensor.device)
        stream.wait_stream(torch.cuda.current_stream(input_tensor.device))
        with torch.cuda.stream(stream), torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
            for _ in range(3):
                self.model(static_input)
        torch.cuda.current_stream(input_tensor.device).wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, capture_error_mode="thread_local"), torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
            output = self.model(static_input)
        return graph, static_input, output

    def _graph_ab(self, input_tensor, height, width):
        graph, static_input, output = self._cuda_graph
        with torch.inference_mode():
            static_input.copy_(input_tensor)
            graph.replay()
            return functional.interpolate(
                output.float(), size=(height, width), mode="bilinear",
                align_corners=False)[0].float().cpu().numpy().transpose(1, 2, 0)

    def _infer_ab(self, input_tensor, height, width):
        def run(half):
            with torch.inference_mode():
                if half:
                    with torch.autocast("cuda", dtype=torch.float16):
                        out = self.model(input_tensor)
                else:
                    out = self.model(input_tensor)
                out = functional.interpolate(
                    out.float(), size=(height, width), mode="bilinear", align_corners=False
                )[0].float().cpu().numpy().transpose(1, 2, 0)
            return out
        if self.use_half and self.device == "cuda":
            with self._lock:
                try:
                    if self.variant == "tiny" and not self._cuda_graph_disabled:
                        if self._cuda_graph is None:
                            baseline = run(True)
                            if not np.isfinite(baseline).all():
                                warnings.warn("Half-precision inference produced invalid values; using full precision.",
                                              RuntimeWarning)
                                self._cuda_graph_disabled = True
                                self.use_half = False
                                return run(False)
                            try:
                                self._cuda_graph = self._capture_cuda_graph(input_tensor)
                                graph_result = self._graph_ab(input_tensor, height, width)
                                if not np.array_equal(graph_result, baseline):
                                    raise RuntimeError("Captured graph did not match the original model output.")
                            except (RuntimeError, ValueError, TypeError, AttributeError) as exc:
                                self._cuda_graph = None
                                self._cuda_graph_disabled = True
                                warnings.warn("CUDA graph acceleration unavailable; using standard inference: {}".format(exc),
                                              RuntimeWarning)
                            return baseline
                        try:
                            out = self._graph_ab(input_tensor, height, width)
                        except (RuntimeError, ValueError) as exc:
                            self._cuda_graph = None
                            self._cuda_graph_disabled = True
                            warnings.warn("CUDA graph acceleration failed; using standard inference: {}".format(exc),
                                          RuntimeWarning)
                            out = run(True)
                    else:
                        out = run(True)
                    if np.isfinite(out).all():
                        return out
                    warnings.warn("Half-precision inference produced invalid values; using full precision.",
                                  RuntimeWarning)
                except (RuntimeError, ValueError) as exc:
                    warnings.warn("Half-precision inference failed; using full precision: {}".format(exc),
                                  RuntimeWarning)
                self._cuda_graph = None
                self._cuda_graph_disabled = True
                self.use_half = False
                return run(False)
        return run(False)

    @staticmethod
    def _model_luminance(luminance, enabled=True):
        """Lift dark model input smoothly; the source luminance is restored in the output."""
        if not enabled:
            return luminance
        mean = float(np.mean(luminance))
        strength = float(np.clip((35.0 - mean) / 25.0, 0.0, 1.0))
        if strength <= 0.0:
            return luminance
        gamma = 1.0 - 0.28 * strength
        return 100.0 * np.power(np.clip(luminance / 100.0, 0.0, 1.0), gamma)

    def colorize_frame(self, grayscale_bgr):
        if grayscale_bgr is None or grayscale_bgr.size == 0:
            raise ValueError(
                "{} received an empty frame.".format(self._metadata()["name"])
            )
        if self.model is None:
            self.load()

        input_size = self._metadata()["input_size"]
        height, width = grayscale_bgr.shape[:2]
        if grayscale_bgr.ndim == 2:
            grayscale_bgr = cv2.cvtColor(grayscale_bgr, cv2.COLOR_GRAY2BGR)
        image = grayscale_bgr.astype(np.float32) / 255.0
        original_lab = cv2.cvtColor(grayscale_bgr, cv2.COLOR_BGR2LAB)
        resized = cv2.resize(
            image, (input_size, input_size), interpolation=cv2.INTER_AREA
        )
        resized_l = cv2.cvtColor(resized, cv2.COLOR_BGR2LAB)[:, :, :1]
        resized_l = self._model_luminance(resized_l, self.low_light_enabled)
        gray_lab = np.concatenate(
            (resized_l, np.zeros_like(resized_l), np.zeros_like(resized_l)), axis=-1
        )
        gray_rgb = cv2.cvtColor(gray_lab, cv2.COLOR_LAB2RGB)
        input_tensor = (
            torch.from_numpy(gray_rgb.transpose((2, 0, 1)))
            .float()
            .unsqueeze(0)
        )
        if self.device == "cuda":
            with self._lock:
                output_ab = self._infer_ab(input_tensor.to(self.device), height, width)
        else:
            output_ab = self._infer_ab(input_tensor.to(self.device), height, width)
        output_lab = original_lab.copy()
        output_lab[:, :, 1] = np.clip(
            np.round(output_ab[:, :, 0] + 128.0), 0, 255
        ).astype(np.uint8)
        output_lab[:, :, 2] = np.clip(
            np.round(output_ab[:, :, 1] + 128.0), 0, 255
        ).astype(np.uint8)
        if self.color_prior is not None:
            output_lab = self.color_prior.apply_lab(output_lab)
        return lab_to_bgr_preserving_luminance(output_lab, use_cuda=self.device == "cuda")
