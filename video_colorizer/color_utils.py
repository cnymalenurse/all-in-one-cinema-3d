import cv2
import logging
import numpy as np
import threading

_GAMUT_CHROMA_LUT = np.clip(
    128.0 + (np.arange(256, dtype=np.float32) - 128.0) * 0.7, 0, 255
).astype(np.uint8)
_logger = logging.getLogger(__name__)
_cuda_init_lock = threading.Lock()
_cuda_backend = None
_cuda_disabled = False


class _CudaMismatch(Exception):
    pass


class _CudaLabConverter:
    def __init__(self, torch):
        self.torch = torch
        self.device = torch.device("cuda", torch.cuda.current_device())
        self.lock = threading.Lock()
        self.verified = False
        self.warm_verified = False
        self.warm_luts = {}
        indexes = np.arange(1 << 24, dtype=np.uint32)
        colors = np.empty((4096, 4096, 3), dtype=np.uint8)
        colors[:, :, 0] = (indexes >> 16).reshape(4096, 4096)
        colors[:, :, 1] = (indexes >> 8).reshape(4096, 4096)
        colors[:, :, 2] = indexes.reshape(4096, 4096)
        del indexes
        forward = cv2.cvtColor(colors, cv2.COLOR_LAB2BGR).reshape(-1, 3)
        reverse = cv2.cvtColor(colors, cv2.COLOR_BGR2LAB).reshape(-1, 3)
        reverse_l = reverse[:, 0].copy()
        self.forward = torch.from_numpy(forward).to(self.device)
        self.reverse_l = torch.from_numpy(reverse_l).to(self.device)
        self.reverse = torch.from_numpy(reverse).to(self.device)
        self.chroma = torch.from_numpy(_GAMUT_CHROMA_LUT).to(self.device)

    def _index(self, frame):
        values = frame.to(self.torch.int32)
        return (values[:, :, 0] << 16) | (values[:, :, 1] << 8) | values[:, :, 2]

    def convert(self, lab):
        with self.lock:
            raw = lab.copy() if lab.dtype == np.uint8 else np.clip(lab, 0, 255).astype(np.uint8)
            candidate = self.torch.from_numpy(raw).to(self.device)
            output = self._convert_tensor(candidate).cpu().numpy()
            if not self.verified:
                if not np.array_equal(output, _cpu_lab_to_bgr_preserving_luminance(lab)):
                    raise _CudaMismatch("GPU color conversion did not match the CPU result.")
                self.verified = True
            return output

    def reduce_warm_cast(self, bgr, strength, lut):
        torch = self.torch
        with self.lock:
            image = torch.from_numpy(np.ascontiguousarray(bgr)).to(self.device)
            candidate = self.reverse[self._index(image)]
            gpu_lut = self.warm_luts.get(strength)
            if gpu_lut is None:
                if len(self.warm_luts) >= 8:
                    self.warm_luts.pop(next(iter(self.warm_luts)))
                gpu_lut = torch.from_numpy(lut.copy()).to(self.device)
                self.warm_luts[strength] = gpu_lut
            indices = candidate[:, :, 1].to(torch.int32) * 256 + candidate[:, :, 2].to(torch.int32)
            candidate[:, :, 1:] = gpu_lut.reshape(65536, 2)[indices]
            output = self._convert_tensor(candidate).cpu().numpy()
            if not self.warm_verified:
                lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
                indices = lab[:, :, 1].astype(np.uint16) * 256 + lab[:, :, 2]
                lab[:, :, 1:] = np.take(lut.reshape(65536, 2), indices, axis=0)
                if not np.array_equal(output, _cpu_lab_to_bgr_preserving_luminance(lab)):
                    raise _CudaMismatch("GPU red-orange correction did not match the CPU result.")
                self.warm_verified = True
            return output

    def _convert_tensor(self, candidate):
        torch = self.torch
        target = candidate[:, :, 0].clone()

        def image_and_diff():
            result = self.forward[self._index(candidate)]
            actual = self.reverse_l[self._index(result)]
            diff = (actual.to(torch.int16) - target.to(torch.int16)).abs()
            return result, actual, diff

        result, actual, diff = image_and_diff()
        if int(diff.max()) > 1:
            for _ in range(5):
                mask = diff > 2
                if not bool(mask.any()):
                    break
                for channel in (1, 2):
                    old = candidate[:, :, channel]
                    candidate[:, :, channel] = torch.where(
                        mask, self.chroma[old.to(torch.int32)], old)
                result, actual, diff = image_and_diff()
            mask = diff > 2
            if bool(mask.any()):
                for channel in (1, 2):
                    candidate[:, :, channel] = torch.where(mask, 128, candidate[:, :, channel])
                result, actual, diff = image_and_diff()
            for _ in range(4):
                if int(diff.max()) <= 1:
                    break
                error = target.to(torch.int16) - actual.to(torch.int16)
                candidate[:, :, 0] = torch.clamp(
                    candidate[:, :, 0].to(torch.int16) + error, 0, 255).to(torch.uint8)
                result, actual, diff = image_and_diff()
            if int(diff.max()) > 1:
                mask = diff > 2
                if bool(mask.any()):
                    for channel in (1, 2):
                        candidate[:, :, channel] = torch.where(mask, 128, candidate[:, :, channel])
                    result = self.forward[self._index(candidate)]
        return result


def _disable_cuda(reason):
    global _cuda_backend, _cuda_disabled
    with _cuda_init_lock:
        _cuda_backend = None
        _cuda_disabled = True
    _logger.warning("GPU color finishing unavailable; using CPU: %s", reason)


def _get_cuda_backend():
    global _cuda_backend, _cuda_disabled
    with _cuda_init_lock:
        if _cuda_disabled or _cuda_backend is not None:
            return _cuda_backend
        try:
            import torch
        except ImportError as exc:
            _cuda_disabled = True
            _logger.warning("GPU color finishing unavailable; using CPU: %s", exc)
            return None
        if not torch.cuda.is_available():
            _cuda_disabled = True
            _logger.warning("GPU color finishing unavailable; using CPU: CUDA is unavailable.")
            return None
        try:
            free, _ = torch.cuda.mem_get_info()
        except RuntimeError as exc:
            _cuda_disabled = True
            _logger.warning("GPU color finishing unavailable; using CPU: %s", exc)
            return None
        if free < 1024 ** 3:
            _cuda_disabled = True
            _logger.warning("GPU color finishing unavailable; using CPU: less than 1 GiB of GPU memory is free.")
            return None
        try:
            _cuda_backend = _CudaLabConverter(torch)
        except (torch.cuda.OutOfMemoryError, MemoryError, cv2.error) as exc:
            _cuda_disabled = True
            _logger.warning("GPU color finishing unavailable; using CPU: %s", exc)
        return _cuda_backend


def lab_to_bgr_preserving_luminance(lab, use_cuda=False):
    if use_cuda:
        backend = _get_cuda_backend()
        if backend is not None:
            try:
                return backend.convert(lab)
            except (_CudaMismatch, backend.torch.cuda.OutOfMemoryError) as exc:
                _disable_cuda(exc)
    return _cpu_lab_to_bgr_preserving_luminance(lab)


def reduce_warm_cast_cuda(bgr, strength, lut):
    if not isinstance(bgr, np.ndarray) or bgr.dtype != np.uint8 or bgr.ndim != 3 or bgr.shape[2] != 3 or not bgr.size:
        return None
    backend = _get_cuda_backend()
    if backend is not None:
        try:
            return backend.reduce_warm_cast(bgr, strength, lut)
        except (_CudaMismatch, backend.torch.cuda.OutOfMemoryError) as exc:
            _disable_cuda(exc)
    return None


def _cpu_lab_to_bgr_preserving_luminance(lab):
    candidate = lab.copy() if lab.dtype == np.uint8 else np.clip(lab, 0, 255).astype(np.uint8)
    target_l = candidate[:, :, 0].copy()
    result = cv2.cvtColor(candidate, cv2.COLOR_LAB2BGR)
    actual_l = cv2.cvtColor(result, cv2.COLOR_BGR2LAB)[:, :, 0]
    diff = cv2.absdiff(actual_l, target_l)
    if cv2.minMaxLoc(diff)[1] <= 1:
        return result
    for _ in range(5):
        out_of_gamut = cv2.threshold(diff, 2, 255, cv2.THRESH_BINARY)[1]
        if not cv2.countNonZero(out_of_gamut):
            break
        mapped = cv2.LUT(candidate, _GAMUT_CHROMA_LUT)
        mapped[:, :, 0] = candidate[:, :, 0]
        cv2.copyTo(mapped, out_of_gamut, candidate)
        result = cv2.cvtColor(candidate, cv2.COLOR_LAB2BGR)
        actual_l = cv2.cvtColor(result, cv2.COLOR_BGR2LAB)[:, :, 0]
        diff = cv2.absdiff(actual_l, target_l)
    out_of_gamut = cv2.threshold(diff, 2, 255, cv2.THRESH_BINARY)[1]
    if cv2.countNonZero(out_of_gamut):
        neutral = np.full_like(candidate, 128)
        neutral[:, :, 0] = candidate[:, :, 0]
        cv2.copyTo(neutral, out_of_gamut, candidate)
        result = cv2.cvtColor(candidate, cv2.COLOR_LAB2BGR)
        actual_l = cv2.cvtColor(result, cv2.COLOR_BGR2LAB)[:, :, 0]
        diff = cv2.absdiff(actual_l, target_l)
    for _ in range(4):
        if cv2.minMaxLoc(diff)[1] <= 1:
            return result
        error = target_l.astype(np.int16) - actual_l.astype(np.int16)
        candidate[:, :, 0] = np.clip(
            candidate[:, :, 0].astype(np.int16) + error, 0, 255
        ).astype(np.uint8)
        result = cv2.cvtColor(candidate, cv2.COLOR_LAB2BGR)
        actual_l = cv2.cvtColor(result, cv2.COLOR_BGR2LAB)[:, :, 0]
        diff = cv2.absdiff(actual_l, target_l)
    out_of_tolerance = cv2.threshold(diff, 2, 255, cv2.THRESH_BINARY)[1]
    if cv2.countNonZero(out_of_tolerance):
        neutral = np.full_like(candidate, 128)
        neutral[:, :, 0] = candidate[:, :, 0]
        cv2.copyTo(neutral, out_of_tolerance, candidate)
        result = cv2.cvtColor(candidate, cv2.COLOR_LAB2BGR)
    return result
