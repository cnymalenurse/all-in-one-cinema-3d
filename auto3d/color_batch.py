# All In One Cinema 3D Deluxe - Copyright (c) 2026 Michael Curkendall. All rights reserved. Free of charge - never to be sold. See LICENSE.md.
"""Batched colorizing: run several frames through the colour AI in ONE call.

The DDColor ONNX file is exported for exactly 1 frame per call, which leaves a big GPU like an
RTX 4070 waiting between tiny jobs. This module makes a batch-capable copy of the model:
  1. the input/output batch dimension is made dynamic,
  2. hard-coded reshape sizes that pin the batch to 1 are changed to "copy from input",
and then VERIFIES the copy: 2 frames in one call must give the same colours as 2 single calls.
Only a copy that passes is used; anything else silently keeps the safe 1-frame mode."""
import os

import numpy as np

_CACHE = {}       # (path, vendor) -> (session or None, max_batch)


def batch_limit(vram_gb):
    """Frames per call that comfortably fit next to the decoder/encoder (512x512 model)."""
    if vram_gb >= 10:
        return 8
    if vram_gb >= 6:
        return 4
    if vram_gb >= 3:
        return 2
    return 1


def _patch(path, out, log):
    import onnx
    from onnx import numpy_helper
    m = onnx.load(path)

    def dyn(vi):
        dims = vi.type.tensor_type.shape.dim
        if len(dims):
            dims[0].ClearField("dim_value")
            dims[0].dim_param = "batch"
    for v in list(m.graph.input) + list(m.graph.output):
        dyn(v)
    del m.graph.value_info[:]          # stale shapes recorded for batch=1
    inits = {i.name: i for i in m.graph.initializer}
    consts = {n.output[0]: n for n in m.graph.node if n.op_type == "Constant"}
    fixed = 0
    for n in m.graph.node:
        if n.op_type != "Reshape" or len(n.input) < 2:
            continue
        if any(a.name == "allowzero" and a.i == 1 for a in n.attribute):
            continue                   # there 0 means a real zero - leave it
        name = n.input[1]
        if name in inits:
            arr = numpy_helper.to_array(inits[name]).copy()
            if arr.ndim == 1 and arr.size > 1 and arr[0] == 1:
                arr[0] = 0             # 0 = "same size as the input" -> follows the batch
                inits[name].CopyFrom(numpy_helper.from_array(arr, name))
                fixed += 1
        elif name in consts:
            for a in consts[name].attribute:
                if a.name == "value":
                    arr = numpy_helper.to_array(a.t).copy()
                    if arr.ndim == 1 and arr.size > 1 and arr[0] == 1:
                        arr[0] = 0
                        a.t.CopyFrom(numpy_helper.from_array(arr, a.t.name))
                        fixed += 1
    from .trt import clamp_ir
    clamp_ir(m)                         # keep a format version the installed ONNX Runtime can read
    onnx.save(m, out + ".part")
    os.replace(out + ".part", out)
    log(f"  made batch-capable colour model ({fixed} reshapes adjusted)")


def _probe_input(shape, dtype, n):
    """Realistic grey test frames (gradients + texture) as model input."""
    s = shape[2] if isinstance(shape[2], int) and shape[2] > 0 else 512
    rng = np.random.default_rng(7)
    yy, xx = np.mgrid[0:s, 0:s] / s
    frames = []
    for i in range(n):
        g = 0.5 + 0.3 * np.sin(6 * xx + i) * np.cos(4 * yy - i) + 0.08 * rng.standard_normal((s, s))
        frames.append(np.repeat(np.clip(g, 0, 1)[None], 3, 0))
    return np.stack(frames).astype(dtype)


def _verify(batched, single, inp_name, shape, dtype):
    x = _probe_input(shape, dtype, 2)
    y2 = batched.run(None, {inp_name: x})[0].astype(np.float32)
    y1 = np.concatenate([single.run(None, {inp_name: x[i:i + 1]})[0] for i in range(2)]).astype(np.float32)
    if y2.shape != y1.shape:
        return False, float("inf")
    err = float(np.abs(y2 - y1).max() / (np.abs(y1).max() + 1e-6))
    return err < 0.02, err


def _why(e):
    """A short reason instead of ONNX Runtime's long error text."""
    t = str(e)
    if "Reshape" in t or "cannot be reshaped" in t or "requested shape" in t:
        return "its layout is built for exactly 1 frame - normal for this model"
    if "differs" in t or "small GPU" in t:
        return t
    return t.splitlines()[0][:120]


def batched_session(path, vendor, single, vram_gb, log=print):
    """Return (session, max_batch). Falls back to (None, 1) whenever batching isn't safe."""
    key = (path, vendor)
    if key in _CACHE:
        return _CACHE[key]
    result = (None, 1)
    limit = batch_limit(vram_gb)
    inp = single.get_inputs()[0]
    shape0 = inp.shape[0]
    try:
        if limit <= 1:
            raise RuntimeError("small GPU - one frame at a time")
        if isinstance(shape0, str) or shape0 is None or shape0 == -1:
            sess = single                          # model already accepts batches
        else:
            out = os.path.splitext(path)[0] + ".batch.onnx"
            if not os.path.exists(out) or os.path.getmtime(out) < os.path.getmtime(path):
                _patch(path, out, log)
            from .colorize import _new_session
            s_ = inp.shape[2] if isinstance(inp.shape[2], int) and inp.shape[2] > 0 else 512
            sess = _new_session(out, vendor, lambda m: None, profile=(inp.name, (3, s_, s_), limit))
        dtype = np.float16 if "float16" in inp.type else np.float32
        ok, err = _verify(sess, single, inp.name, inp.shape, dtype)
        if not ok:
            raise RuntimeError(f"batched output differs ({err:.3f})")
        result = (sess, limit)
        log(f"Colorizer: batched mode ON - {limit} frames per GPU call (verified, error {err:.4f})")
    except ImportError:
        log("Colorizer: one frame per call (install the 'onnx' package via Repair to enable batching)")
    except Exception as e:      # noqa
        log(f"Colorizer: {os.path.basename(path)} takes one frame per call ({_why(e)})")
    _CACHE[key] = result
    return result
