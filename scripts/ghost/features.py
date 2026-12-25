"""DINOv2 patch features from a TFLite file, on the CPU or the NPU.

One loader for the Mac, the board's CPU and the board's NPU, so that a difference
between two runs comes from the hardware and not from the code around it.
"""

import os
from pathlib import Path

import cv2
import numpy as np

PATCH = 14
QNN_DELEGATE = "/usr/lib/libQnnTFLiteDelegate.so"


class PatchFeatures:
    def __init__(self, model, backend="cpu", threads=8, perf_mode="1", device_id="0",
                 cache_dir=None):
        from ai_edge_litert.interpreter import Interpreter, load_delegate
        delegates = []
        if backend == "npu":
            options = {"backend_type": "htp", "htp_device_id": device_id}
            if perf_mode is not None:
                options["htp_performance_mode"] = perf_mode
            if cache_dir:
                os.makedirs(cache_dir, exist_ok=True)   # a missing folder is ignored silently
                st = os.stat(model)
                options["cache_dir"] = str(cache_dir)
                options["model_token"] = f"{Path(model).stem}-{st.st_size}-{int(st.st_mtime)}"
            delegates = [load_delegate(QNN_DELEGATE, options=options)]
        self.net = Interpreter(model_path=str(model), num_threads=threads,
                               experimental_delegates=delegates)
        self.net.allocate_tensors()
        self.inp = self.net.get_input_details()[0]
        self.out = self.net.get_output_details()[0]
        _, self.height, self.width, channels = self.inp["shape"]
        if channels != 3:
            raise ValueError(f"expected a channels-last input, got {self.inp['shape']}")
        self.rows, self.cols = self.height // PATCH, self.width // PATCH

    def __call__(self, bgr):
        """Unit-length features [rows, cols, 384] for a BGR image of any size."""
        interp = cv2.INTER_AREA if bgr.shape[0] > self.height else cv2.INTER_CUBIC
        rgb = cv2.cvtColor(cv2.resize(bgr, (self.width, self.height), interpolation=interp),
                           cv2.COLOR_BGR2RGB)
        self.net.set_tensor(self.inp["index"], rgb[None].astype(np.float32) / 255.0)
        self.net.invoke()
        feat = self.net.get_tensor(self.out["index"])[0].astype(np.float32)
        feat /= np.linalg.norm(feat, axis=1, keepdims=True) + 1e-9
        return feat.reshape(self.rows, self.cols, -1)
