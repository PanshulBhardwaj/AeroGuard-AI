"""Edge inference: TFLite runtime wrapper and a raw-sensor -> RUL predictor.

The runtime is chosen at import time: ai-edge-litert, then tflite-runtime (small installs,
e.g. Raspberry Pi), then the TensorFlow Lite interpreter bundled with TensorFlow (Windows dev).
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.preprocessing import Preprocessor, make_windows


def load_interpreter_class():
    try:
        from ai_edge_litert.interpreter import Interpreter
        return Interpreter, "ai-edge-litert"
    except ImportError:
        pass
    try:
        from tflite_runtime.interpreter import Interpreter
        return Interpreter, "tflite-runtime"
    except ImportError:
        pass
    import tensorflow as tf
    return tf.lite.Interpreter, "tensorflow-lite"


class TFLiteRegressor:
    """Runs a single-input, single-output TFLite regression model (FP32 or full-INT8 I/O)."""

    def __init__(self, model_path: str | Path, num_threads: int = 1):
        cls, self.runtime = load_interpreter_class()
        self.model_path = str(model_path)
        self.interp = cls(model_path=self.model_path, num_threads=num_threads)
        self.interp.allocate_tensors()
        i, o = self.interp.get_input_details()[0], self.interp.get_output_details()[0]
        self._in, self._out = i["index"], o["index"]
        self.input_shape = tuple(i["shape"])
        self.in_dtype, self.out_dtype = i["dtype"], o["dtype"]
        self.in_scale, self.in_zero = i["quantization"]
        self.out_scale, self.out_zero = o["quantization"]

    def _prep(self, window: np.ndarray) -> np.ndarray:
        x = np.asarray(window, dtype=np.float32).reshape(self.input_shape)
        if self.in_dtype == np.int8:
            return np.clip(np.round(x / self.in_scale + self.in_zero), -128, 127).astype(np.int8)
        return x

    def predict_one(self, window: np.ndarray) -> float:
        """One (window, n_features) array -> RUL in cycles (raw, not clipped)."""
        self.interp.set_tensor(self._in, self._prep(window))
        self.interp.invoke()
        y = self.interp.get_tensor(self._out).ravel()[0]
        if self.out_dtype == np.int8:
            y = (float(y) - self.out_zero) * self.out_scale
        return float(y)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.array([self.predict_one(w) for w in X], dtype=np.float32)


class EdgePredictor:
    """Raw engine telemetry -> RUL, using the SAME saved Preprocessor as training."""

    def __init__(self, model_path: str | Path, preprocessor_path: str | Path, window: int,
                 num_threads: int = 1):
        self.pre = Preprocessor.load(preprocessor_path)
        self.window = window
        self.regressor = TFLiteRegressor(model_path, num_threads)

    def window_from_raw(self, raw: pd.DataFrame) -> np.ndarray:
        scaled = self.pre.transform(raw)
        return make_windows(scaled, self.pre.feature_cols_, self.window, None, last_only=True)["X"][0]

    def predict_engine(self, raw: pd.DataFrame) -> dict:
        """`raw` = rows of ONE engine (engine_id, cycle, op settings, sensors), oldest first.
        Only the last `window` rows matter, so an edge device can keep a rolling buffer."""
        t0 = time.perf_counter()
        w = self.window_from_raw(raw)
        t1 = time.perf_counter()
        rul = self.regressor.predict_one(w)
        t2 = time.perf_counter()
        return {"rul_cycles": max(rul, 0.0), "rul_raw": rul, "cycle": int(raw["cycle"].iloc[-1]),
                "preprocess_ms": (t1 - t0) * 1e3, "inference_ms": (t2 - t1) * 1e3,
                "runtime": self.regressor.runtime}
