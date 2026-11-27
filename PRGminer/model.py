"""
Neural Network & LiteRT Prediction Module for PRGminer.

Supports both bundled Keras 3 checkpoints (.keras, running on TensorFlow, PyTorch, or JAX)
and quantized LiteRT / TensorFlow Lite flatbuffers (.tflite) without requiring Git LFS or
legacy HDF5 (.h5) optimizer archives.
"""

from __future__ import annotations

import logging
import os
import platform
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Union
from unittest.mock import Mock

import numpy as np
import pandas as pd

from PRGminer import utils
from PRGminer.model_store import get_model_artifact, model_directory
from .sequence import SequenceProcessor

pd.options.mode.chained_assignment = None

MODELS_DIR = model_directory()
PHASE1_MODEL_PATH = str(MODELS_DIR / "prgminer_phase1.keras")
PHASE2_MODEL_PATH = str(MODELS_DIR / "prgminer_phase2.keras")
PHASE1_TFLITE_PATH = str(MODELS_DIR / "prgminer_phase1.tflite")
PHASE2_TFLITE_PATH = str(MODELS_DIR / "prgminer_phase2.tflite")

logger = logging.getLogger(__name__)


class PredictionError(Exception):
    """Custom exception for prediction-related errors."""


class TFLiteModelWrapper:
    """Keras-compatible `.predict()` wrapper around a LiteRT / TensorFlow Lite interpreter."""

    def __init__(self, model_path: Union[str, Path]):
        self.model_path = str(model_path)
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"TFLite model file not found: {self.model_path}")
        interpreter_cls = _resolve_tflite_interpreter()
        self._interpreter = interpreter_cls(model_path=self.model_path)
        self._in_detail = self._interpreter.get_input_details()[0]
        self._out_detail = self._interpreter.get_output_details()[0]

    def predict(self, samples: np.ndarray, batch_size: int = 512, verbose: int = 0) -> np.ndarray:
        del verbose
        arr = np.asarray(samples, dtype=np.float32)
        if arr.ndim == 2:
            arr = arr.reshape(arr.shape[0], 1, arr.shape[1], 1)
        if arr.shape[0] == 0:
            out_dim = int(self._out_detail["shape"][-1])
            return np.empty((0, out_dim), dtype=np.float32)

        outputs = []
        in_idx = self._in_detail["index"]
        out_idx = self._out_detail["index"]
        for start in range(0, arr.shape[0], batch_size):
            chunk = np.ascontiguousarray(arr[start : start + batch_size], dtype=np.float32)
            current_shape = tuple(self._interpreter.get_input_details()[0]["shape"])
            if current_shape != chunk.shape:
                self._interpreter.resize_tensor_input(in_idx, list(chunk.shape))
                self._interpreter.allocate_tensors()
            else:
                # Ensure tensors are allocated at least once
                try:
                    self._interpreter.set_tensor(in_idx, chunk)
                except ValueError:
                    self._interpreter.allocate_tensors()
            self._interpreter.set_tensor(in_idx, chunk)
            self._interpreter.invoke()
            outputs.append(np.asarray(self._interpreter.get_tensor(out_idx), dtype=np.float32).copy())
        return np.vstack(outputs)


def _resolve_tflite_interpreter():
    """Return the first available LiteRT / TFLite Interpreter class."""
    try:
        from ai_edge_litert.interpreter import Interpreter  # type: ignore

        return Interpreter
    except ImportError:
        pass
    try:
        from tflite_runtime.interpreter import Interpreter  # type: ignore

        return Interpreter
    except ImportError:
        pass
    try:
        import tensorflow as tf

        return tf.lite.Interpreter
    except ImportError as exc:
        raise PredictionError(
            "Neither ai-edge-litert, tflite-runtime, nor tensorflow is installed for TFLite inference."
        ) from exc


def _configure_keras_environment() -> None:
    """Configure Keras 3 backend cleanly across PyTorch and TensorFlow environments."""
    if "KERAS_BACKEND" not in os.environ and "tensorflow" not in sys.modules:
        try:
            import importlib.util

            if importlib.util.find_spec("tensorflow") is None and importlib.util.find_spec("torch") is not None:
                os.environ["KERAS_BACKEND"] = "torch"
        except Exception:
            pass

    if os.environ.get("KERAS_BACKEND", "tensorflow") == "tensorflow":
        # Avoid Apple Silicon Metal plugin pooling bugs on (N, 1, 400, 1) tensors
        if platform.system() == "Darwin":
            os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
            try:
                import tensorflow as tf

                tf.config.set_visible_devices([], "GPU")
            except Exception:
                pass


def _select_backend(requested: str = "auto") -> str:
    req = (requested or "auto").strip().lower()
    if req in {"keras", "tflite"}:
        return req
    if req != "auto":
        raise ValueError(f"Invalid backend '{requested}'. Choose 'auto', 'keras', or 'tflite'.")

    try:
        _configure_keras_environment()
        import keras

        major = int(str(keras.__version__).split(".", 1)[0])
        if major >= 3:
            return "keras"
    except Exception:
        pass
    return "tflite"


def load_model_safely(model_path: Union[str, Path], backend: Optional[str] = None):
    """Load either a `.keras` model or `.tflite` flatbuffer with full error handling."""
    path_str = str(model_path)
    if not os.path.exists(path_str):
        raise PredictionError(f"Model file not found: {path_str}")

    fmt = backend
    if fmt is None or fmt == "auto":
        fmt = "tflite" if path_str.endswith(".tflite") else "keras"

    try:
        if fmt == "tflite" or path_str.endswith(".tflite"):
            return TFLiteModelWrapper(path_str)
        _configure_keras_environment()
        import keras

        return keras.saving.load_model(path_str, compile=False)
    except Exception as exc:
        raise PredictionError(f"Failed to load model from {path_str}: {exc}") from exc


def validate_input_data(df: pd.DataFrame, required_columns=None) -> None:
    if required_columns is None:
        required_columns = ["Samples", "Labels", "SeqID"]
    if not isinstance(df, pd.DataFrame):
        raise ValueError("Input must be a pandas DataFrame")
    missing_cols = [col for col in required_columns if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {', '.join(missing_cols)}")
    if df.empty:
        raise ValueError("Input DataFrame is empty")
    if df["Samples"].isna().any():
        raise ValueError("Sample data contains missing values")


def pred_Phase1(df: pd.DataFrame, outfile: str, backend: str = "auto"):
    validate_input_data(df)
    test_data = np.stack(df["Samples"].values).astype(np.float32)
    sample_ids = df["SeqID"]
    samples = test_data.reshape(test_data.shape[0], 1, test_data.shape[1], 1)

    chosen = _select_backend(backend)
    artifact, _ = get_model_artifact("Phase1", fmt=chosen)
    predictor = load_model_safely(artifact, backend=chosen)
    predictions = np.asarray(predictor.predict(samples, verbose=0), dtype=np.float32) * 100.0

    rgene_probs = [f"{x:.4f}" for x in predictions[:, 0]]
    non_rgene_probs = [f"{x:.4f}" for x in predictions[:, 1]]
    results = pd.DataFrame(
        {
            "SampleID": sample_ids,
            "Prediction": ["Rgene" if float(p) / 100.0 >= 0.5 else "Non-Rgene" for p in rgene_probs],
            "Non-Rgene": non_rgene_probs,
            "Rgene": rgene_probs,
        }
    )
    results.to_csv(outfile, sep="\t", index=False)
    rgene_ids = results[results["Prediction"] == "Rgene"]["SampleID"].tolist()
    return rgene_ids, results


def pred_Phase2(df: pd.DataFrame, outfile: str, backend: str = "auto"):
    validate_input_data(df)
    test_data = np.stack(df["Samples"].values).astype(np.float32)
    sample_ids = df["SeqID"]
    samples = test_data.reshape(test_data.shape[0], 1, test_data.shape[1], 1)

    chosen = _select_backend(backend)
    artifact, _ = get_model_artifact("Phase2", fmt=chosen)
    predictor = load_model_safely(artifact, backend=chosen)
    predictions = np.asarray(predictor.predict(samples, verbose=0), dtype=np.float32)

    class_names = ["CNL", "KIN", "LYK", "LECRK", "RLK", "RLP", "TIR", "TNL"]
    data: Dict[str, Any] = {
        "SampleID": sample_ids,
        "Prediction": [class_names[i] for i in np.argmax(predictions, axis=1)],
    }
    predictions_pct = predictions * 100.0
    for i, name in enumerate(class_names):
        data[name] = [f"{x:.4f}" for x in predictions_pct[:, i]]

    results = pd.DataFrame(data)
    results.to_csv(outfile, sep="\t", index=False)
    return results


class PRGPredictor:
    """Main class for two-phase plant R-gene prediction (.keras & .tflite)."""

    def __init__(
        self,
        prediction_level: str = "Phase1",
        backend: str = "auto",
        testing: bool = False,
    ):
        if prediction_level not in ["Phase1", "Phase2"]:
            raise ValueError("Invalid prediction level. Must be 'Phase1' or 'Phase2'")
        self.prediction_level = prediction_level
        self.backend = "keras" if testing else _select_backend(backend)
        self.threshold = 0.5
        self.max_sequence_length = 5000
        self.testing = testing
        self.version = "0.2.0"
        self.processor = SequenceProcessor()
        self.model = self._load_model()

    def _load_model(self):
        if self.testing:
            mock_model = Mock()
            if self.prediction_level == "Phase1":
                mock_model.predict.return_value = np.array([[0.8, 0.2]], dtype=np.float32)
            else:
                mock_model.predict.return_value = np.array(
                    [[0.7, 0.1, 0.05, 0.05, 0.025, 0.025, 0.025, 0.025]],
                    dtype=np.float32,
                )
            return mock_model

        artifact, _ = get_model_artifact(self.prediction_level, fmt=self.backend)
        return load_model_safely(artifact, backend=self.backend)

    def predict(self, sequences: Union[Dict[str, str], str]):
        if not isinstance(sequences, (dict, str)):
            raise TypeError("Input must be a sequence dictionary or string")
        if isinstance(sequences, dict) and not sequences:
            raise ValueError("Input sequence dictionary is empty")

        seq_map = {"query": sequences} if isinstance(sequences, str) else sequences
        for seq_id, seq in seq_map.items():
            if len(seq) > self.max_sequence_length:
                raise ValueError(
                    f"Sequence {seq_id} length {len(seq)} exceeds maximum allowed length of {self.max_sequence_length}"
                )

        results = {}
        for seq_id, sequence in seq_map.items():
            dpc_vec = np.asarray(utils.DPC(sequence), dtype=np.float32).reshape(1, 1, 400, 1)
            pred = np.asarray(self.model.predict(dpc_vec, verbose=0), dtype=np.float32)
            if self.prediction_level == "Phase1":
                class_names = ["Rgene", "Non-Rgene"]
                rgene_prob = float(pred[0][0])
                non_rgene_prob = float(pred[0][1])
                probs = [rgene_prob, non_rgene_prob]
                predicted_class = class_names[0] if rgene_prob >= self.threshold else class_names[1]
            else:
                class_names = ["CNL", "KIN", "LYK", "LECRK", "RLK", "RLP", "TIR", "TNL"]
                probs = [float(p) for p in pred[0]]
                predicted_class = class_names[int(np.argmax(pred[0]))]

            results[seq_id] = {
                "predicted_class": predicted_class,
                "probabilities": dict(zip(class_names, probs)),
            }
        return results
