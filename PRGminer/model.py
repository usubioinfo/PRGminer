"""
LiteRT / TensorFlow Lite Prediction Module for PRGminer.

Evaluates bundled quantized `.tflite` DPC-CNN checkpoints for Phase I binary screening
and Phase II 8-class plant immune receptor classification.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Dict, Union
from unittest.mock import Mock

import numpy as np
import pandas as pd

from PRGminer import utils
from PRGminer.model_store import get_model_artifact, model_directory
from .sequence import SequenceProcessor

pd.options.mode.chained_assignment = None

MODELS_DIR = model_directory()
PHASE1_MODEL_PATH = str(MODELS_DIR / "prgminer_phase1.tflite")
PHASE2_MODEL_PATH = str(MODELS_DIR / "prgminer_phase2.tflite")

logger = logging.getLogger(__name__)


class PredictionError(Exception):
    """Custom exception for prediction-related errors."""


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
            "No LiteRT / TFLite runtime found. Install 'ai-edge-litert' or 'tensorflow'."
        ) from exc


class TFLiteModelWrapper:
    """Batch `.predict()` wrapper around a LiteRT / TensorFlow Lite interpreter."""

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
                try:
                    self._interpreter.set_tensor(in_idx, chunk)
                except ValueError:
                    self._interpreter.allocate_tensors()
            self._interpreter.set_tensor(in_idx, chunk)
            self._interpreter.invoke()
            outputs.append(np.asarray(self._interpreter.get_tensor(out_idx), dtype=np.float32).copy())
        return np.vstack(outputs)


def load_model_safely(model_path: Union[str, Path]) -> TFLiteModelWrapper:
    """Load a `.tflite` flatbuffer model with error handling."""
    path_str = str(model_path)
    if not os.path.exists(path_str):
        raise PredictionError(f"Model file not found: {path_str}")
    try:
        return TFLiteModelWrapper(path_str)
    except Exception as exc:
        raise PredictionError(f"Failed to load TFLite model from {path_str}: {exc}") from exc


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


def pred_Phase1(df: pd.DataFrame, outfile: str):
    validate_input_data(df)
    test_data = np.stack(df["Samples"].values).astype(np.float32)
    sample_ids = df["SeqID"]
    samples = test_data.reshape(test_data.shape[0], 1, test_data.shape[1], 1)

    artifact, _ = get_model_artifact("Phase1")
    predictor = load_model_safely(artifact)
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


def pred_Phase2(df: pd.DataFrame, outfile: str):
    validate_input_data(df)
    test_data = np.stack(df["Samples"].values).astype(np.float32)
    sample_ids = df["SeqID"]
    samples = test_data.reshape(test_data.shape[0], 1, test_data.shape[1], 1)

    artifact, _ = get_model_artifact("Phase2")
    predictor = load_model_safely(artifact)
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
    """Main class for two-phase plant R-gene prediction (.tflite)."""

    def __init__(self, prediction_level: str = "Phase1", testing: bool = False):
        if prediction_level not in ["Phase1", "Phase2"]:
            raise ValueError("Invalid prediction level. Must be 'Phase1' or 'Phase2'")
        self.prediction_level = prediction_level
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

        artifact, _ = get_model_artifact(self.prediction_level)
        return load_model_safely(artifact)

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
