# SPDX-FileCopyrightText: 2025-2026 Naveen Duhan <naveen.duhan@usu.edu>
# SPDX-License-Identifier: GPL-3.0-or-later
"""Discovery and SHA-256 checksum verification for bundled PRGminer ``.keras`` and ``.tflite`` models."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any


def model_directory() -> Path:
    """Resolve the directory holding bundled ``.keras``, ``.tflite``, and ``model_manifest.json``."""
    override = os.environ.get("PRGMINER_MODEL_DIR")
    if override:
        candidate = Path(override).expanduser().resolve()
        if candidate.is_dir():
            return candidate
    return Path(__file__).resolve().parent / "models"


def load_manifest() -> dict[str, Any]:
    """Load and parse the bundled ``model_manifest.json`` specification."""
    manifest_path = model_directory() / "model_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Bundled PRGminer model manifest not found: {manifest_path}")
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def is_valid_artifact(
    path: Path,
    expected_bytes: int,
    expected_sha256: str,
    verify_hash: bool = True,
) -> bool:
    """Verify file existence, exact byte count, and optional SHA-256 digest."""
    if not path.is_file() or path.stat().st_size != expected_bytes:
        return False
    return not (verify_hash and _sha256(path) != expected_sha256)


def get_model_artifact(
    phase: str,
    fmt: str = "keras",
    verify_hash: bool = False,
) -> tuple[Path, dict[str, Any]]:
    """Resolve ``(artifact_path, metadata)`` for ``phase`` (``Phase1`` or ``Phase2``) and ``fmt``."""
    phase_key = phase.strip().lower()
    if phase_key not in {"phase1", "phase2"}:
        raise ValueError(f"Unsupported PRGminer phase '{phase}'; expected 'Phase1' or 'Phase2'.")
    if fmt not in {"keras", "tflite"}:
        raise ValueError(f"Unsupported model format '{fmt}'; expected 'keras' or 'tflite'.")

    manifest = load_manifest()
    meta = manifest["models"][phase_key]
    filename = meta[f"{fmt}_filename"]
    expected_bytes = int(meta[f"{fmt}_bytes"])
    expected_sha = str(meta[f"{fmt}_sha256"])

    artifact = model_directory() / filename
    if not is_valid_artifact(artifact, expected_bytes, expected_sha, verify_hash=verify_hash):
        raise FileNotFoundError(
            f"Bundled {fmt} model missing or corrupted for {phase}: {artifact}"
        )
    return artifact, meta


def model_status(verify_hash: bool = True) -> list[dict[str, Any]]:
    """Inspect presence and SHA-256 integrity of all bundled ``.keras`` and ``.tflite`` models."""
    manifest = load_manifest()
    directory = model_directory()
    rows: list[dict[str, Any]] = []
    for phase_key, meta in manifest["models"].items():
        for fmt in ("keras", "tflite"):
            path = directory / meta[f"{fmt}_filename"]
            expected_bytes = int(meta[f"{fmt}_bytes"])
            expected_sha = str(meta[f"{fmt}_sha256"])
            ok = is_valid_artifact(path, expected_bytes, expected_sha, verify_hash=verify_hash)
            rows.append(
                {
                    "phase": phase_key,
                    "format": fmt,
                    "filename": meta[f"{fmt}_filename"],
                    "path": str(path),
                    "bytes": path.stat().st_size if path.is_file() else 0,
                    "expected_bytes": expected_bytes,
                    "valid": ok,
                }
            )
    return rows
