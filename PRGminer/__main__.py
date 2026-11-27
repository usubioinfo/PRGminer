#!/usr/bin/env python3
"""
PRGminer: Deep Learning-Based Plant Resistance Gene Prediction Tool

Two-phase Dipeptide Composition (DPC, 400-D) convolutional pipeline:
  - Phase1: Binary R-gene vs. Non-R-gene screening
  - Phase2: 8-class architectural classification (CNL, KIN, LYK, LECRK, RLK, RLP, TIR, TNL)

Bundled with SHA-256-verified Keras 3 (.keras) and LiteRT / TensorFlow Lite (.tflite) weights.
"""

from __future__ import annotations

import logging
import os
import shutil
import sys
import time
import warnings
from pathlib import Path
from typing import Dict, Optional, Tuple, Union

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

for _noisy_logger in ("tensorflow", "tensorboard", "h5py", "numexpr", "absl"):
    logging.getLogger(_noisy_logger).setLevel(logging.ERROR)

import numpy as np
import pandas as pd

np.seterr(all="ignore")

from PRGminer import __version__, utils
from PRGminer.model import PRGPredictor
from PRGminer.model_store import model_status


class PRGminerError(Exception):
    """Custom exception for PRGminer-related errors."""


def validate_inputs(fasta_file: Union[str, Path], output_dir: Union[str, Path], level: str) -> None:
    fasta_file = Path(fasta_file)
    output_dir = Path(output_dir)

    if not fasta_file.exists():
        raise PRGminerError(f"Input FASTA file not found: {fasta_file}")
    if not fasta_file.is_file():
        raise PRGminerError(f"Input FASTA path is not a file: {fasta_file}")

    valid_levels = ["Phase1", "Phase2"]
    if level not in valid_levels:
        raise PRGminerError(f"Invalid prediction level. Must be one of: {', '.join(valid_levels)}")

    if output_dir.exists() and not output_dir.is_dir():
        raise PRGminerError(f"Output path exists but is not a directory: {output_dir}")


def DNN(
    fasta_file: Union[str, Path],
    output_dir: Union[str, Path],
    level: str,
    backend: str = "auto",
) -> Tuple[Optional[pd.DataFrame], str]:
    logger = logging.getLogger("PRGminer")

    try:
        fasta_file = Path(fasta_file)
        output_dir = Path(output_dir)
        validate_inputs(fasta_file, output_dir, level)

        predictor = PRGPredictor(prediction_level=level, backend=backend)
        logger.info(f"Initialized {level} predictor (backend={predictor.backend})")

        logger.info("Extracting 400-D DPC features from sequences")
        preprocessed_data = utils.preprocess(
            file=str(fasta_file),
            feat="DPC",
            class_label=[0],
            size=400,
        )
        if not isinstance(preprocessed_data, dict) or "Samples" not in preprocessed_data:
            raise PRGminerError("Failed to preprocess sequences")

        samples = np.asarray(preprocessed_data["Samples"], dtype=np.float32)
        seq_ids = preprocessed_data["SeqID"]
        logger.info(f"Successfully preprocessed {len(seq_ids)} sequences")

        reshaped_samples = samples.reshape(samples.shape[0], 1, samples.shape[1], 1)
        predictions = np.asarray(predictor.model.predict(reshaped_samples, verbose=0), dtype=np.float32)
        logger.info("Model predictions completed successfully")

        if level == "Phase1":
            class_names = ["Rgene", "Non-Rgene"]
            results = []
            for seq_id, prob in zip(seq_ids, predictions):
                rgene_prob = float(prob[0])
                non_rgene_prob = float(prob[1])
                rgene_pct = round(rgene_prob * 100.0, 4)
                non_rgene_pct = round(non_rgene_prob * 100.0, 4)
                results.append(
                    {
                        "SampleID": seq_id,
                        "Prediction": class_names[0] if rgene_prob >= predictor.threshold else class_names[1],
                        "Non-Rgene": f"{non_rgene_pct:.4f}",
                        "Rgene": f"{rgene_pct:.4f}",
                    }
                )
        else:
            class_names = ["CNL", "KIN", "LYK", "LECRK", "RLK", "RLP", "TIR", "TNL"]
            results = []
            for seq_id, probs in zip(seq_ids, predictions):
                probs_pct = [round(float(p) * 100.0, 4) for p in probs]
                row = {
                    "SampleID": seq_id,
                    "Prediction": class_names[int(np.argmax(probs))],
                }
                for name, prob_val in zip(class_names, probs_pct):
                    row[name] = f"{prob_val:.4f}"
                results.append(row)

        df_results = pd.DataFrame(results)
        intermediate_dir = output_dir / "intermediate_files"
        intermediate_dir.mkdir(exist_ok=True)
        output_file = intermediate_dir / f"{level}_predictions.tsv"
        df_results.to_csv(output_file, sep="\t", index=False)
        logger.info(f"Detailed results saved to {output_file}")
        return df_results, ""

    except Exception as exc:
        logger.error(f"DNN prediction failed: {exc}")
        raise PRGminerError(f"Prediction failed: {exc}") from exc


def create_summary_report(results: pd.DataFrame, output_dir: Path, level: str, append: bool = False) -> None:
    logger = logging.getLogger("PRGminer")
    try:
        class_counts = results["Prediction"].value_counts().sort_index()
        summary_lines = []
        if not append:
            summary_lines.extend(["PRGminer Prediction Summary", "========================\n"])
        summary_lines.extend(
            [
                f"Prediction Level: {level}",
                f"Total sequences analyzed: {len(results)}",
                "\nClass Distribution:",
                "-------------------",
            ]
        )
        for class_name, count in class_counts.items():
            percentage = (count / len(results)) * 100.0
            summary_lines.append(f"{class_name}: {count} sequences ({percentage:.2f}%)")
        if level == "Phase1" and "Rgene" not in class_counts:
            summary_lines.append("\nNo R-genes identified in Phase1, skipping Phase2")
        summary_lines.append("\n" + "=" * 50 + "\n")

        summary_file = output_dir / "prediction_summary.txt"
        mode = "a" if append else "w"
        with open(summary_file, mode, encoding="utf-8") as handle:
            handle.write("\n".join(summary_lines))
        logger.info(f"Summary report {'updated' if append else 'saved'} to: {summary_file}")
    except Exception as exc:
        logger.error(f"Failed to create summary report: {exc}")


def extract_sequences(fasta_file: Path, seq_ids: list) -> Dict[str, str]:
    from Bio import SeqIO

    wanted = set(seq_ids)
    sequences = {}
    for record in SeqIO.parse(str(fasta_file), "fasta"):
        if record.id in wanted:
            sequences[record.id] = str(record.seq)
    return sequences


def cleanup_output_directory(output_dir: Path) -> None:
    if not output_dir.exists():
        raise PRGminerError(f"Output directory does not exist: {output_dir}")
    if not output_dir.is_dir():
        raise PRGminerError(f"Output path exists but is not a directory: {output_dir}")
    try:
        shutil.rmtree(output_dir)
    except Exception as exc:
        raise PRGminerError(f"Failed to remove previous output directory: {exc}") from exc


def _print_models_status() -> int:
    rows = model_status(verify_hash=True)
    all_ok = True
    print(f"PRGminer v{__version__} Bundled Model Checksums:")
    for row in rows:
        status_str = "OK" if row["valid"] else "INVALID/MISSING"
        if not row["valid"]:
            all_ok = False
        mb = row["bytes"] / (1024 * 1024)
        print(f"  [{status_str}] {row['filename']:<26} {mb:6.2f} MiB  ({row['path']})")
    return 0 if all_ok else 1


def main() -> int:
    parser = utils.argument_parser(version=__version__)
    options = parser.parse_args()

    if getattr(options, "models_status", False):
        return _print_models_status()

    if not options.fasta_file:
        parser.error("the following arguments are required: -i/--fasta_file")

    try:
        fasta_file = Path(options.fasta_file)
        output_dir = Path(options.output_dir)
        output = options.output_file
        level = options.level
        backend = options.backend

        try:
            validate_inputs(fasta_file, output_dir, level)
        except PRGminerError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1

        logger = logging.getLogger("PRGminer")
        logger.handlers.clear()
        logger.setLevel(logging.INFO)
        logger.propagate = False

        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setFormatter(logging.Formatter("%(asctime)s - %(levelname)s - %(message)s"))
        logger.addHandler(console_handler)

        if output_dir.exists() and output_dir.is_dir():
            logger.warning(f"Previous output directory '{output_dir}' exists and will be removed")
            cleanup_output_directory(output_dir)

        output_dir.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(output_dir / "PRGminer.log")
        file_handler.setFormatter(logging.Formatter("%(asctime)s - %(levelname)s - %(message)s"))
        file_handler.setLevel(logging.INFO)
        logger.addHandler(file_handler)

        logger.info(f"Starting PRGminer v{__version__}")
        logger.info(f"Input file: {fasta_file}")
        logger.info(f"Output directory: {output_dir}")
        logger.info(f"Prediction level: {level} | Backend: {backend}")

        start = time.time()
        intermediate_dir = output_dir / "intermediate_files"
        intermediate_dir.mkdir(parents=True, exist_ok=True)

        phase1_results, message = DNN(fasta_file, output_dir, "Phase1", backend=backend)
        phase1_file = intermediate_dir / "Phase1_predictions.tsv"
        phase1_results.to_csv(phase1_file, sep="\t", index=False)
        create_summary_report(phase1_results, output_dir, "Phase1", append=False)

        if level == "Phase2":
            r_genes = phase1_results[phase1_results["Prediction"] == "Rgene"]
            if len(r_genes) == 0:
                logger.warning("No R-genes identified in Phase1, skipping Phase2")
                results = phase1_results
            else:
                logger.info(f"Identified {len(r_genes)} R-genes for Phase2 analysis")
                r_gene_ids = r_genes["SampleID"].tolist()
                r_gene_sequences = extract_sequences(fasta_file, r_gene_ids)

                phase2_fasta = intermediate_dir / "phase2_input.fasta"
                with open(phase2_fasta, "w", encoding="utf-8") as handle:
                    for seq_id, sequence in r_gene_sequences.items():
                        handle.write(f">{seq_id}\n{sequence}\n")

                results, message = DNN(phase2_fasta, output_dir, "Phase2", backend=backend)
                create_summary_report(results, output_dir, "Phase2", append=True)
        else:
            results = phase1_results

        output_file = output_dir / output
        if not message:
            results.to_csv(output_file, sep="\t", index=False)
            logger.info(f"Final results saved to: {output_file}")
        else:
            (intermediate_dir / "error_message.txt").write_text(message, encoding="utf-8")

        end = time.time()
        logger.info(f"Total execution time: {end - start:.2f} seconds")
        logger.info("PRGminer completed successfully")
        return 0

    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
