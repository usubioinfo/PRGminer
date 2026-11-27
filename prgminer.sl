#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2025-2026 Naveen Duhan <naveen.duhan@usu.edu>
# SPDX-License-Identifier: GPL-3.0-or-later
#SBATCH --job-name=prgminer
#SBATCH --partition=mahaguru
#SBATCH --nodelist=chela-g01
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --output=slurm-%x-%j.out
#SBATCH --error=slurm-%x-%j.err

set -euo pipefail
umask 077

if [[ $# -lt 3 || $# -gt 4 ]]; then
  echo "Usage: $0 input.fasta Phase1|Phase2 output-directory [protein]" >&2
  exit 64
fi

input_fasta="$1"
level="$2"
output_dir="$3"
sequence_type="${4:-protein}"
app_dir="${PRGMINER_APP_DIR:-$HOME/naveen_tools/PRGminer}"

[[ -f "$input_fasta" && -s "$input_fasta" ]] || { echo "Input FASTA is missing or empty: $input_fasta" >&2; exit 66; }
[[ -f "$app_dir/PRGminer.py" ]] || { echo "PRGminer checkout is missing: $app_dir" >&2; exit 69; }
[[ "$level" =~ ^Phase[12]$ ]] || { echo "Invalid prediction level: $level" >&2; exit 64; }
[[ "$sequence_type" == "protein" ]] || { echo "PRGminer currently supports protein FASTA inputs only (got: $sequence_type)." >&2; exit 64; }

for model_name in prgminer_phase1.keras prgminer_phase2.keras prgminer_phase1.tflite prgminer_phase2.tflite model_manifest.json; do
  model_file="$app_dir/PRGminer/models/$model_name"
  [[ -s "$model_file" ]] || { echo "Missing bundled PRGminer model artifact: $model_file" >&2; exit 69; }
done

module_name="${PRGMINER_MODULE:-dl-gpu}"
if command -v module >/dev/null 2>&1; then
  module load "$module_name" 2>/dev/null || module load ml-gpu
elif [[ -x /usr/bin/modulecmd ]]; then
  eval "$(/usr/bin/modulecmd bash load "$module_name")" 2>/dev/null || eval "$(/usr/bin/modulecmd bash load ml-gpu)"
fi

if [[ -x "$app_dir/.venv/bin/python" ]]; then
  python_bin="$app_dir/.venv/bin/python"
elif [[ -n "${PYTHON_BIN:-}" && -x "${PYTHON_BIN}" ]]; then
  python_bin="${PYTHON_BIN}"
else
  python_bin="$(command -v python3 || command -v python || true)"
fi
[[ -n "$python_bin" && -x "$python_bin" ]] || { echo "Python interpreter was not found." >&2; exit 69; }

input_fasta="$(readlink -f -- "$input_fasta")"
mkdir -p -- "$output_dir"
output_dir="$(readlink -f -- "$output_dir")"
run_dir="$output_dir/_prgminer_run"
rm -rf -- "$run_dir"

export PYTHONPATH="$app_dir${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONNOUSERSITE=1
export TF_FORCE_GPU_ALLOW_GROWTH="${TF_FORCE_GPU_ALLOW_GROWTH:-true}"
export TF_CPP_MIN_LOG_LEVEL="${TF_CPP_MIN_LOG_LEVEL:-3}"

"$python_bin" -I -c 'import Bio, numpy, pandas' || {
  echo "The runtime environment is missing required PRGminer Python dependencies." >&2
  exit 69
}

"$python_bin" "$app_dir/PRGminer.py" \
  -i "$input_fasta" \
  -od "$run_dir" \
  -o "prgminer_predictions.tsv" \
  -l "$level" \
  -b "${PRGMINER_BACKEND:-auto}"

if [[ -f "$run_dir/intermediate_files/Phase1_predictions.tsv" ]]; then
  cp -f "$run_dir/intermediate_files/Phase1_predictions.tsv" "$output_dir/Phase1_predictions.tsv"
fi
if [[ -f "$run_dir/intermediate_files/Phase2_predictions.tsv" ]]; then
  cp -f "$run_dir/intermediate_files/Phase2_predictions.tsv" "$output_dir/Phase2_predictions.tsv"
fi
if [[ -f "$run_dir/prgminer_predictions.tsv" ]]; then
  cp -f "$run_dir/prgminer_predictions.tsv" "$output_dir/prgminer_predictions.tsv"
fi
if [[ -f "$run_dir/prediction_summary.txt" ]]; then
  cp -f "$run_dir/prediction_summary.txt" "$output_dir/prediction_summary.txt"
fi
rm -rf -- "$run_dir"

prediction_file="$(find "$output_dir" -maxdepth 1 -type f -name '*.tsv' -size +0c -print -quit)"
if [[ -z "$prediction_file" ]]; then
  echo "PRGminer finished without generating a non-empty prediction TSV." >&2
  exit 70
fi

echo "PRGminer results: $output_dir"
