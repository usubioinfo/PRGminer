#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2025-2026 Naveen Duhan <naveen.duhan@usu.edu>
# SPDX-License-Identifier: GPL-3.0-or-later
#SBATCH --job-name=prgminer-web
#SBATCH --partition=mahaguru
#SBATCH --nodelist=chela-g01
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=12:00:00

set -euo pipefail
umask 077

app_dir="${PRGMINER_APP_DIR:-$HOME/naveen_tools/PRGminer}"
launcher="$app_dir/prgminer.sl"
if [[ ! -f "$launcher" ]]; then
  echo "The maintained PRGminer launcher is missing: $launcher" >&2
  echo "Set PRGMINER_APP_DIR to the deployed standalone repository." >&2
  exit 69
fi

export PRGMINER_APP_DIR="$app_dir"
export PRGMINER_MODULE="${PRGMINER_MODULE:-dl-gpu}"
export TF_FORCE_GPU_ALLOW_GROWTH=true
export TF_CPP_MIN_LOG_LEVEL=3

exec bash "$launcher" "$@"
