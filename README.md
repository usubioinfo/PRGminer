# PRGminer

[![Version](https://img.shields.io/badge/version-0.2.0-0f2744.svg)](https://github.com/usubioinfo/PRGminer)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-d93829.svg)](https://www.python.org/downloads/)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-0f2744.svg)](https://www.gnu.org/licenses/gpl-3.0)
[![DOI](https://img.shields.io/badge/DOI-10.3389%2Ffpls.2025.1411525-d93829.svg)](https://doi.org/10.3389/fpls.2025.1411525)

**PRGminer** is an alignment-free, two-phase deep convolutional neural network (CNN) package for proteome-scale identification and family classification of plant disease resistance proteins (**R-genes**) from 400-dimensional Dipeptide Composition (**DPC**) representations.

All Phase I and Phase II release checkpoints are bundled directly inside `PRGminer/models/` in both **Keras 3 (`.keras`)** and **LiteRT / TensorFlow Lite (`.tflite`)** formats and verified via SHA-256 checksums (`model_manifest.json`) — **no Git LFS or separate model download step is required**.

- **Web Portal:** [https://kaabil.net/prgminer](https://kaabil.net/prgminer)
- **Standalone Repository:** [https://github.com/usubioinfo/PRGminer](https://github.com/usubioinfo/PRGminer)
- **Web Gateway Repository:** [https://github.com/usubioinfo/prgminer_web](https://github.com/usubioinfo/prgminer_web)

---

## Two-Phase Classification Architecture

1. **Phase I — R-Gene Screening (`Phase1`)**  
   Discriminates plant resistance proteins (`Rgene`) from background proteome sequences (`Non-Rgene`) with **98.75% 5-fold CV accuracy** (**MCC = 0.98**) and **95.72% independent test accuracy** (**MCC = 0.91**).
2. **Phase II — Eight-Class Architectural Assignment (`Phase2`)**  
   Routes Phase I positive R-genes into eight canonical plant immune receptor classes (**97.55% 5-fold CV accuracy**, **MCC = 0.93**; **97.21% independent test accuracy**, **MCC = 0.92**):
   - **CNL** — Coiled-coil–NB-ARC–LRR intracellular receptor
   - **TNL** — TIR–NB-ARC–LRR intracellular receptor
   - **RLK** — Extracellular LRR receptor-like kinase (`eLRR-TM-Kinase`)
   - **RLP** — Extracellular LRR receptor-like protein (`eLRR-TM`)
   - **LECRK** — Lectin receptor-like kinase (`LECM-TM-Kinase`)
   - **LYK** — Lysin-motif receptor kinase (`LYSM-TM-Kinase`)
   - **TIR** — Truncated Toll/interleukin-1 receptor signaling protein
   - **KIN** — Intracellular resistance-associated protein kinase

---

## Installation

### Install with `uv` (Recommended)

```bash
git clone https://github.com/usubioinfo/PRGminer.git
cd PRGminer
uv sync --python 3.11
uv run prgminer --models-status
```

### Install with `pip`

```bash
pip install .
prgminer --models-status
```

### Install with Conda / Mamba

```bash
conda env create -f environment.yml
conda activate PRGminer
PRGminer --models-status
```

---

## Command-Line Usage

```bash
# Phase I + Phase II cascade using Keras 3 (.keras, default)
prgminer -i PRGminer/example/example.fasta -od results_phase2 -l Phase2

# Fast CPU inference using quantized LiteRT / TFLite (.tflite)
prgminer -i PRGminer/example/example.fasta -od results_tflite -l Phase2 -b tflite

# Phase I binary R-gene screening only
prgminer -i PRGminer/example/example.fasta -od results_phase1 -l Phase1
```

### CLI Options

| Argument | Default | Description |
| :--- | :--- | :--- |
| `-i`, `--fasta_file` | *(required)* | Input protein FASTA file |
| `-od`, `--output_dir` | `PRGminer_results` | Output directory for TSV tables & summary logs |
| `-o`, `--output_file` | `PRGminer_results.txt` | Primary output table filename inside `-od` |
| `-l`, `--level` | `Phase2` | Prediction depth: `Phase1` (binary) or `Phase2` (binary + 8 classes) |
| `-b`, `--backend` | `auto` | Inference engine: `auto`, `keras` (`.keras`), or `tflite` (`.tflite`) |
| `--models-status` | — | Verify SHA-256 checksums of all bundled `.keras` & `.tflite` weights |
| `-v`, `--version` | — | Show installed PRGminer version |

### Output Files

- `PRGminer_results.txt` — Final tab-delimited prediction table for the selected phase
- `intermediate_files/Phase1_predictions.tsv` — Per-sequence `Non-Rgene` and `Rgene` probabilities (%)
- `intermediate_files/Phase2_predictions.tsv` — Per-sequence probabilities (%) across all 8 R-gene classes (`CNL`, `KIN`, `LYK`, `LECRK`, `RLK`, `RLP`, `TIR`, `TNL`) for Phase I R-genes
- `prediction_summary.txt` — Human-readable class count & percentage summary
- `PRGminer.log` — Timestamped execution log

---

## Citation

If you use PRGminer in your research, please cite:

> Duhan, N., & Kaundal, R. (2025). PRGminer: harnessing deep learning for the prediction of resistance genes involved in plant defense mechanisms. *Frontiers in Plant Science*, 16, 1411525. https://doi.org/10.3389/fpls.2025.1411525

## License

GNU General Public License v3.0 (`GPL-3.0-or-later`). Developed at the [Kaundal Artificial Intelligence & Advanced Bioinformatics Lab (KAABiL)](https://kaabil.net), Utah State University.
