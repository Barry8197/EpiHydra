# EpiHydra

**Robust multi-clock epigenetic age estimation via foundation model adaptation**

[![Paper](https://img.shields.io/badge/paper-in%20preparation-lightgrey)](#citation)
[![Data DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24833972.svg)](https://doi.org/10.5281/zenodo.24833972)
[![Python](https://img.shields.io/badge/python-3.11-blue)](#installation)

EpiHydra estimates multiple epigenetic clocks from a single shared deep-learning
backbone. It adapts the [MethylGPT](https://github.com/albert-ying/MethylGPT)
methylation foundation model for ageing using low-rank adaptation (LoRA), then
trains one lightweight attention head per clock. Missing CpGs are **masked rather
than imputed**, so every clock is computed from the same representation with the
same handling of missing data.

This repository contains the code to train and evaluate EpiHydra and to
reproduce the analyses and figures of the accompanying paper.

![EpiHydra overview](docs/Fig1_EpiHydra.png)

<sub>**a**, Existing epigenetic clocks are linear models on clock-specific CpG sets:
every CpG is required and missing values must be imputed. **b**, EpiHydra passes
the β-values of 49,156 CpGs to the pretrained MethylGPT transformer encoder,
adapted with LoRA, with missing CpGs masked rather than imputed; the resulting CpG
embeddings feed clock-specific heads (attention pooling + MLP). **c**, Two-stage
training: LoRA and a chronological-age head first (Stage 1), then one new head per
clock with the encoder and LoRA frozen (Stage 2). **d**, Missingness benchmark:
CpGs removed at random or highest-variance first.</sub>

---

## Contents

- [Overview](#overview)
- [Repository structure](#repository-structure)
- [Installation](#installation)
- [Data and model weights](#data-and-model-weights)
- [Quick start](#quick-start)
- [Training](#training)
- [Reproducing the paper](#reproducing-the-paper)
- [Citation](#citation)
- [License](#license)
- [Contact](#contact)
- [Acknowledgements](#acknowledgements)

---

## Overview

More than 50 epigenetic ageing clocks have been published, each derived from a
different set of CpGs, and every one of them needs all of its CpGs present. When
some are missing, each clock is affected differently, so clocks can disagree for
technical rather than biological reasons.

EpiHydra addresses this with:

- **One model, many clocks.** A frozen, ageing-adapted MethylGPT backbone feeds
  one attention head per clock (chronological age, Horvath, Hannum and PhenoAge in
  the paper). A single forward pass returns every clock, and new clocks are added
  by training a new head only.
- **Robustness to missing CpGs.** Missing CpGs are masked, not imputed. Under
  random missingness, EpiHydra degrades more slowly than the original linear
  clocks and their principal-component (PC) versions.
- **No preprocessing beyond β-values.** The model takes CpG β-values for the
  49,156 MethylGPT CpG sites. Missing sites are masked by the data loader.

### Training in two stages

| Stage | Trained | Frozen | Target |
|---|---|---|---|
| **1 · Adapt to ageing** | Attention head (warm-up), then LoRA adapters + head | MethylGPT backbone | Chronological age |
| **2 · Learn clocks** | One new attention head per clock | Backbone + LoRA | Each clock's output on complete data |

Full hyperparameters are given in Supplementary Table 3 of the paper.

---

## Repository structure

```
EpiHydra/
├── epihydra/      # Model, data loading and training code (AgePredictor, MultiClockPredictor, data loaders)
├── evaluation/    # eval_utils.py: model loading, inference, metrics, missingness tests and all figures
├── clocks/        # Reference implementations of the original linear clocks (Horvath, Hannum, PhenoAge)
├── scripts/       # Training and batch-evaluation scripts
├── notebooks/     # Data processing, evaluation and figure notebooks
└── pyproject.toml
```

---

## Installation

EpiHydra was developed with Python 3.11 and PyTorch on a CUDA GPU. Inference runs
in fp16; FlashAttention is used by the MethylGPT backbone where available.

```bash
git clone https://github.com/Barry8197/EpiHydra.git
cd EpiHydra

conda create -n epihydra python=3.11
conda activate epihydra

# 1. PyTorch 2.2: pick the build for your CUDA version from https://pytorch.org
#    (the paper used torch 2.2.2 with CUDA 12.1)
pip install torch==2.2.2 --index-url https://download.pytorch.org/whl/cu121

# 2. EpiHydra and its dependencies (pinned versions in pyproject.toml / requirements.txt)
pip install -e .

# Optional: PC-clock comparisons (pyaging)
pip install -e ".[pcclocks]"
```

To recreate the exact environment used for the paper, use the `environment.yml`
from the [Zenodo record](https://doi.org/10.5281/zenodo.24833972):
`conda env create -f environment.yml`.

---

## Data and model weights

Trained weights and processed data are archived on Zenodo:
**[10.5281/zenodo.24833972](https://doi.org/10.5281/zenodo.24833972)**.
The code of each release is archived separately via Zenodo's GitHub integration.

| Zenodo file | Contents |
|---|---|
| `epihydra_model.zip` | Trained EpiHydra model (unzips to `epihydra_model/`) |
| `combined_train.h5` | Training data (7 GEO cohorts; split 70/15/15 into train/validation/test during training) |
| `combined_test.h5` | Independent test set: GSE84727 (450K) and GSE179325 (EPIC v1), 1,239 samples |
| `GSE213478.h5` | Multi-tissue EPIC dataset (9 tissues) for the tissue analysis |
| `GSE67751.h5` | Public HIV dataset to run the clinical-application workflow in place of the SHCS cohort |
| `cpg_list.csv` | The 49,156 CpGs used as model input |
| `environment.yml`, `requirements.txt` | Software environment used for the paper |

```bash
# Download from the Zenodo record, then:
unzip epihydra_model.zip
```

### EpiHydra model weights

`epihydra_model.zip` unpacks to one folder, passed to the code as `epihydra_path`:

```
epihydra_model/
├── model_weights.pt       # LoRA adapters + chronological-age head
├── horvath_weights.pt     # one file per clock head
├── hannum_weights.pt
├── phenoage_weights.pt
├── scaler.pkl             # label scaler for chronological age
└── head_scalers.pkl       # label scalers for the clock heads
```

### MethylGPT backbone

EpiHydra is built on the **medium** MethylGPT checkpoint. Download it from the
[MethylGPT repository](https://github.com/albert-ying/MethylGPT) and place it in
one folder:

```
methylgpt/medium/
├── <checkpoint>.pt   # the single MethylGPT checkpoint file
├── vocab.json
└── args.json
```

MethylGPT is distributed by its authors under its own licence; please cite their
work (see [Citation](#citation)).

### Methylation data (HDF5)

Each `.h5` file holds a CpG × sample `cpg` table (β-values, missing = NaN) and a
sample `meta` table (sample `ID`, `age` and dataset-specific columns such as
`tissue`):

```python
import pandas as pd

with pd.HDFStore("combined_test.h5", mode="r") as store:
    data = {"CpG": store["cpg"], "meta": store["meta"]}   # the format the data loaders expect
```

The raw data are available from the Gene Expression Omnibus under the accessions
listed in Supplementary Table 2 of the paper.

**Swiss HIV Cohort Study (SHCS).** Individual participant data from the SHCS are
not publicly available. They can be made available to investigators upon approval
by the SHCS and subsequent request to the corresponding author.

---

## Quick start

Predict all clocks for a set of samples with a trained model:

```python
import json
from pathlib import Path

import pandas as pd
import torch

from epihydra import VocabWrapper, build_multiclock_dataloaders
from evaluation import eval_utils as eu

MODEL_PATH    = Path("methylgpt/medium")   # MethylGPT checkpoint, vocab.json, args.json
EPIHYDRA_PATH = Path("epihydra_model")     # EpiHydra release folder
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Data: {"CpG": CpG × sample β-values, "meta": sample table with an 'ID' column}
with pd.HDFStore("combined_test.h5", mode="r") as store:
    data = {"CpG": store["cpg"], "meta": store["meta"]}

pretrain_config = json.loads((MODEL_PATH / "args.json").read_text())
vocab = VocabWrapper(MODEL_PATH / "vocab.json", pretrain_config["n_hvg"])

clock_names = eu.resolve_clocks(None, EPIHYDRA_PATH)   # ['age', 'hannum_age', 'horvath_age', 'phenoage_age']
scalers     = eu.load_scalers(EPIHYDRA_PATH, load_chron_age=True)

dataloader = build_multiclock_dataloaders(
    data=data, vocab=vocab, clock_names=clock_names, batch_size=32,
    scalers=scalers, mask_ratio=0,
    train_ratio=None, valid_ratio=None, test_ratio=None,
)
model = eu.build_multiclock_model(MODEL_PATH, vocab, pretrain_config, device,
                                  epihydra_path=EPIHYDRA_PATH, clock_names=clock_names)

predictions = eu.predict_multiclock(model, eu.ordered_loader(dataloader["loader"]),
                                    dataloader["scalers"], device, clock_names)
# One row per sample: '<clock>_pred' (EpiHydra) and '<clock>_true' (label, if present)
```

To test robustness to missing data, pass `mask_frac` (random per-sample masking)
or `remove_ids` (the same CpGs removed from every sample) to `predict_multiclock`,
or use `eu.evaluate_missing_fraction` / `eu.evaluate_systematic_removal`.

---

## Training

Training follows the two stages above:

1. **Stage 1:** train the attention head on the frozen MethylGPT backbone, then add
   LoRA adapters and fine-tune adapters and head jointly on chronological age.
2. **Stage 2:** freeze backbone and LoRA, and train one attention head per clock
   on that clock's output computed from complete data.

The training scripts are in `scripts/`. A minimal, single-epoch example of the
training loop is in `notebooks/` (`01_train_one_epoch.ipynb`).

---

## Reproducing the paper

The notebooks in `notebooks/` reproduce the analyses and figures. Paths at the top
of each notebook point to the data and model folders and need to be set for your
system.

| Notebook | Analysis |
|---|---|
| `03_data_preparation.ipynb` | Aligns all datasets to the MethylGPT CpG set; dataset and tissue PCAs (Supplementary Figs 1–2) |
| `04_convert_to_h5df.ipynb` | Converts the processed datasets to the HDF5 release format |
| `07_ComparativeAnalysis.ipynb` | EpiHydra vs linear and PC clocks under random and systematic missingness (Fig. 3) |
| `08_ComparativeChronAgeModel.ipynb` | EpiHydra vs the linear Horvath clock, scored against chronological age |
| `10_Tissue_Comparison.ipynb` | Generalisation across nine tissues (Fig. 5) |

All plotting and evaluation functions used by the notebooks are in
`evaluation/eval_utils.py`.

---

## Citation

If you use EpiHydra, please cite:

```bibtex
@article{ryan_epihydra,
  title   = {EpiHydra: Robust Multi-Clock Epigenetic Age Estimation via Foundation Model Adaptation},
  author  = {Ryan, Barry and Tarr, Philip E. and Fellay, Jacques},
  journal = {In preparation},
  year    = {2026}
}
```

Please also cite MethylGPT, on which EpiHydra is built:

> Ying K, *et al.* MethylGPT: a foundation model for the DNA methylome. *bioRxiv* (2024).

---

## License

The EpiHydra code is released under the license in [`LICENSE`](LICENSE). The
MethylGPT backbone, the original clock coefficients and the GEO datasets remain
subject to the licences and terms of their original sources.

---

## Contact

**Barry Ryan**<br>
Scientist, Fellay Group<br>
School of Life Sciences<br>
École Polytechnique Fédérale de Lausanne (EPFL)<br>
AAB 2 19, Station 19<br>
1015 Lausanne, Switzerland

- Email: [barry.ryan@epfl.ch](mailto:barry.ryan@epfl.ch)
- Lab: https://fellay-lab.epfl.ch
- Website: [barry8197.github.io/barryryan](https://barry8197.github.io/barryryan/)

Questions and bug reports are welcome as [GitHub issues](https://github.com/Barry8197/EpiHydra/issues).

---

## Acknowledgements

We thank the participants, investigators, study nurses, laboratory personnel and
the coordination and data centre of the Swiss HIV Cohort Study (SHCS). This work
was financially supported by the SHCS (project 960). EpiHydra builds on
[MethylGPT](https://github.com/albert-ying/MethylGPT) and
[scGPT](https://github.com/bowang-lab/scGPT), and the PC-clock comparisons use
[pyaging](https://github.com/rsinghlab/pyaging).
