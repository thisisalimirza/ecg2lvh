# LVH-ECG: calibrated-voltage deep learning for report-labeled left ventricular hypertrophy

Code and trained weights for the article *Deep learning on calibrated 12-lead electrocardiogram waveforms versus conventional criteria for report-labeled left ventricular hypertrophy: internal and external validation* (Ali Mirza, B.S.; Oluwakorede Akele, MD; Juyong Lee, MD, MS, PhD).

A one-dimensional residual network reads 12-lead ECGs in calibrated millivolts and is compared, on the same ECGs, with eight conventional methods; the frozen model is then tested in two external cohorts. All data are public and are not redistributed here: the pipeline downloads them from PhysioNet.

## Main results

| Evaluation | AUC (95% CI) |
| --- | --- |
| PTB-XL test fold (patient-cluster bootstrap) | 0.953 (0.941–0.965) |
| Ningbo, external (DeLong) | 0.975 (0.970–0.979) |
| Georgia, external (DeLong) | 0.911 (0.904–0.918) |

The full set of tables and figures is in `tables/` and `figures/`; every reported number is in `results/stats_v5.json` and `results/additional_analyses.json`.

## Repository layout

| Folder | Content |
| --- | --- |
| `scripts/` | numbered pipeline (see Run order) |
| `src/` | model definition, training script, preprocessing (`dataset.py`), statistics utilities, table definitions |
| `weights/` | `SHA256SUMS`, training logs and summaries of all 8 models; the checkpoints themselves (`best_model.pt`) are GitHub Release assets |
| `results/` | summary statistics as JSON, curves and independent-verification output; no per-ECG data |
| `figures/`, `tables/` | main and supplementary figures (PNG at 300 dpi, PDF, SVG) and tables (CSV) |
| `reproduce.sh`, `reproduce_full_mac.sh` | one-command reproduction from the released weights; the Mac script also sets up Python and logs the run |
| `MODEL_CARD.md` | intended use, data, performance, calibration and limits of the model |

## Setup

Requirements: Linux or macOS, Python 3.13, about sixteen gigabytes of free disk space (about nine for the data, five for the millivolt cache, the rest for the checkpoints and Python packages). No GPU is needed.

```
git clone https://github.com/thisisalimirza/ecg2lvh.git && cd ecg2lvh
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

The pinned versions are PyTorch 2.15.0, scikit-learn 1.10.0, SciPy 1.18.1 and statsmodels 0.15.0.

## Data

No data are included. Download them from the official sources (all are open access on PhysioNet and are used under their licences):

| Dataset | Version | Source |
| --- | --- | --- |
| PTB-XL | 1.0.3 | https://physionet.org/content/ptb-xl/1.0.3/ |
| PTB-XL+ (GE 12SL features and statements) | 1.0.1 | https://physionet.org/content/ptb-xl-plus/1.0.1/ |
| ecg-arrhythmia (Chapman-Shaoxing and Ningbo) | 1.0.0 | https://physionet.org/content/ecg-arrhythmia/1.0.0/ |
| PhysioNet/Computing in Cardiology Challenge 2021, training/georgia | 1.0.3 | https://physionet.org/content/challenge-2021/1.0.3/ |

`bash scripts/00_download_data.sh` downloads all four into `data/` (`DATASETS=georgia` selects one) with parallel connections, from PhysioNet's open-data mirror on AWS where one exists (PTB-XL, PTB-XL+ and ecg-arrhythmia) and from PhysioNet otherwise; running the script again resumes a partial download. Files are taken from the folder listings rather than the RECORDS files, because the Georgia release lists some records in the RECORDS file of one folder and stores them in the next; the script then reports how many Georgia records are stored and whether any listed record is missing. Which external records are analysed is decided by `scripts/02_external_inference.py` from each record itself (sampling rate, lead order, readability, at least 1 s of signal), and the reason is written for every record. To use copies you already have, set `PTBXL_DIR`, `PTBXL_WF`, `PTBXL_PLUS_DIR`, `NINGBO_DIR` and `GEORGIA_DIR` (defaults and layout are at the top of `src/common.py`).

### How to cite the data

Each PhysioNet project asks users to cite the dataset, its original publication and the PhysioNet platform:

- **PTB-XL.** Wagner P, Strodthoff N, Bousseljot R, Samek W, Schaeffter T. PTB-XL, a large publicly available electrocardiography dataset (version 1.0.3). PhysioNet. 2022. doi:10.13026/kfzx-aw45. Wagner P, Strodthoff N, Bousseljot RD, Kreiseler D, Lunze FI, Samek W, Schaeffter T. PTB-XL, a large publicly available electrocardiography dataset. Sci Data. 2020;7:154. doi:10.1038/s41597-020-0495-6.
- **PTB-XL+.** Strodthoff N, Mehari T, Nagel C, Aston PJ, Sundar A, Graff C, Kanters JK, Haverkamp W, Dössel O, Loewe A, Bär M, Schaeffter T. PTB-XL+, a comprehensive electrocardiographic feature dataset (version 1.0.1). PhysioNet. 2023. doi:10.13026/g6h6-7g88. Strodthoff N, Mehari T, Nagel C, et al. PTB-XL+, a comprehensive electrocardiographic feature dataset. Sci Data. 2023;10:279. doi:10.1038/s41597-023-02153-8.
- **ecg-arrhythmia (Ningbo and Chapman-Shaoxing).** Zheng J, Guo G, Anderson KL, Chu H, Rakovski C. A large scale 12-lead electrocardiogram database for arrhythmia study (version 1.0.0). PhysioNet. 2022. doi:10.13026/wgex-er52. Zheng J, Chu H, Struppa D, et al. Optimal multi-stage arrhythmia classification approach. Sci Rep. 2020;10:2898. doi:10.1038/s41598-020-59821-7.
- **Challenge 2021 (Georgia).** Reyna M, Sadr N, Gu A, Perez Alday EA, Liu C, Seyedi S, Shah A, Clifford G. Will two do? Varying dimensions in electrocardiography: the PhysioNet/Computing in Cardiology Challenge 2021 (version 1.0.3). PhysioNet. 2022. doi:10.13026/34va-7q14. Reyna MA, Sadr N, Perez Alday EA, et al. Will two do? Varying dimensions in electrocardiography: the PhysioNet/Computing in Cardiology Challenge 2021. Comput Cardiol. 2021;48:1-4. doi:10.23919/CinC53138.2021.9662687. The Georgia database is described in Perez Alday EA, Gu A, Shah AJ, et al. Classification of 12-lead ECGs: the PhysioNet/Computing in Cardiology Challenge 2020. Physiol Meas. 2020;41:124003. doi:10.1088/1361-6579/abc960.
- **PhysioNet.** Pollard T, Moody BE, Lehman L, Gow B, Fernandes C, Xie C, Johnson A, Mark RG, Heldt T. PhysioNet as a global platform for biomedical research. Nature Health. 2026;1(8):792-795. doi:10.1038/s44360-026-00096-z.

## Trained weights

The eight checkpoints are attached to the GitHub Release `v1.1` (https://github.com/thisisalimirza/ecg2lvh/releases/tag/v1.1; the same files as release v1.0), one file per model, each far below the two-gigabyte asset limit. `bash scripts/00c_download_weights.sh` places them in `weights/<run>/best_model.pt` and verifies them against `weights/SHA256SUMS`. The primary model is `folds_raw_mv_s42`.

## Run order

`bash reproduce.sh` runs everything below in order; each script can also be run alone. Per-ECG prediction files are created on your machine by the prediction script and are not part of the repository.

| Script | Output |
| --- | --- |
| `scripts/00_download_data.sh` | datasets in `data/` |
| `scripts/00c_download_weights.sh` | checkpoints in `weights/` |
| `scripts/00b_build_cache.py`, `scripts/01a_predict_ptbxl.sh` | millivolt cache of PTB-XL (checked against the WFDB records); predictions of all eight checkpoints on folds 9 and 10 (CPU inference) |
| `scripts/01_ptbxl_inference.py` | reproducibility check and occlusion analysis |
| `scripts/01b_ptbxl_voltage.py` | in-house Sokolow-Lyon and Cornell voltage for the validation and test folds |
| `scripts/02_external_inference.py` ningbo, georgia, chapman | frozen-model predictions and voltages in the external cohorts |
| `scripts/03_stats.py` | all statistics, `results/stats_v5.json` |
| `scripts/03b_external_label_sensitivity.py` | external label sensitivity analysis |
| `scripts/03c_additional_analyses.py` | validation-only selection, SCP-ECG likelihood levels, patient-cluster bootstrap, one ECG per patient, external utility, decision curves, 12SL agreement (`results/additional_analyses.json`) |
| `scripts/04_figures.py`, `scripts/04b_decision_curves.py` | figures |
| `scripts/05_tables.py` | tables |
| `scripts/06_verify.py` | independent recomputation of the headline numbers (91 checks) |

Inference on CPU reproduces the stored probabilities to within 1e-6. Rerunning the scripts from the prediction step onward on your own copy of the data regenerates the contents of `results/`, `figures/` and `tables/`.

**Full reproduction on a Mac.** `bash reproduce_full_mac.sh` creates a virtual environment, installs the pinned packages, downloads the data and weights and runs `reproduce.sh` with a timestamped log (`reproduce_log.txt`). On an Apple M1 Max expect about 2 to 3 hours: roughly 1 to 2 hours of downloading (about 9 GB; depends on the connection) and about 1 hour of CPU computation. About 16 GB of free disk space is needed.

**Quick checks.** `PRED_LIMIT=200 bash scripts/01a_predict_ptbxl.sh` predicts a subset of folds 9 and 10, and `LIMIT_RECORDS=500 python scripts/02_external_inference.py ningbo` processes the first 500 records of a cohort. These are smoke tests only; their outputs overwrite the full-run files and do not reproduce the published numbers.

## Training (optional)

The released checkpoints reproduce every result. To retrain a model, run for example:

```
python src/train.py --src <directory with dataset.py, model.py and a link to the PTB-XL folder> --wf <directory containing records500/> --split folds --norm raw_mv --seed 42 --out runs/folds_raw_mv_s42 --cache cache/ptbxl500_mv.f32
```

Use `--norm zlead`, `global` or `zlead_amp` for the other input variants. The networks were trained on an Apple M1 Max with PyTorch 2.10 and Python 3.10 (Metal Performance Shaders backend); one model took about 37 minutes. A different software stack will not reproduce the checkpoints bit for bit.

## Use of generative AI

Analysis code and documentation were written with the assistance of Claude Opus 5.5, a generative AI assistant. The authors reviewed all code, outputs and text and take full responsibility for them.

## Citation and licence

Cite the article and this software (`CITATION.cff`). Code and trained weights: MIT licence (`LICENSE`). The research use of the model is described in `MODEL_CARD.md`; it is not a medical device.
