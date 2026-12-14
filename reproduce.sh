#!/usr/bin/env bash
# One command to regenerate every result, table and figure from the released model weights (inference only; no training).
# Training (optional; about 40 min per run on an Apple M1 Max) is documented in README.md.
set -euo pipefail
cd "$(dirname "$0")"
# Paths (override any of these by exporting them first). Data are downloaded on first use by scripts/00_download_data.sh.
export DATA_DIR=${DATA_DIR:-$PWD/data}
export RUNS_DIR=${RUNS_DIR:-$PWD/weights}
export PTBXL_DIR=${PTBXL_DIR:-$DATA_DIR/ptbxl}  PTBXL_WF=${PTBXL_WF:-$DATA_DIR/ptbxl}  PTBXL_PLUS_DIR=${PTBXL_PLUS_DIR:-$DATA_DIR/ptbxlplus/features}
export NINGBO_DIR=${NINGBO_DIR:-$DATA_DIR/ecg-arrhythmia/WFDBRecords}  GEORGIA_DIR=${GEORGIA_DIR:-$DATA_DIR/georgia}
export MV_CACHE=${MV_CACHE:-$PWD/cache/ptbxl500_mv.f32}
T0=$(date +%s); stage() { echo "== [$(( ($(date +%s) - T0) / 60 )) min] $*"; }
stage data;    [ -d "$PTBXL_DIR" ] && [ -d "$GEORGIA_DIR" ] && [ -d "$NINGBO_DIR" ] || bash scripts/00_download_data.sh
stage weights; [ -f "$RUNS_DIR/folds_raw_mv_s42/best_model.pt" ] || bash scripts/00c_download_weights.sh
stage cache;   [ -f "$MV_CACHE.done" ] || python scripts/00b_build_cache.py
stage predict; bash scripts/01a_predict_ptbxl.sh              # weights/<run>/pred_val.csv and pred_test.csv (per-ECG files, not distributed)
stage repro;   python scripts/01_ptbxl_inference.py          # reproducibility check + occlusion
stage voltage; python scripts/01b_ptbxl_voltage.py           # in-house Sokolow-Lyon / Cornell on folds 9-10
for c in ningbo georgia chapman; do stage "external $c"; python scripts/02_external_inference.py $c; done
stage stats;   python scripts/03_stats.py                    # all statistics -> results/stats_v5.json
python scripts/03b_external_label_sensitivity.py   # external label sensitivity (LVHV / VH codes) -> results/external_label_sensitivity.json
python scripts/03c_additional_analyses.py      # selection, likelihood levels, patient clustering, utility, decision curves, 12SL agreement -> results/additional_analyses.json
stage figures; python scripts/04_figures.py                  # figures/ (PNG 300 dpi, PDF, SVG)
python scripts/04b_decision_curves.py         # Figure 4 and Figure S5 decision curves
stage tables;  python scripts/05_tables.py                   # tables/ (CSV)
stage verify;  python scripts/06_verify.py                   # independent recomputation; must print 100% pass
stage done
