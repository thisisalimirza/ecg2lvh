#!/usr/bin/env bash
# Step 1a. Regenerates the stored predictions on PTB-XL folds 9 and 10 for all eight released checkpoints (CPU inference only; no training).
# Writes weights/<run>/pred_val.csv and pred_test.csv. These per-ECG files are not distributed with the repository.
set -euo pipefail
cd "$(dirname "$0")/.."
export DATA_DIR=${DATA_DIR:-$PWD/data}
PTBXL_DIR=${PTBXL_DIR:-$DATA_DIR/ptbxl}; PTBXL_WF=${PTBXL_WF:-$DATA_DIR/ptbxl}; MV_CACHE=${MV_CACHE:-$PWD/cache/ptbxl500_mv.f32}; RUNS_DIR=${RUNS_DIR:-$PWD/weights}
SRC=$PWD/.train_src; mkdir -p "$SRC"
ln -sfn "$PWD/src/dataset.py" "$SRC/dataset.py"; ln -sfn "$PWD/src/model.py" "$SRC/model.py"
ln -sfn "$PTBXL_DIR" "$SRC/ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3"
for run in folds_raw_mv_s42 folds_raw_mv_s1 folds_raw_mv_s2 folds_zlead_s42 folds_zlead_s1 folds_zlead_s2 folds_global_s42 folds_zlead_amp_s42; do
  norm=${run#folds_}; norm=${norm%_s*}
  python src/train.py --src "$SRC" --wf "$PTBXL_WF" --split folds --norm "$norm" --out "$RUNS_DIR/$run" --cache "$MV_CACHE" --predict_only --device cpu ${PRED_LIMIT:+--limit $PRED_LIMIT}
done
