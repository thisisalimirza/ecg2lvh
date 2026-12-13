#!/usr/bin/env bash
# Downloads every public dataset used in the study into ./data (about 9 GB). All are open access on PhysioNet.
#   PTB-XL v1.0.3 (CC BY 4.0)                         https://physionet.org/content/ptb-xl/1.0.3/
#   PTB-XL+ v1.0.1 (GE 12SL features/statements)       https://physionet.org/content/ptb-xl-plus/1.0.1/
#   ecg-arrhythmia v1.0.0 (Chapman-Shaoxing + Ningbo) https://physionet.org/content/ecg-arrhythmia/1.0.0/
#   Challenge 2021 v1.0.3, training/georgia            https://physionet.org/content/challenge-2021/1.0.3/
set -euo pipefail
D=${DATA_DIR:-$(pwd)/data}; mkdir -p "$D"; cd "$D"
W="wget -r -N -c -np -nH --cut-dirs=3 -q --show-progress"
$W -P ptbxl https://physionet.org/files/ptb-xl/1.0.3/
$W -P ptbxlplus https://physionet.org/files/ptb-xl-plus/1.0.1/
$W -P ecg-arrhythmia https://physionet.org/files/ecg-arrhythmia/1.0.0/
$W -P georgia https://physionet.org/files/challenge-2021/1.0.3/training/georgia/
cat <<EOF
Done. Export these before running the pipeline:
  export PTBXL_DIR=$D/ptbxl  PTBXL_WF=$D/ptbxl  PTBXL_PLUS_DIR=$D/ptbxlplus/features
  export NINGBO_DIR=$D/ecg-arrhythmia/WFDBRecords  GEORGIA_DIR=$D/georgia
(PTBXL_PLUS_DIR must contain 12sl_features.csv and 12sl_statements.csv.)
EOF
