#!/usr/bin/env bash
# Downloads every public dataset used in the study into ./data (about 9 GB). All are open access on PhysioNet.
#   PTB-XL v1.0.3 (CC BY 4.0)                         https://physionet.org/content/ptb-xl/1.0.3/
#   PTB-XL+ v1.0.1 (GE 12SL features/statements)       https://physionet.org/content/ptb-xl-plus/1.0.1/
#   ecg-arrhythmia v1.0.0 (Chapman-Shaoxing + Ningbo) https://physionet.org/content/ecg-arrhythmia/1.0.0/
#   Challenge 2021 v1.0.3, training/georgia            https://physionet.org/content/challenge-2021/1.0.3/
# DATASETS selects a subset, for example DATASETS="georgia" (default: all four); THREADS sets parallel connections (16).
# Files are taken from PhysioNet's directory listings, folder by folder. For Georgia this matters: the release lists some
# records in the RECORDS file of one folder while storing them in the next, and the check below reports any record that a
# RECORDS file lists but that was not found in any folder. Running the script again resumes a partial download.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
D=${DATA_DIR:-$(pwd)/data}; mkdir -p "$D"; cd "$D"
SEL=${DATASETS:-"ptbxl ptbxlplus ecg-arrhythmia georgia"}; N=${THREADS:-16}
F="python3 $HERE/fetch_physionet.py"
for s in $SEL; do
  case $s in
    ptbxl)          $F https://physionet.org/files/ptb-xl/1.0.3/ ptbxl $N ;;
    ptbxlplus)      $F https://physionet.org/files/ptb-xl-plus/1.0.1/ ptbxlplus $N ;;
    ecg-arrhythmia) $F https://physionet.org/files/ecg-arrhythmia/1.0.0/ ecg-arrhythmia $N ;;
    georgia)        $F https://physionet.org/files/challenge-2021/1.0.3/training/georgia/ georgia $N ;;
    *) echo "unknown dataset $s"; exit 1 ;;
  esac
done
if [ -d georgia ]; then
python3 - "$D/georgia" <<'PY'
import sys, os, glob
g = sys.argv[1]
stored = {os.path.basename(h)[:-4] for h in glob.glob(os.path.join(g, '**', '*.hea'), recursive=True)}
listed = set()
for r in glob.glob(os.path.join(g, '**', 'RECORDS'), recursive=True):
    listed |= {os.path.basename(x.strip()) for x in open(r) if x.strip()}
missing = sorted(listed - stored)
print(f'Georgia: {len(stored)} records stored, {len(listed)} listed in RECORDS files, {len(missing)} listed but not found' + (': ' + ', '.join(missing[:20]) if missing else ''))
PY
fi
cat <<EOF
Done. Export these before running the pipeline (reproduce.sh sets them automatically when data/ is used):
  export PTBXL_DIR=$D/ptbxl  PTBXL_WF=$D/ptbxl  PTBXL_PLUS_DIR=$D/ptbxlplus/features
  export NINGBO_DIR=$D/ecg-arrhythmia/WFDBRecords  GEORGIA_DIR=$D/georgia
(PTBXL_PLUS_DIR must contain 12sl_features.csv and 12sl_statements.csv.)
EOF
