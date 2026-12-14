#!/usr/bin/env bash
# Full reproduction on macOS (Apple silicon; designed on an M1 Max with 64 GB RAM). One command, from the repository folder:
#     bash reproduce_full_mac.sh
# Creates a Python virtual environment, installs the pinned packages, downloads the public data (about 9 GB) and the
# released weights, and runs reproduce.sh while keeping the Mac awake. The log is written to reproduce_log.txt.
# Expected time: about 2 to 3 hours in total, of which roughly 1 to 2 hours is downloading (depends on the connection)
# and about 1 hour is computation (CPU inference and statistics). Needs about 16 GB of free disk space.
set -euo pipefail
cd "$(dirname "$0")"
PY=${PYTHON:-python3}
if [ ! -d .venv ]; then "$PY" -m venv .venv; fi
source .venv/bin/activate
pip install --upgrade pip >/dev/null
pip install -r requirements.txt
caffeinate -dimsu bash reproduce.sh 2>&1 | tee reproduce_log.txt
