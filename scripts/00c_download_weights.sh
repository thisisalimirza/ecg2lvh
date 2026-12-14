#!/usr/bin/env bash
# Downloads the trained checkpoints (GitHub Release assets, tag v1.1) into weights/<run>/best_model.pt and checks their SHA-256 sums.
set -euo pipefail
cd "$(dirname "$0")/.."
TAG=${RELEASE_TAG:-v1.1}; REPO_URL=${REPO_URL:-https://github.com/thisisalimirza/ecg2lvh}
for run in $(awk '{print $2}' weights/SHA256SUMS | cut -d/ -f2); do
  mkdir -p "weights/$run"
  [ -f "weights/$run/best_model.pt" ] || curl -fL --retry 3 -o "weights/$run/best_model.pt" "$REPO_URL/releases/download/$TAG/${run}__best_model.pt"
done
sha256sum -c weights/SHA256SUMS
