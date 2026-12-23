#!/bin/bash
# Gated extraction for pythia-410m: extract each checkpoint as soon as its
# revision is fully downloaded (scripts/m3_410m_download.sh writes step dirs).
# Idempotent — m2_dynamics skips checkpoints whose npz + companions exist.
set -u
cd "$(dirname "$0")/.."
ORDER="0 128 512 2000 143000 2 8 32 64 256 1000 3000 4000 5000 8000 16000 32000 64000"
for s in $ORDER; do
  until [ -f "data/models410m/step$s/model.safetensors" ]; do sleep 60; done
  echo "=== extracting pythia-410m step $s ($(date +%H:%M:%S)) ==="
  env/bin/python -m src.m2_dynamics extract pythia-410m "$s"
done
echo "ALL 18 CHECKPOINTS EXTRACTED"
