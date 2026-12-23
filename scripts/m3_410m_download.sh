#!/bin/bash
# curl-based downloader for pythia-410m revisions (python huggingface_hub TLS
# is intermittently blocked on this network; curl + hf-mirror works).
# Usage: bash scripts/m3_410m_download.sh
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BASE="$ROOT/data/models410m"
FILES="config.json special_tokens_map.json tokenizer.json tokenizer_config.json model.safetensors"
ORDER="${*:-128 512 2000 143000 2 8 32 64 256 1000 3000 4000 5000 8000 16000 32000 64000}"
for step in $ORDER; do
  dir="$BASE/step$step"
  mkdir -p "$dir"
  for f in $FILES; do
    url="https://hf-mirror.com/EleutherAI/pythia-410m/resolve/step$step/$f"
    out="$dir/$f"
    [ -f "$out" ] && continue
    ok=0
    for att in 1 2 3 4 5 6 7 8; do
      curl -sSL --retry 6 --retry-all-errors --connect-timeout 20 \
           --speed-time 60 --speed-limit 10000 -C - \
           -o "$out.part" "$url" && { mv "$out.part" "$out"; ok=1; break; }
      echo "step $step $f attempt $att failed; sleep 15" >&2
      sleep 15
    done
    [ "$ok" = 1 ] || { echo "step $step $f FAILED permanently" >&2; exit 1; }
  done
  echo "step $step done: $(du -sh "$dir" | cut -f1)"
done
echo "ALL DONE"
