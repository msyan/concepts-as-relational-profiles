#!/bin/bash
# Gated download -> extract -> delete chain: pythia-1b x 18 checkpoints, for the
# module-3 18-point replication (B+ scope expanded from 5 battery checkpoints).
#
# Why gated: one revision is 4,047,149,576 B (~3.77 GiB); all 18 would be ~68 GiB,
# more than the free disk. Peak usage here is at most 2 revisions (current +
# prefetched next, ~7.5 GiB) plus reps outputs.
#
# Idempotent: a step is skipped when its outputs already exist; re-running the
# script resumes after an interruption.
# Usage: bash scripts/m3_1b_gated.sh
set -u
cd "$(dirname "$0")/.."
BASE="data/models1b"
FILES="config.json special_tokens_map.json tokenizer.json tokenizer_config.json model.safetensors"
# battery checkpoints first (pre-registered criterion lives on 128/143000)
ORDER="128 512 2000 143000 0 2 8 32 64 256 1000 3000 4000 5000 8000 16000 32000 64000"

dl() {  # dl <step>: download one revision with retries (curl channel)
  local step="$1" f url out ok att
  local dir="$BASE/step$step"
  mkdir -p "$dir"
  for f in $FILES; do
    url="https://hf-mirror.com/EleutherAI/pythia-1b/resolve/step$step/$f"
    out="$dir/$f"
    [ -s "$out" ] && continue
    ok=0
    for att in 1 2 3 4 5 6 7 8; do
      # no resume (-C -): this mirror may ignore Range on retry and append the
      # full body to the partial file; every attempt is a clean full download
      if curl -sSL --fail --retry 6 --retry-all-errors --connect-timeout 20 \
             --speed-time 60 --speed-limit 10000 \
             -o "$out.part" "$url" && [ -s "$out.part" ]; then
        # size check as backstop
        expected=$(curl -sIL --connect-timeout 20 "$url" 2>/dev/null | grep -i '^content-length' | tail -1 | tr -dc '0-9')
        actual=$(stat -f%z "$out.part")
        if [ -z "$expected" ] || [ "$actual" = "$expected" ]; then
          mv "$out.part" "$out"; ok=1; break
        fi
        echo "step $step $f size mismatch: got $actual, want $expected; restart" >&2
      fi
      rm -f "$out.part"
      echo "step $step $f attempt $att failed; sleep 15" >&2
      sleep 15
    done
    [ "$ok" = 1 ] || { echo "step $step $f FAILED permanently" >&2; exit 1; }
  done
  echo "step $step downloaded ($(du -sh "$dir" | cut -f1)) at $(date +%H:%M:%S)"
}

m3_ok() { [ -f "data/reps_m3/module3_pythia-1b_step$1.npz" ] && \
          [ -f "data/reps_m3/module3_pythia-1b_step$1_Wu.npy" ]; }
m2_ok() { [ -f "data/reps/module2_pythia-1b_step$1.npz" ]; }
done_s() { m2_ok "$1" && m3_ok "$1"; }

next_of() {  # echo the step following $1 in ORDER (empty if last)
  local prev="" s
  for s in $ORDER; do
    if [ "$prev" = "$1" ]; then echo "$s"; return; fi
    prev="$s"
  done
}

PREF_PID=""
for s in $ORDER; do
  if [ -n "$PREF_PID" ]; then
    wait "$PREF_PID" || { echo "prefetch FAILED" >&2; exit 1; }
    PREF_PID=""
  fi
  if done_s "$s"; then
    echo "step $s already done, skip"
    continue
  fi
  dl "$s"
  next="$(next_of "$s")"
  if [ -n "$next" ] && ! done_s "$next"; then
    dl "$next" & PREF_PID=$!
  fi
  echo "=== extracting pythia-1b step $s ($(date +%H:%M:%S)) ==="
  env/bin/python -m src.m2_dynamics extract pythia-1b "$s" || \
    { echo "m2 extract step $s FAILED" >&2; exit 1; }
  m3_ok "$s" || env/bin/python -m src.m3_extract pythia-1b "$s" || \
    { echo "m3 extract step $s FAILED" >&2; exit 1; }
  rm -rf "$BASE/step$s"
  echo "step $s extracted and deleted at $(date +%H:%M:%S)"
done
[ -n "$PREF_PID" ] && wait "$PREF_PID"
rm -rf "$BASE"
echo "ALL 18 CHECKPOINTS EXTRACTED"
