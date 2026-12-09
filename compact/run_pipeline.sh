#!/usr/bin/env bash
set -euo pipefail
cd ~/work/qj
py=~/venv/bin/python

echo "[$(date -Is)] === STEP 3.1: BUILD STRUCTURALLY SLIMMED CHECKPOINT (128 experts + 19x Bayesian Folded PLE) ==="
rm -rf ~/models/qwen4-20b-a3b-ja-clean-raw
"$py" -u compact/build_slim.py \
  --base ~/models/qwen4-ja-clean-r2 \
  --saliency ~/work/compact_diag/compact_saliency.pt \
  --tok ~/work/qj/tokc \
  --corpus-dir ~/work/qj/p3 \
  --num-experts 128 \
  --ple-vocab-base 524288 \
  --ple-parts 16 \
  --out ~/models/qwen4-20b-a3b-ja-clean-raw

echo "[$(date -Is)] === STEP 3.2: CACHE FULL-SIZE R2 TEACHER TOP-128 DISTRIBUTIONS ==="
if [ ! -f ~/work/compact_teacher_cache/meta.json ]; then
  rm -rf ~/work/compact_teacher_cache
  "$py" -u compact/cache_teacher.py \
    --teacher ~/models/qwen4-ja-clean-r2 \
    --tok ~/work/qj/tokc \
    --max-seqs 2600 \
    --out ~/work/compact_teacher_cache
fi

echo "[$(date -Is)] === STEP 3.3: QUANTIZATION-AWARE RECOVERY + ROUTER + EXIT + MTP SELF-DISTILLATION ==="
rm -rf ~/work/compact_train
"$py" -u compact/train_compact.py \
  --slim-model ~/models/qwen4-20b-a3b-ja-clean-raw \
  --tok ~/work/qj/tokc \
  --teacher-cache ~/work/compact_teacher_cache \
  --epochs 2 \
  --lr 1.2e-4 \
  --min-lr 1.5e-5 \
  --qat-prob 0.5 \
  --qat-bits 4 \
  --out ~/work/compact_train

echo "[$(date -Is)] === STEP 3.4: MERGE INTO STANDALONE CHECKPOINT ==="
rm -rf ~/models/Qwen4-20B-A3B-ja-clean
"$py" -u compact/merge_compact.py \
  --slim-base ~/models/qwen4-20b-a3b-ja-clean-raw \
  --adapter ~/work/compact_train/adapter_compact.pt \
  --out ~/models/Qwen4-20B-A3B-ja-clean

echo "[$(date -Is)] === PIPELINE_STAGE3_DONE ==="
