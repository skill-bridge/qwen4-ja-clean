#!/usr/bin/env bash
set -euo pipefail
cd ~/work/qj
py=~/venv/bin/python

docker rm -f vllm >/dev/null 2>&1 || true
rm -rf ~/models/qwen4-20b-a3b-ja-clean-raw ~/models/qwen4-28b-a3b-ja-clean-raw

echo "[$(date -Is)] === 1. BUILD 192-EXPERT COMPACT CHECKPOINT (27.6B GPU BACKBONE + EXACT LAZY PLE) ==="
"$py" -u compact/build_slim.py \
  --base ~/models/qwen4-ja-clean-r2 \
  --saliency ~/work/compact_diag/compact_saliency.pt \
  --tok ~/work/qj/tokc \
  --num-experts 192 \
  --keep-ple \
  --out ~/models/qwen4-28b-a3b-ja-clean-raw

echo "[$(date -Is)] === 2. RUN 4-BIT QUANTIZATION-AWARE ROUTER + EXIT + MTP DISTILLATION (L0=24, 1 EPOCH) ==="
rm -rf ~/work/compact_train_28b
"$py" -u compact/train_compact.py \
  --slim-model ~/models/qwen4-28b-a3b-ja-clean-raw \
  --tok ~/work/qj/tokc \
  --teacher-cache ~/work/compact_teacher_cache \
  --early-layers "" \
  --exit-layers "32,33,34,35,36,37,38,39" \
  --router-start-layer 24 \
  --epochs 1 \
  --lr 8e-5 \
  --min-lr 1e-5 \
  --qat-prob 0.5 \
  --qat-bits 4 \
  --out ~/work/compact_train_28b

echo "[$(date -Is)] === 3. MERGE STANDALONE CHECKPOINT ==="
rm -rf ~/models/Qwen4-28B-A3B-ja-clean
"$py" -u compact/merge_compact.py \
  --slim-base ~/models/qwen4-28b-a3b-ja-clean-raw \
  --adapter ~/work/compact_train_28b/adapter_compact.pt \
  --out ~/models/Qwen4-28B-A3B-ja-clean
cp compact/NOTICE.28b ~/models/Qwen4-28B-A3B-ja-clean/NOTICE
rm -rf ~/models/qwen4-28b-a3b-ja-clean-raw

echo "[$(date -Is)] === 4. EVALUATE BF16 STANDALONE IN VLLM (DEV_PROMPTS + PFGEN-BENCH 30 TRIALS) ==="
bash runner/serve.sh Qwen4-28B-A3B-ja-clean > ~/work/serve_28b.log 2>&1
mkdir -p results/Qwen4-28B-A3B-ja-clean
for cfg in official_nothink_pp15 official_nothink_pp0 v3card; do
  "$py" runner/run_gen.py --prompts p3/dev_prompts.jsonl --model-label Qwen4-28B-A3B-ja-clean --config "$cfg" --out "results/Qwen4-28B-A3B-ja-clean/$cfg.jsonl"
done
cd ~/work/pfgen-bench
cp ~/work/qj/runner/run_pfgen.py .
rm -rf result/Qwen4-28B-A3B-ja-clean
"$py" run_pfgen.py --model-label Qwen4-28B-A3B-ja-clean --num-trials 30 > ~/work/pfgen_28b.log 2>&1
for dest in result/Qwen4-28B-A3B-ja-clean/*/; do
  cat "$dest"/trial_*.jsonl | xz -T4 > "$dest"/trials.jsonl.xz
  "$py" pfgen_eval.py "$dest"/trials.jsonl.xz >> ~/work/pfgen_28b.log 2>&1
done

echo "[$(date -Is)] === 5. EVALUATE BF16 + RUNTIME GUARD IN VLLM (DEV_PROMPTS + PFGEN-BENCH 30 TRIALS) ==="
cd ~/work/qj
bash runner/serve_guarded.sh Qwen4-28B-A3B-ja-clean > ~/work/serve_28b_guard.log 2>&1
mkdir -p results/Qwen4-28B-A3B-ja-clean-guarded
for cfg in official_nothink_pp15 official_nothink_pp0 v3card; do
  "$py" runner/run_gen.py --prompts p3/dev_prompts.jsonl --model-label Qwen4-28B-A3B-ja-clean-guarded --config "$cfg" --out "results/Qwen4-28B-A3B-ja-clean-guarded/$cfg.jsonl"
done
cd ~/work/pfgen-bench
rm -rf result/Qwen4-28B-A3B-ja-clean-guarded
"$py" run_pfgen.py --model-label Qwen4-28B-A3B-ja-clean-guarded --num-trials 30 > ~/work/pfgen_28b_guard.log 2>&1
for dest in result/Qwen4-28B-A3B-ja-clean-guarded/*/; do
  cat "$dest"/trial_*.jsonl | xz -T4 > "$dest"/trials.jsonl.xz
  "$py" pfgen_eval.py "$dest"/trials.jsonl.xz >> ~/work/pfgen_28b_guard.log 2>&1
done

docker rm -f vllm >/dev/null 2>&1 || true
sleep 2

bash ~/work/qj/compact/run_28b_gguf.sh
