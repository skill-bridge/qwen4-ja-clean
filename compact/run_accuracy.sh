#!/usr/bin/env bash
# 混入以外の精度（日本語・英語の知識、算数、コード、指示追従）を、35B 版・28B 版・28B の GGUF（IQ4_XS / IQ3_M）・元のモデルで
# 同じ問題・同じ条件（思考なし・温度 0）で測る。GPU を使う GGUF 化（run_28b_gguf.sh）が終わってから始める。
# 問題の作成と採点は ~/venv-eval（lm-eval の IFEval 判定器を入れた別の環境）で行い、生成は ~/venv の runner/run_gen.py で行う。
set -euo pipefail
QJ=~/work/qj
DATA=~/work/acc_data
GGUF_DIR=~/models/Qwen4-28B-A3B-ja-clean-GGUF
cd "$QJ"

while pgrep -f run_28b_gguf.sh >/dev/null; do sleep 30; done
# GGUF 化が途中で止まったときは GPU を空けたまま止まる（GGUF 化のやり直しと GPU を取り合わないため）
grep -q PIPELINE_28B_ALL_DONE ~/work/compact_28b_gguf.log || { echo "GGUF_STAGE_NOT_DONE"; exit 1; }

echo "[$(date -Is)] === A1. BUILD ACCURACY PROMPTS ==="
~/venv-eval/bin/python compact/acc_build.py --jmmlu-dir "$DATA/JMMLU/test" --out-dir "$DATA"

gen() {  # $1=label $2=concurrency
  mkdir -p "results/$1"
  ~/venv/bin/python runner/run_gen.py --prompts "$DATA/prompts_acc.jsonl" --model-label "$1" --config greedy_nothink \
    --concurrency "$2" --out "results/$1/acc_greedy.jsonl"
}

wait_health() {
  for _ in $(seq 1 300); do
    curl -sf http://127.0.0.1:8000/health >/dev/null && return 0
    sleep 1
  done
  return 1
}

for name in qwen4-ja-clean-r2 Qwen4-28B-A3B-ja-clean; do
  echo "[$(date -Is)] === A2. VLLM $name ==="
  bash runner/serve.sh "$name"
  gen "$name" 256
done
docker rm -f vllm >/dev/null 2>&1 || true
sleep 3

for q in IQ4_XS IQ3_M; do
  echo "[$(date -Is)] === A3. LLAMA.CPP GGUF $q ==="
  ~/llama.cpp/build/bin/llama-server -m "$GGUF_DIR/Qwen4-28B-A3B-ja-clean-$q.gguf" --alias m --port 8000 -ngl 99 \
    -c 131072 -np 16 -fa on --reasoning off --chat-template-kwargs '{"enable_thinking":false,"reasoning_effort":"none"}' \
    > "$HOME/work/llama_server_acc_$q.log" 2>&1 &
  SRV_PID=$!
  wait_health
  gen "Qwen4-28B-A3B-ja-clean-GGUF-$q" 16
  kill "$SRV_PID" 2>/dev/null || true
  wait "$SRV_PID" 2>/dev/null || true
  sleep 3
done

echo "[$(date -Is)] === A4. VLLM base ==="
bash runner/serve.sh base
gen base 256
docker rm -f vllm >/dev/null 2>&1 || true

echo "[$(date -Is)] === A5. SCORE ==="
args=()
for l in base qwen4-ja-clean-r2 Qwen4-28B-A3B-ja-clean Qwen4-28B-A3B-ja-clean-GGUF-IQ4_XS Qwen4-28B-A3B-ja-clean-GGUF-IQ3_M; do
  args+=(--results "results/$l/acc_greedy.jsonl")
done
~/venv-eval/bin/python compact/acc_score.py --gold "$DATA/gold_acc.jsonl" "${args[@]}" > ~/work/acc_scores.json
cat ~/work/acc_scores.json
echo "[$(date -Is)] === ACCURACY_ALL_DONE ==="
