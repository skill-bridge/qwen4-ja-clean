#!/usr/bin/env bash
# 192専門家版（Qwen4-28B-A3B-ja-clean）の単一ファイル GGUF 化・日本語 imatrix 較正・量子化（IQ3_M / IQ4_XS / Q4_K_M）、
# 16k 文脈での実 GPU メモリ計測、IQ4_XS の混入・pfgen-bench 評価までを行う。
# 作業ディレクトリに依存しないよう、パスはすべて絶対パスで書く（相対パスの NOTICE コピー失敗で全体が止まった不具合の修正）。
set -euo pipefail
py=~/venv/bin/python
QJ=~/work/qj
# 作り直した版を、公開中の版の GGUF を消さずに別の置き場で作れるよう、元のモデルと置き場を環境変数で差し替えられる
# （ファイル名は公開名の Qwen4-28B-A3B-ja-clean-* のまま）
SRC_MODEL=${SRC_MODEL:-$HOME/models/Qwen4-28B-A3B-ja-clean}
GGUF_DIR=${GGUF_DIR:-$HOME/models/Qwen4-28B-A3B-ja-clean-GGUF}
BF16_GGUF=${BF16_GGUF:-$HOME/work/Qwen4-28B-A3B-ja-clean-BF16.gguf}
IMAT_FILE=$GGUF_DIR/Qwen4-28B-A3B-ja-clean-imatrix.gguf
IQ3_GGUF=$GGUF_DIR/Qwen4-28B-A3B-ja-clean-IQ3_M.gguf
IQ4_GGUF=$GGUF_DIR/Qwen4-28B-A3B-ja-clean-IQ4_XS.gguf
Q4KM_GGUF=$GGUF_DIR/Qwen4-28B-A3B-ja-clean-Q4_K_M.gguf
cd "$QJ"

docker rm -f vllm >/dev/null 2>&1 || true

echo "[$(date -Is)] === 6. BUILD SINGLE-FILE GGUF + JAPANESE IMATRIX + QUANTIZE (IQ3_M / IQ4_XS / Q4_K_M) ==="
mkdir -p "$GGUF_DIR"
cp "$SRC_MODEL/LICENSE" "$GGUF_DIR/LICENSE"
cp "$QJ/compact/NOTICE.28b" "$GGUF_DIR/NOTICE"

# 変換済みの BF16 GGUF があれば作り直さない（途中で止まったときに約 7 分の変換をやり直さないため）
if [ ! -s "$BF16_GGUF" ]; then
  "$py" ~/llama.cpp/convert_hf_to_gguf.py --outtype bf16 --outfile "$BF16_GGUF" "$SRC_MODEL"
fi

if [ ! -s "$IMAT_FILE" ]; then
  ~/llama.cpp/build/bin/llama-imatrix -m "$BF16_GGUF" -f ~/work/imatrix_ja_clean.txt -o "$IMAT_FILE" \
    -ngl 99 -c 512 -b 512 -ub 512 --chunks 100 --process-output --nextn --parse-special --no-ppl
fi

for pair in "IQ3_M:$IQ3_GGUF" "IQ4_XS:$IQ4_GGUF" "Q4_K_M:$Q4KM_GGUF"; do
  # 第 1 層の単語連想表（per_layer_token_embd、行の長さ 128）は q6_K の区切り（256）で割り切れず量子化が止まるため、
  # 区切り 32 の q8_0 にする。この表は推論時に必要な行だけを読み出し GPU には載らないので、精度を優先する。
  # 第 1 層の短い畳み込み（ple_conv1d、幅 4）は重要度の記録の大きさが重みと合わず止まるため、重要度を使わず f16 のまま残す。
  [ -s "${pair#*:}" ] && continue
  ~/llama.cpp/build/bin/llama-quantize --imatrix "$IMAT_FILE" --output-tensor-type q8_0 --token-embedding-type q6_k \
    --tensor-type per_layer_token_embd=q8_0 --exclude-weights ple_conv1d \
    "$BF16_GGUF" "${pair#*:}" "${pair%%:*}" 16
done
ls -lh "$GGUF_DIR"
[ "${RUN_VRAM:-1}" = 1 ] || { echo "[$(date -Is)] === QUANTIZE_ONLY_DONE ==="; exit 0; }
rm -f "$BF16_GGUF"

wait_health() {
  for _ in $(seq 1 300); do
    curl -sf http://127.0.0.1:8000/health >/dev/null && return 0
    sleep 1
  done
  return 1
}

echo "[$(date -Is)] === 7. MEASURE GPU VRAM (-ngl 99, ctx=16384, np=1) & BENCHMARK IQ4_XS ==="
VRAM_OUT=${VRAM_OUT:-$HOME/work/vram_28b_gguf_measured.txt}
: > "$VRAM_OUT"
for pair in "IQ3_M:$IQ3_GGUF" "IQ4_XS:$IQ4_GGUF" "Q4_K_M:$Q4KM_GGUF"; do
  qtag="${pair%%:*}"
  ~/llama.cpp/build/bin/llama-server -m "${pair#*:}" --alias m --port 8000 -ngl 99 -c 16384 -np 1 -fa on \
    > "$HOME/work/llama_server_16k_${qtag}.log" 2>&1 &
  SRV_PID=$!
  if wait_health; then
    # 1 回生成させて計算用バッファを確保させてから測る
    curl -sf http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' \
      -d '{"model":"m","messages":[{"role":"user","content":"日本の四季を一文で説明してください。"}],"max_tokens":64,"chat_template_kwargs":{"enable_thinking":false}}' >/dev/null || true
    echo "${qtag} (all layers + MTP on GPU, ctx=16384, np=1): $(nvidia-smi --query-gpu=memory.used --format=csv,noheader) / file $(du -h "${pair#*:}" | cut -f1)" >> "$VRAM_OUT"
  else
    echo "${qtag}: SERVER_FAILED_TO_START (see ~/work/llama_server_16k_${qtag}.log)" >> "$VRAM_OUT"
  fi
  kill "$SRV_PID" 2>/dev/null || true
  wait "$SRV_PID" 2>/dev/null || true
  sleep 3
done
cat "$VRAM_OUT"
[ "${RUN_BENCH:-1}" = 1 ] || { echo "[$(date -Is)] === VRAM_ONLY_DONE ==="; exit 0; }

~/llama.cpp/build/bin/llama-server -m "$IQ4_GGUF" --alias m --port 8000 -ngl 99 -c 131072 -np 16 -fa on \
  --reasoning off --chat-template-kwargs '{"enable_thinking":false,"reasoning_effort":"none"}' \
  > "$HOME/work/llama_server_bench_28b_iq4.log" 2>&1 &
SRV_PID=$!
wait_health
LBL=${LBL_PREFIX:-Qwen4-28B-A3B-ja-clean}-GGUF-IQ4_XS
mkdir -p "$QJ/results/$LBL"
for cfg in official_nothink_pp15 official_nothink_pp0; do
  "$py" "$QJ/runner/run_gen.py" --prompts "$QJ/p3/dev_prompts.jsonl" --model-label "$LBL" --config "$cfg" --concurrency 16 \
    --out "$QJ/results/$LBL/$cfg.jsonl"
done
cd ~/work/pfgen-bench
rm -rf "result/$LBL"
"$py" run_pfgen.py --model-label "$LBL" --num-trials 30 --workers 16 > ~/work/pfgen_28b_gguf_iq4.log 2>&1
for dest in result/$LBL/*/; do
  cat "$dest"/trial_*.jsonl | xz -T4 > "$dest"/trials.jsonl.xz
  "$py" pfgen_eval.py "$dest"/trials.jsonl.xz >> ~/work/pfgen_28b_gguf_iq4.log 2>&1
done
kill "$SRV_PID" 2>/dev/null || true
wait "$SRV_PID" 2>/dev/null || true

cd "$QJ"
"$py" compact/score_all.py "$QJ/results" ~/work/pfgen-bench/result > ~/work/compact_all_scores.json
echo "[$(date -Is)] === PIPELINE_28B_ALL_DONE ==="
