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
FILE_PREFIX=${FILE_PREFIX:-${LBL_PREFIX:-Qwen4-28B-A3B-ja-clean}}
NOTICE_FILE=${NOTICE_FILE:-$QJ/compact/NOTICE.28b_gguf}
BF16_GGUF=${BF16_GGUF:-$HOME/work/${FILE_PREFIX}-BF16.gguf}
IMAT_FILE=$GGUF_DIR/${FILE_PREFIX}-imatrix.gguf
IQ3_GGUF=$GGUF_DIR/${FILE_PREFIX}-IQ3_M.gguf
IQ4_GGUF=$GGUF_DIR/${FILE_PREFIX}-IQ4_XS.gguf
Q4KM_GGUF=$GGUF_DIR/${FILE_PREFIX}-Q4_K_M.gguf
cd "$QJ"

docker rm -f vllm >/dev/null 2>&1 || true

echo "[$(date -Is)] === 6. BUILD SINGLE-FILE GGUF + JAPANESE IMATRIX + QUANTIZE (IQ3_M / IQ4_XS / Q4_K_M) ==="
mkdir -p "$GGUF_DIR"
cp "$SRC_MODEL/LICENSE" "$GGUF_DIR/LICENSE"
cp "$NOTICE_FILE" "$GGUF_DIR/NOTICE"

# 3 種の量子化済み GGUF がすべて揃っていなければ BF16 GGUF と imatrix を用意する
if [ ! -s "$IQ3_GGUF" ] || [ ! -s "$IQ4_GGUF" ] || [ ! -s "$Q4KM_GGUF" ]; then
  if [ ! -s "$BF16_GGUF" ]; then
    "$py" ~/llama.cpp/convert_hf_to_gguf.py --outtype bf16 --outfile "$BF16_GGUF" "$SRC_MODEL"
  fi

  if [ ! -s "$IMAT_FILE" ]; then
    ~/llama.cpp/build/bin/llama-imatrix -m "$BF16_GGUF" -f ~/work/imatrix_ja_clean.txt -o "$IMAT_FILE" \
      -ngl 99 -c 512 -b 512 -ub 512 --chunks 100 --process-output --nextn --parse-special --no-ppl
  fi
fi

for pair in "IQ3_M:$IQ3_GGUF" "IQ4_XS:$IQ4_GGUF" "Q4_K_M:$Q4KM_GGUF"; do
  # 1) 第 1 層の単語連想表（per_layer_token_embd、行長 128）はブロック幅 32 の iq4_nl とし、精度を保ったまま約 10GB 軽量化する
  #    （推論時は --lazy-mode on の mmap 遅延読込により GPU メモリを消費しない）。
  # 2) imatrix が記録されない出口の Hyper-Connection（output_hc_*）および GatedDeltaNet の減衰ゲート（ssm_beta_alpha）は
  #    3bit 等への劣化を防ぐため f16 で保護し、各層のストリーム結合（hc_*）・常時稼働の共有専門家（*_shexp）・MTP 結合（nextn.eh_proj）は q8_0 で保護する。
  # 3) 第 1 層の短い畳み込み（ple_conv1d、幅 4）は重要度統計と形状が合わないため --exclude-weights で f16 のまま残す。
  [ -s "${pair#*:}" ] && continue
  ~/llama.cpp/build/bin/llama-quantize --imatrix "$IMAT_FILE" \
    --output-tensor-type q8_0 --token-embedding-type q6_k \
    --tensor-type "per_layer_token_embd=iq4_nl" \
    --tensor-type "output_hc_.*=f16" \
    --tensor-type "ssm_beta_alpha=f16" \
    --tensor-type "hc_.*=q8_0" \
    --tensor-type "ffn_.*_shexp=q8_0" \
    --tensor-type "nextn\.eh_proj=q8_0" \
    --exclude-weights ple_conv1d \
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

echo "[$(date -Is)] === 7. MEASURE GPU VRAM (-ngl 99, ctx=16384, np=1, q8_0 KV, lazy PLE) & BENCHMARK IQ4_XS ==="
VRAM_OUT=${VRAM_OUT:-$HOME/work/vram_28b_gguf_measured.txt}
if [ ! -s "$VRAM_OUT" ]; then
  : > "$VRAM_OUT"
  for pair in "IQ3_M:$IQ3_GGUF" "IQ4_XS:$IQ4_GGUF" "Q4_K_M:$Q4KM_GGUF"; do
    qtag="${pair%%:*}"
    ~/llama.cpp/build/bin/llama-server -m "${pair#*:}" --alias m --port 8000 \
      --lazy-mode on -ot "token_embd\.weight=CPU" -ngl 99 -c 16384 -ctk q8_0 -ctv q8_0 -np 1 -fa on \
      > "$HOME/work/llama_server_16k_${qtag}.log" 2>&1 &
    SRV_PID=$!
    if wait_health; then
      # 1 回生成させて計算用バッファを確保させてから測る
      curl -sf http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' \
        -d '{"model":"m","messages":[{"role":"user","content":"日本の四季を一文で説明してください。"}],"max_tokens":64,"chat_template_kwargs":{"enable_thinking":false,"reasoning_effort":"off"}}' >/dev/null || true
      echo "${qtag} (all 41 layers on GPU, lazy PLE + CPU token_embd, ctx=16384, q8_0 KV, np=1): $(nvidia-smi --query-gpu=memory.used --format=csv,noheader) / file $(du -h "${pair#*:}" | cut -f1)" >> "$VRAM_OUT"
    else
      echo "${qtag}: SERVER_FAILED_TO_START (see ~/work/llama_server_16k_${qtag}.log)" >> "$VRAM_OUT"
    fi
    kill "$SRV_PID" 2>/dev/null || true
    wait "$SRV_PID" 2>/dev/null || true
    sleep 3
  done
fi
cat "$VRAM_OUT"
[ "${RUN_BENCH:-1}" = 1 ] || { echo "[$(date -Is)] === VRAM_ONLY_DONE ==="; exit 0; }

pkill -f "llama-server.*--port 8000" 2>/dev/null || true
sleep 2
~/llama.cpp/build/bin/llama-server -m "$IQ4_GGUF" --alias m --port 8000 \
  --lazy-mode on -ngl 99 -c 524288 -ctk q8_0 -ctv q8_0 -np 16 -fa on \
  --reasoning off --chat-template-kwargs '{"enable_thinking":false,"reasoning_effort":"off"}' \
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
cp "$QJ/runner/run_pfgen.py" .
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
