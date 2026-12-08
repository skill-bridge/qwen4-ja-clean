#!/usr/bin/env bash
# 1 つのモデルを vLLM で立てる。引数: ~/models の下のフォルダ名
# 起動の条件は vLLM の公式レシピ（H200・BF16・テキストのみ）に合わせ、全モデルで同じにする。
# 文脈長は 131072。長文脈の問題（約 3〜4 万トークン）と思考の出力が収まり、途中で切れた回答を作らないため。
set -euo pipefail
name="$1"
# 同じモデルが既に立っていれば、そのまま使う（立ち上げに約 8 分かかるため）
if docker inspect vllm --format "{{json .Args}}" 2>/dev/null | grep -q "\"/models/$name\"" && curl -sf http://127.0.0.1:8000/health >/dev/null; then echo "ready $name"; exit 0; fi
docker rm -f vllm >/dev/null 2>&1 || true
docker run -d --name vllm --gpus all --privileged --ipc=host -p 127.0.0.1:8000:8000 \
  -v "$HOME/models:/models" -v "$HOME/hf:/root/.cache/huggingface" \
  -e VLLM_USE_RUST_FRONTEND=1 \
  vllm/vllm-openai:qwen4 "/models/$name" \
  --served-model-name m \
  --trust-remote-code \
  --enable-prefix-caching \
  --tensor-parallel-size 1 \
  --max-model-len 131072 \
  --disable-flashinfer-autotune \
  --kv-cache-dtype nvfp4 \
  --attention-config.indexer_kv_dtype fp8 \
  --enable-auto-tool-choice \
  --tool-call-parser qwen4 \
  --reasoning-parser qwen4 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}' \
  --language-model-only >/dev/null
for i in $(seq 1 360); do
  if curl -sf http://127.0.0.1:8000/health >/dev/null; then echo "ready $name"; exit 0; fi
  if ! docker ps -q -f name=vllm | grep -q .; then docker logs --tail 80 vllm; exit 1; fi
  sleep 5
done
docker logs --tail 80 vllm
exit 1
