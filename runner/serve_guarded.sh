#!/usr/bin/env bash
# 1 つのモデルを推論時文字種・サブワード連結ガード（guard/vllm_ja_guard.py）付きで vLLM で立てる。
# 起動の条件は runner/serve.sh と完全に同一にし、--logits-processors だけを追加する。
set -euo pipefail
name="$1"
guard_dir="${2:-$HOME/work/qj/guard}"
if docker inspect vllm --format "{{json .Args}}" 2>/dev/null | grep -q "\"/models/$name\"" && \
   docker inspect vllm --format "{{json .Args}}" 2>/dev/null | grep -q "vllm_ja_guard:JaScriptGuard" && \
   curl -sf http://127.0.0.1:8000/health >/dev/null; then echo "ready guarded $name"; exit 0; fi
docker rm -f vllm >/dev/null 2>&1 || true
docker run -d --name vllm --gpus all --privileged --ipc=host -p 127.0.0.1:8000:8000 \
  -v "$HOME/models:/models" -v "$HOME/hf:/root/.cache/huggingface" -v "$guard_dir:/guard:ro" \
  -e VLLM_USE_RUST_FRONTEND=1 -e PYTHONPATH=/guard -e JA_GUARD_META=/guard/guard_meta.json \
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
  --logits-processors vllm_ja_guard:JaScriptGuard \
  --language-model-only >/dev/null
for i in $(seq 1 360); do
  if curl -sf http://127.0.0.1:8000/health >/dev/null; then echo "ready guarded $name"; exit 0; fi
  if ! docker ps -q -f name=vllm | grep -q .; then docker logs --tail 80 vllm; exit 1; fi
  sleep 5
done
docker logs --tail 80 vllm
exit 1
