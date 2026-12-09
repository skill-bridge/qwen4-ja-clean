#!/usr/bin/env bash
set -euo pipefail
cd ~/work/qj
py=~/venv/bin/python

cp compact/NOTICE.compact ~/models/Qwen4-20B-A3B-ja-clean/NOTICE

echo "[$(date -Is)] === STEP 4.1: EVALUATE BF16 COMPACT MODEL (WEIGHTS ONLY) IN VLLM ==="
bash runner/serve.sh Qwen4-20B-A3B-ja-clean > ~/work/serve_compact.log 2>&1
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader > ~/work/vram_vllm_compact.txt
mkdir -p results/Qwen4-20B-A3B-ja-clean
for cfg in official_nothink_pp15 official_nothink_pp0 v3card; do
  "$py" runner/run_gen.py --prompts p3/dev_prompts.jsonl --model-label Qwen4-20B-A3B-ja-clean --config "$cfg" --out "results/Qwen4-20B-A3B-ja-clean/$cfg.jsonl"
done
cd ~/work/pfgen-bench
cp ~/work/qj/runner/run_pfgen.py .
rm -rf result/Qwen4-20B-A3B-ja-clean
"$py" run_pfgen.py --model-label Qwen4-20B-A3B-ja-clean --num-trials 30 > ~/work/pfgen_compact.log 2>&1
for dest in result/Qwen4-20B-A3B-ja-clean/*/; do
  cat "$dest"/trial_*.jsonl | xz -T4 > "$dest"/trials.jsonl.xz
  "$py" pfgen_eval.py "$dest"/trials.jsonl.xz >> ~/work/pfgen_compact.log 2>&1
done

echo "[$(date -Is)] === STEP 4.2: EVALUATE BF16 COMPACT MODEL + RUNTIME GUARD IN VLLM ==="
cd ~/work/qj
bash runner/serve_guarded.sh Qwen4-20B-A3B-ja-clean > ~/work/serve_compact_guard.log 2>&1
mkdir -p results/Qwen4-20B-A3B-ja-clean-guarded
for cfg in official_nothink_pp15 official_nothink_pp0 v3card; do
  "$py" runner/run_gen.py --prompts p3/dev_prompts.jsonl --model-label Qwen4-20B-A3B-ja-clean-guarded --config "$cfg" --out "results/Qwen4-20B-A3B-ja-clean-guarded/$cfg.jsonl"
done
cd ~/work/pfgen-bench
rm -rf result/Qwen4-20B-A3B-ja-clean-guarded
"$py" run_pfgen.py --model-label Qwen4-20B-A3B-ja-clean-guarded --num-trials 30 > ~/work/pfgen_compact_guard.log 2>&1
for dest in result/Qwen4-20B-A3B-ja-clean-guarded/*/; do
  cat "$dest"/trial_*.jsonl | xz -T4 > "$dest"/trials.jsonl.xz
  "$py" pfgen_eval.py "$dest"/trials.jsonl.xz >> ~/work/pfgen_compact_guard.log 2>&1
done

docker rm -f vllm >/dev/null 2>&1 || true
sleep 2

echo "[$(date -Is)] === STEP 4.3: CONVERT TO SINGLE-FILE GGUF & COMPUTE JAPANESE IMATRIX ==="
mkdir -p ~/models/Qwen4-20B-A3B-ja-clean-GGUF
cp ~/models/Qwen4-20B-A3B-ja-clean/LICENSE ~/models/Qwen4-20B-A3B-ja-clean-GGUF/LICENSE
cp compact/NOTICE.compact ~/models/Qwen4-20B-A3B-ja-clean-GGUF/NOTICE

BF16_GGUF=~/work/Qwen4-20B-A3B-ja-clean-BF16.gguf
IMAT_FILE=~/models/Qwen4-20B-A3B-ja-clean-GGUF/Qwen4-20B-A3B-ja-clean-imatrix.gguf
IQ4_GGUF=~/models/Qwen4-20B-A3B-ja-clean-GGUF/Qwen4-20B-A3B-ja-clean-IQ4_XS.gguf
Q4KM_GGUF=~/models/Qwen4-20B-A3B-ja-clean-GGUF/Qwen4-20B-A3B-ja-clean-Q4_K_M.gguf
Q8_GGUF=~/models/Qwen4-20B-A3B-ja-clean-GGUF/Qwen4-20B-A3B-ja-clean-Q8_0.gguf

"$py" ~/llama.cpp/convert_hf_to_gguf.py \
  --outtype bf16 \
  --outfile "$BF16_GGUF" \
  ~/models/Qwen4-20B-A3B-ja-clean

~/llama.cpp/build/bin/llama-imatrix \
  -m "$BF16_GGUF" \
  -f ~/work/imatrix_ja_clean.txt \
  -o "$IMAT_FILE" \
  -ngl 99 \
  -c 512 \
  --chunks 100 \
  --process-output \
  --nextn \
  --parse-special \
  --no-ppl

echo "[$(date -Is)] === STEP 4.4: QUANTIZE IQ4_XS, Q4_K_M (WITH Q8_0 LM_HEAD), AND Q8_0 ==="
~/llama.cpp/build/bin/llama-quantize \
  --imatrix "$IMAT_FILE" \
  --output-tensor-type q8_0 \
  --token-embedding-type q6_k \
  "$BF16_GGUF" "$IQ4_GGUF" IQ4_XS 16

~/llama.cpp/build/bin/llama-quantize \
  --imatrix "$IMAT_FILE" \
  --output-tensor-type q8_0 \
  --token-embedding-type q6_k \
  "$BF16_GGUF" "$Q4KM_GGUF" Q4_K_M 16

~/llama.cpp/build/bin/llama-quantize \
  --imatrix "$IMAT_FILE" \
  "$BF16_GGUF" "$Q8_GGUF" Q8_0 16

ls -lh ~/models/Qwen4-20B-A3B-ja-clean-GGUF/

echo "[$(date -Is)] === STEP 4.5: MEASURE EXACT 16GB-GPU VRAM FOOTPRINT & BENCHMARK 4-BIT GGUF VIA LLAMA-SERVER ==="
# 1) Measure single-user local PC VRAM footprint (16K context, parallel=1, all layers on GPU)
~/llama.cpp/build/bin/llama-server \
  -m "$IQ4_GGUF" \
  --alias m \
  --port 8000 \
  -ngl 99 \
  -c 16384 \
  -np 1 \
  -fa on > ~/work/llama_server_16k_iq4.log 2>&1 &
SRV_PID=$!
for i in $(seq 1 120); do
  if curl -sf http://127.0.0.1:8000/health >/dev/null; then break; fi
  sleep 1
done
echo "IQ4_XS (ctx=16384, np=1) VRAM:" > ~/work/vram_gguf_measured.txt
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader >> ~/work/vram_gguf_measured.txt
kill $SRV_PID && wait $SRV_PID 2>/dev/null || true
sleep 2

# 2) Measure Q4_K_M single-user VRAM footprint (16K context, parallel=1)
~/llama.cpp/build/bin/llama-server \
  -m "$Q4KM_GGUF" \
  --alias m \
  --port 8000 \
  -ngl 99 \
  -c 16384 \
  -np 1 \
  -fa on > ~/work/llama_server_16k_q4km.log 2>&1 &
SRV_PID=$!
for i in $(seq 1 120); do
  if curl -sf http://127.0.0.1:8000/health >/dev/null; then break; fi
  sleep 1
done
echo "Q4_K_M (ctx=16384, np=1) VRAM:" >> ~/work/vram_gguf_measured.txt
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader >> ~/work/vram_gguf_measured.txt
kill $SRV_PID && wait $SRV_PID 2>/dev/null || true
sleep 2

# 3) Serve Q4_K_M (and IQ4_XS) with batch concurrency for full 360-prompt dev_prompts evaluation!
for qtag in IQ4_XS Q4_K_M; do
  if [ "$qtag" = "IQ4_XS" ]; then qfile="$IQ4_GGUF"; else qfile="$Q4KM_GGUF"; fi
  label="Qwen4-20B-A3B-ja-clean-GGUF-$qtag"
  ~/llama.cpp/build/bin/llama-server \
    -m "$qfile" \
    --alias m \
    --port 8000 \
    -ngl 99 \
    -c 131072 \
    -np 16 \
    -fa on > "~/work/llama_server_bench_${qtag}.log" 2>&1 &
  SRV_PID=$!
  for i in $(seq 1 120); do
    if curl -sf http://127.0.0.1:8000/health >/dev/null; then break; fi
    sleep 1
  done
  cd ~/work/qj
  mkdir -p "results/$label"
  "$py" runner/run_gen.py --prompts p3/dev_prompts.jsonl --model-label "$label" --config official_nothink_pp15 --concurrency 16 --out "results/$label/official_nothink_pp15.jsonl"
  "$py" runner/run_gen.py --prompts p3/dev_prompts.jsonl --model-label "$label" --config official_nothink_pp0 --concurrency 16 --out "results/$label/official_nothink_pp0.jsonl"
  kill $SRV_PID && wait $SRV_PID 2>/dev/null || true
  sleep 2
done

# Also run 30-trial pfgen-bench on Q4_K_M GGUF to measure actual post-4bit Japanese generation score!
~/llama.cpp/build/bin/llama-server \
  -m "$Q4KM_GGUF" \
  --alias m \
  --port 8000 \
  -ngl 99 \
  -c 65536 \
  -np 16 \
  -fa on > ~/work/llama_server_pfgen_q4km.log 2>&1 &
SRV_PID=$!
for i in $(seq 1 120); do
  if curl -sf http://127.0.0.1:8000/health >/dev/null; then break; fi
  sleep 1
done
cd ~/work/pfgen-bench
rm -rf result/Qwen4-20B-A3B-ja-clean-GGUF-Q4_K_M
"$py" run_pfgen.py --model-label Qwen4-20B-A3B-ja-clean-GGUF-Q4_K_M --num-trials 30 --workers 16 > ~/work/pfgen_gguf_q4km.log 2>&1
for dest in result/Qwen4-20B-A3B-ja-clean-GGUF-Q4_K_M/*/; do
  cat "$dest"/trial_*.jsonl | xz -T4 > "$dest"/trials.jsonl.xz
  "$py" pfgen_eval.py "$dest"/trials.jsonl.xz >> ~/work/pfgen_gguf_q4km.log 2>&1
done
kill $SRV_PID && wait $SRV_PID 2>/dev/null || true

rm -f "$BF16_GGUF"
cd ~/work/qj
"$py" compact/score_all.py ~/work/qj/results ~/work/pfgen-bench/result > ~/work/compact_all_scores.json
cat ~/work/vram_gguf_measured.txt
cat ~/work/compact_all_scores.json
echo "[$(date -Is)] === EVAL_AND_GGUF_ALL_DONE ==="
