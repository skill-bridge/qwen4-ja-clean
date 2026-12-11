#!/usr/bin/env bash
# Qwen4-28B-A3B-ja-clean（各層 192 専門家・PLE 無改変保持）および GGUF 版（IQ3_M / IQ4_XS / Q4_K_M）の正本再現パイプライン。
# 1. 7 分野均等正規化 REAP（saliency_domains.py の equal_K192）による 192 専門家切り出し＋全 40 層・MTP・出口層蒸留（run_28b_v2.sh）
# 2. 正本ディレクトリ（~/models/Qwen4-28B-A3B-ja-clean）への配置と同梱推論時ガード併用での vLLM 評価
# 3. 単一ファイル GGUF 変換・日本語 imatrix 較正・量子化（per_layer_token_embd=iq4_nl + 結合層/共有専門家保護）・16k 文脈での GPU メモリ計測・IQ4_XS 評価（run_28b_gguf.sh）
set -euo pipefail
cd ~/work/qj
py=~/venv/bin/python

if [ ! -d ~/models/Qwen4-28B-A3B-ja-clean ]; then
  K=192 TAG=v2 bash compact/run_28b_v2.sh
  mv ~/models/Qwen4-28B-A3B-ja-clean-v2 ~/models/Qwen4-28B-A3B-ja-clean
  cp compact/NOTICE.28b ~/models/Qwen4-28B-A3B-ja-clean/NOTICE
fi

echo "[$(date -Is)] === EVALUATE BF16 + RUNTIME GUARD IN VLLM (DEV_PROMPTS + PFGEN-BENCH 30 TRIALS) ==="
cd ~/work/qj
bash runner/serve_guarded.sh Qwen4-28B-A3B-ja-clean > ~/work/serve_28b_guard.log 2>&1
rm -rf results/Qwen4-28B-A3B-ja-clean-guarded
mkdir -p results/Qwen4-28B-A3B-ja-clean-guarded
for cfg in official_nothink_pp15 official_nothink_pp0 v3card; do
  "$py" runner/run_gen.py --prompts p3/dev_prompts.jsonl --model-label Qwen4-28B-A3B-ja-clean-guarded --config "$cfg" --out "results/Qwen4-28B-A3B-ja-clean-guarded/$cfg.jsonl"
done
cd ~/work/pfgen-bench
cp ~/work/qj/runner/run_pfgen.py .
rm -rf result/Qwen4-28B-A3B-ja-clean-guarded
"$py" run_pfgen.py --model-label Qwen4-28B-A3B-ja-clean-guarded --num-trials 30 > ~/work/pfgen_28b_guard.log 2>&1
for dest in result/Qwen4-28B-A3B-ja-clean-guarded/*/; do
  cat "$dest"/trial_*.jsonl | xz -T4 > "$dest"/trials.jsonl.xz
  "$py" pfgen_eval.py "$dest"/trials.jsonl.xz >> ~/work/pfgen_28b_guard.log 2>&1
done

docker rm -f vllm >/dev/null 2>&1 || true
sleep 2

bash ~/work/qj/compact/run_28b_gguf.sh
