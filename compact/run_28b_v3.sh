#!/usr/bin/env bash
# 第3版: 第2版を土台に、残した専門家そのものへの補正（rank 16）を加え、新しい日本語 Wikipedia 中心の文章で 35B 版に合わせる。
# 第2版の pfgen-bench が元モデル（0.732）を下回ったときは、会話の教材を 2 回見せて会話の質を戻す。
set -euo pipefail
cd ~/work/qj
py=~/venv/bin/python
until grep -q "V2_ALL_DONE" ~/work/driver_v2.log; do sleep 30; done
until grep -q "^total" ~/work/calib2/prep.log; do
  pgrep -f "prep_calib_corpus[.]py" >/dev/null || { echo "CORPUS2_FAILED"; tail -5 ~/work/calib2/prep.log; exit 1; }
  sleep 30
done
echo "[$(date -Is)] === V3: CACHE R2 TEACHER ON FRESH JA-HEAVY TEXT ==="
JA2=~/work/compact_teacher_cache_text_ja2
if [ ! -s "$JA2/meta.json" ]; then
  "$py" -u compact/cache_teacher_text.py --corpus ~/work/calib2/corpus.jsonl \
    --n ja_wiki=9000,en_wiki=2200,code=900,math=1500 --skip-per-domain 0 --min-tokens 120 --out "$JA2"
fi
PF=$(grep -oE "^pfgen Qwen4-28B-A3B-ja-clean-v2 [0-9.]+" ~/work/driver_v2.log | awk '{print $3}' | tail -1)
CHAT=~/work/compact_teacher_cache
if awk -v p="${PF:-0}" 'BEGIN{exit !(p < 0.732)}'; then CACHES="$CHAT,$CHAT,$JA2"; else CACHES="$CHAT,$JA2"; fi
echo "[$(date -Is)] v2 pfgen=${PF:-none} -> caches $CACHES"
K=192 TAG=v3 SLIM_FROM=~/models/Qwen4-28B-A3B-ja-clean-v2 TEACHER_CACHES="$CACHES" \
  EXTRA_TRAIN_ARGS="--expert-lora-rank 16" bash compact/run_28b_v2.sh
