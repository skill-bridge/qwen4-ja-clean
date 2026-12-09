#!/usr/bin/env bash
# 28B 版の作り直し（第2版）。初版は pfgen-bench が 0.7008 と 35B 版（0.7613）・元モデル（0.7285）を下回り、
# 知識を問う問題で大きく落ちた。原因は (1) 残す専門家を会話文だけで選び、知識の文章で使われる専門家を削ったこと、
# (2) 削った後の再学習が第 24 層以降のルーターと出口の 8 層だけで、会話 2,596 本しか見ず、教師とのずれが下がらなかったこと。
# 第2版は (1) 分野ごとの使われ方（saliency_domains.py）で学習前のずれが最も小さい残し方を採り、
# (2) 全 40 層の注意機構と共有専門家・全ルーターを、会話に加えて Wikipedia・コード・数学の文章で 35B 版に合わせる。
set -euo pipefail
QJ=$HOME/work/qj
cd "$QJ"
py=$HOME/venv/bin/python
K=${K:-192}
TAG=${TAG:-v2}
# SLIM_FROM を渡すと、r2 から組み直さず、前の版（例: 第2版）を土台にして続けて学習する（土台は消さない）
RAW=${SLIM_FROM:-$HOME/models/qwen4-28b-$TAG-raw}
TEACHER_CACHES=${TEACHER_CACHES:-$HOME/work/compact_teacher_cache,$HOME/work/compact_teacher_cache_text}
OUTM=$HOME/models/Qwen4-28B-A3B-ja-clean-$TAG
TRAIN=$HOME/work/compact_train_28b_$TAG
DIAG=$HOME/work/compact_diag_v2
TEXT_CACHE=$HOME/work/compact_teacher_cache_text
# PICK を渡すと、学習前のずれの比較で選んだ残し方の候補（例: saliency_domains.py --blends の jaB_K192）をそのまま使う
SAL_FILE=${SAL_FILE:-$DIAG/saliency_domains.pt}
PICK=${PICK:-}
KEEP_FILE=$DIAG/keep_K${K}_$TAG.pt

while pgrep -f "compact/saliency_domains[.]py" >/dev/null; do sleep 30; done
[ -s "$DIAG/ablation.json" ] || { echo "SALIENCY_NOT_DONE"; exit 1; }

echo "[$(date -Is)] === 1. PICK EXPERT SET (K=$K, lowest mean KL before training) ==="
"$py" - "$DIAG" "$K" "$SAL_FILE" "$PICK" "$KEEP_FILE" <<'PY'
import json, sys, torch
d, K, sal_file, pick, keep_file = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4], sys.argv[5]
if pick:
    best = pick
else:
    rep = json.load(open(f"{d}/ablation.json"))["candidates"]
    names = [n for n in rep if n.endswith(f"_K{K}") and not n.startswith("old_")]
    best = min(names, key=lambda n: rep[n]["mean_kl"])
    print("candidates", {n: rep[n]["mean_kl"] for n in rep if n.endswith(f"_K{K}")}, flush=True)
print("-> pick", best, flush=True)
sal = torch.load(sal_file)
m = sal["keep"][best]
keep = {bi: torch.nonzero(m[bi]).flatten().tolist() for bi in range(m.size(0))}
torch.save({"keep_by_k": {K: keep}, "picked": best}, keep_file)
PY

echo "[$(date -Is)] === 2. CACHE R2 TEACHER ON WIKIPEDIA / CODE / MATH TEXT ==="
if [ ! -s "$TEXT_CACHE/meta.json" ]; then
  "$py" -u compact/cache_teacher_text.py --out "$TEXT_CACHE"
fi

echo "[$(date -Is)] === 3. BUILD $K-EXPERT CHECKPOINT (EXACT LAZY PLE) ==="
if [ -z "${SLIM_FROM:-}" ]; then
  rm -rf "$RAW"
  "$py" -u compact/build_slim.py \
    --base ~/models/qwen4-ja-clean-r2 \
    --saliency "$KEEP_FILE" \
    --tok ~/work/qj/tokc \
    --num-experts "$K" \
    --keep-ple \
    --out "$RAW"
fi

echo "[$(date -Is)] === 4. DISTILL ALL 40 LAYERS (ATTENTION + SHARED EXPERT LoRA, ALL ROUTERS, EXIT, MTP) ON CHAT + TEXT ==="
rm -rf "$TRAIN"
"$py" -u compact/train_compact.py \
  --slim-model "$RAW" \
  --tok ~/work/qj/tokc \
  --teacher-cache "$TEACHER_CACHES" \
  --early-layers "$(seq -s, 0 31)" \
  --exit-layers "$(seq -s, 32 39)" \
  --router-start-layer 0 \
  --epochs "${EPOCHS:-1}" \
  --lr "${LR:-1e-4}" \
  --min-lr 1e-5 \
  --qat-prob 0.5 \
  --qat-bits 4 \
  ${EXTRA_TRAIN_ARGS:-} \
  --out "$TRAIN"

echo "[$(date -Is)] === 5. MERGE ==="
rm -rf "$OUTM"
"$py" -u compact/merge_compact.py --slim-base "$RAW" --adapter "$TRAIN/adapter_compact.pt" --out "$OUTM"
cp compact/NOTICE.28b "$OUTM/NOTICE"
[ -n "${SLIM_FROM:-}" ] || rm -rf "$RAW"

echo "[$(date -Is)] === 6. EVALUATE IN VLLM (PFGEN-BENCH 30 TRIALS + ACCURACY SUITE + MIXING) ==="
bash "$QJ/compact/eval_vllm_model.sh" "$(basename "$OUTM")"
echo "[$(date -Is)] === V2_ALL_DONE ==="
