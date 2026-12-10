#!/usr/bin/env bash
# 28B 版（各層 192 専門家、第 1 層の単語連想表 PLE は無改変保持）の再現ビルド・評価スクリプト。
#
# 設計判断と根拠:
# 1. 専門家選定（256 → 192）:
#    実測により、日本語表面文の重みを過大にした選定（v1: 75%、v4: 65%、rco: 66%）では英語・数学・コードと共有される
#    言語横断の学術・論理系専門家が削られ、JMMLU が約 62% へ 6 ポイント低下することが確認された。
#    そのため、3,109 系列（約 250 万トークン）で計測した 7 分野（日本語対話・日本語思考・外国語保持・日本語 Wikipedia・
#    英語 Wikipedia・コード・数学）を正規化して均等重み（1/7 ずつ）で合算した REAP スコア（reap_equal）で上位 192 個を選ぶ。
# 2. 削減後の知識回復蒸留:
#    旧版（v1〜v4）で pfgen-bench の有用さと基礎事実精度を下げていた 2 つの要因
#    (a) 50% のステップで全層へ注入していた対称 group_size=32 の 4bit 擬似量子化ノイズおよび出口ガウス雑音（--qat-prob 0.5）
#    (b) 非対話の Wikipedia 生文章（P=1）を含む学習での lm_head 差分・文字種ゲート二重適用および hyper_connection_mixer 更新
#    を排し、--qat-prob 0.0 --qat-bits 0 --no-train-mixer --freeze-head で 35B 第2版（qwen4-ja-clean-r2）の出口表現を完全保護する。
#    その上で全 40 層の注意機構・共有専門家・ルーター・MTP に加え、意味知識を担う後半 20 層（第 20〜39 層）の残存 192 専門家へ
#    直接低ランク補正（--expert-lora-rank 16）を与え、対話と 4 分野知識文章の均衡キャッシュ上で教師分布へ整合させる。
set -euo pipefail

QJ=$HOME/work/qj
cd "$QJ"
py=$HOME/venv/bin/python
K=${K:-192}
TAG=${TAG:-v5}
RAW=$HOME/models/qwen4-28b-${TAG}-raw
OUTM=$HOME/models/Qwen4-28B-A3B-ja-clean-${TAG}
TRAIN=$HOME/work/compact_train_28b_${TAG}
SAL_CACHE=${SAL_CACHE:-$HOME/work/rco_saliency_cache.pt}
KEEP_FILE=$HOME/work/keep_K${K}_${TAG}.pt

docker rm -f vllm >/dev/null 2>&1 || true

echo "[$(date -Is)] === 1. BUILD 3,109-SEQ 7-DOMAIN BALANCED EXPERT MASK (K=$K) ==="
"$py" - "$SAL_CACHE" "$K" "$KEEP_FILE" <<'PY'
import sys, torch

sal_cache, K, keep_file = sys.argv[1], int(sys.argv[2]), sys.argv[3]
sc = torch.load(sal_cache, map_location="cpu")
reap = sc["reap"]
domains = ["ja_chat", "ja_think", "anchor", "ja_wiki", "en_wiki", "code", "math"]
norm_sum = sum(reap[d].double() / reap[d].double().sum(dim=-1, keepdim=True).clamp_min(1e-12) for d in domains) / len(domains)
keep = {
    bi: torch.sort(torch.topk(norm_sum[bi], K, dim=-1).indices).values.tolist()
    for bi in range(norm_sum.size(0))
}
torch.save({"keep_by_k": {K: keep}, "picked": "reap_equal_3109seq", "ja_weight": round(4.0 / 7.0, 4)}, keep_file)
print(f"Saved {keep_file}: blocks={len(keep)}, K={K}, method=reap_equal_3109seq", flush=True)
PY

echo "[$(date -Is)] === 2. SLICE CLEAN $K-EXPERT CHECKPOINT FROM 35B R2 (KEEPING EXACT LAZY PLE) ==="
rm -rf "$RAW"
"$py" -u compact/build_slim.py \
  --base "$HOME/models/qwen4-ja-clean-r2" \
  --saliency "$KEEP_FILE" \
  --tok "$QJ/tokc" \
  --num-experts "$K" \
  --keep-ple \
  --out "$RAW"

echo "[$(date -Is)] === 3. NOISE-FREE EXIT-PROTECTED DISTILLATION (FROZEN HEAD & MIXER, ZERO FAKE-QUANT) ==="
rm -rf "$TRAIN"
CHAT_CACHE=$HOME/work/compact_teacher_cache
TEXT_CACHE1=$HOME/work/compact_teacher_cache_text
TEXT_CACHE2=$HOME/work/compact_teacher_cache_text_ja2
"$py" -u compact/train_compact.py \
  --slim-model "$RAW" \
  --tok "$QJ/tokc" \
  --teacher-cache "$CHAT_CACHE,$CHAT_CACHE,$TEXT_CACHE1,$TEXT_CACHE2" \
  --max-shards-per-dir 13 \
  --early-layers "$(seq -s, 0 31)" \
  --exit-layers "$(seq -s, 32 39)" \
  --router-start-layer 0 \
  --expert-lora-rank 16 \
  --expert-lora-layers "$(seq -s, 20 39)" \
  --no-train-mixer \
  --freeze-head \
  --qat-prob 0.0 \
  --qat-bits 0 \
  --epochs 1 \
  --lr 7e-5 \
  --min-lr 7e-6 \
  --out "$TRAIN"

echo "[$(date -Is)] === 4. MERGE STANDALONE CHECKPOINT ==="
rm -rf "$OUTM"
"$py" -u compact/merge_compact.py \
  --slim-base "$RAW" \
  --adapter "$TRAIN/adapter_compact.pt" \
  --out "$OUTM"
cp "$QJ/compact/NOTICE.28b" "$OUTM/NOTICE"
rm -rf "$RAW"

echo "[$(date -Is)] === 5. EVALUATE IN VLLM (MIXING 3 CONDITIONS + 6-TASK ACCURACY + PFGEN-BENCH 30 TRIALS) ==="
bash "$QJ/compact/eval_vllm_model.sh" "$(basename "$OUTM")"
echo "[$(date -Is)] === CLEAN_28B_V5_ALL_DONE ==="
