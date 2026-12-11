#!/usr/bin/env bash
# 35B フルサイズ版（satost112/Qwen4-35B-A3B-ja-clean）の後段洗練蒸留（r4）および
# 単一ファイル GGUF 版（satost112/Qwen4-35B-A3B-ja-clean-GGUF: IQ3_M / IQ4_XS / Q4_K_M）の構築・実測評価パイプライン。
#
# 設計判断と根拠:
# 1. 35B 第2版（qwen4-ja-clean-r2、pfgen-bench 0.7613）の高い日本語表現力を毀損しないよう、
#    第 0〜33 層の全パラメータと全 41 ブロック（本体 40 層＋MTP 1 層）の 256 ルーティング専門家・全ルーターを完全凍結する（--no-train-routers）。
# 2. 28B 版で適用した 3 要素（4 択の 16 トークン上限内での簡潔出力整合と混入抑制に寄与。なお 28B MMLU 素点の逆転は 16 トークン上限による見かけであり、記号抽出分の英語知識正答率は 35B 75.74% > 28B 74.18%）
#    (a) 先読み層（MTP）のクリーン日本語分布への同時自己蒸留
#    (b) 4 本の並列残差流路を束ねる hyper_connection_mixer と後段共有専門家（第 34〜39 層）の微小再整合
#    (c) 対話・思考・翻訳アンカー（2,596 系列）と混入マスク済み 4 分野知識文章（3,000 系列）の併用
#    のみを緩やかな学習率（4e-5 → 4e-6、700 ステップ）で適用する。
# 3. 全項目採点（dev_prompts 3 条件・6 種精度試験・pfgen-bench 30 試行）の後、pfgen-bench 水準維持（>= 0.750）と
#    混入率・知識精度の改善を自動判定し、合格時は r4（未達時は既存の r2 を保全）を正本として 35B 単一ファイル GGUF を生成・計測する。
set -euo pipefail

QJ=$HOME/work/qj
cd "$QJ"
py=$HOME/venv/bin/python
BASE_R2=$HOME/models/qwen4-ja-clean-r2
OUT_R4=$HOME/models/qwen4-ja-clean-r4
TRAIN_R4=$HOME/work/train_35b_r4
CHAT_CACHE=$HOME/work/compact_teacher_cache
TEXT_CACHE=$HOME/work/compact_teacher_cache_text

docker rm -f vllm >/dev/null 2>&1 || true
pkill -f "llama-server.*--port 8000" 2>/dev/null || true
[ -f "$QJ/tokc/chat_template.jinja" ] && [ ! -f "$BASE_R2/chat_template.jinja" ] && cp "$QJ/tokc/chat_template.jinja" "$BASE_R2/chat_template.jinja"

if [ ! -s "$OUT_R4/model.safetensors.index.json" ]; then
  echo "[$(date -Is)] === 1. REFINE 35B EXIT + HYPER-CONNECTION MIXER + MTP (LAYERS 0..33 & ALL 256 EXPERTS FROZEN) ==="
  rm -rf "$TRAIN_R4"
  "$py" -u compact/train_compact.py \
    --slim-model "$BASE_R2" \
    --tok "$QJ/tokc" \
    --teacher-cache "$CHAT_CACHE,$TEXT_CACHE" \
    --max-shards-per-dir 15 \
    --early-layers "" \
    --exit-layers "34,35,36,37,38,39" \
    --no-train-routers \
    --train-mixer \
    --train-mtp \
    --qat-prob 0.25 \
    --qat-bits 4 \
    --epochs 1 \
    --lr 4e-5 \
    --min-lr 4e-6 \
    --out "$TRAIN_R4"

  echo "[$(date -Is)] === 2. MERGE STANDALONE 35B R4 CHECKPOINT ==="
  rm -rf "$OUT_R4"
  "$py" -u compact/merge_compact.py \
    --slim-base "$BASE_R2" \
    --adapter "$TRAIN_R4/adapter_compact.pt" \
    --out "$OUT_R4"
  cp "$QJ/compact/NOTICE.35b" "$OUT_R4/NOTICE"
fi

echo "[$(date -Is)] === 3. EVALUATE 35B R4 IN VLLM (DEV_PROMPTS 3 CONDITIONS + 6-TASK ACCURACY + PFGEN-BENCH 30 TRIALS) ==="
bash "$QJ/compact/eval_vllm_model.sh" "qwen4-ja-clean-r4"

echo "[$(date -Is)] === 4. QUALITY GATE COMPARISON (35B R4 vs 35B R2) ==="
PICKED=$("$py" - <<'PY'
import json, sys
scores = json.load(open("/home/ubuntu/work/compact_all_scores.json"))
r2_sc = scores["qwen4-ja-clean-r2"]
r4_sc = scores["qwen4-ja-clean-r4"]
r2_acc = json.load(open("/home/ubuntu/work/acc_qwen4-ja-clean-r2.json"))["qwen4-ja-clean-r2"]
r4_acc = json.load(open("/home/ubuntu/work/acc_qwen4-ja-clean-r4.json"))["qwen4-ja-clean-r4"]

r2_pf, r4_pf = float(r2_sc["pfgen"]), float(r4_sc["pfgen"])
r2_zh = int(r2_sc["official_nothink_pp15"]["zh_simp_count"])
r4_zh = int(r4_sc["official_nothink_pp15"]["zh_simp_count"])
r4_ret = r4_sc["official_nothink_pp15"]["target_retention"]
r2_mmlu, r4_mmlu = float(r2_acc["mmlu"]["acc"]), float(r4_acc["mmlu"]["acc"])
r2_jmmlu, r4_jmmlu = float(r2_acc["jmmlu"]["acc"]), float(r4_acc["jmmlu"]["acc"])

report = {
    "r2": {"pfgen": r2_pf, "zh_pp15": r2_zh, "jmmlu": r2_jmmlu, "mmlu": r2_mmlu},
    "r4": {"pfgen": r4_pf, "zh_pp15": r4_zh, "jmmlu": r4_jmmlu, "mmlu": r4_mmlu, "ret": r4_ret},
}
# pfgen-bench 0.750 以上かつ外国語保持 27/27 かつ JMMMLU 劣化 1.0pt 以内で混入または MMLU が改善していれば r4 を採用
passed = (
    r4_pf >= 0.750
    and r4_ret == "27/27"
    and r4_zh <= r2_zh
    and r4_jmmlu >= r2_jmmlu - 0.010
    and (r4_zh < r2_zh or r4_mmlu > r2_mmlu + 0.005)
)
picked = "qwen4-ja-clean-r4" if passed else "qwen4-ja-clean-r2"
report["passed_r4"] = passed
report["picked"] = picked
json.dump(report, open("/home/ubuntu/work/gate_35b_r4.json", "w"), indent=2, ensure_ascii=False)
print(json.dumps(report, ensure_ascii=False), file=sys.stderr)
print(picked)
PY
)
echo "[$(date -Is)] -> GATE PICKED FOR 35B RELEASE & GGUF: $PICKED"
cat ~/work/gate_35b_r4.json

echo "[$(date -Is)] === 5. BUILD 35B SINGLE-FILE GGUF (IQ3_M / IQ4_XS / Q4_K_M) + MEASURE VRAM + BENCHMARK IQ4_XS ==="
rm -rf "$HOME/models/Qwen4-35B-A3B-ja-clean-GGUF" "$HOME/work/Qwen4-35B-A3B-ja-clean-BF16.gguf" "$HOME/work/vram_35b_gguf_measured.txt"
SRC_MODEL="$HOME/models/$PICKED" \
GGUF_DIR="$HOME/models/Qwen4-35B-A3B-ja-clean-GGUF" \
LBL_PREFIX="Qwen4-35B-A3B-ja-clean" \
FILE_PREFIX="Qwen4-35B-A3B-ja-clean" \
NOTICE_FILE="$QJ/compact/NOTICE.35b" \
VRAM_OUT="$HOME/work/vram_35b_gguf_measured.txt" \
bash "$QJ/compact/run_28b_gguf.sh"

echo "[$(date -Is)] === REFINE_AND_GGUF_35B_ALL_DONE (PICKED=$PICKED) ==="
