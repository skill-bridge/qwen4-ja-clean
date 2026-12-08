#!/usr/bin/env bash
# 借りた GPU の上で、比べるモデルを 1 つずつ立てて、全条件の回答を作る。
# 取り込みが終わったモデルから順に回し、GPU を待たせない。LoRA は元の重みへ足し込んでから立てる。
# 結果は ~/work/results/<モデル>/<条件>.jsonl。途中で止まっても、もう一度流せば続きから回る。
set -uo pipefail
cd ~/work
MODELS="${MODELS:-base akkikiki_v3 akkikiki_v1 lpf hana soyaakinohara}"
CONFIGS="${CONFIGS:-official_nothink_pp15 official_nothink_pp0 v3card official_think}"
SAMPLES="${SAMPLES:-1}"
PY=~/venv/bin/python

complete() {
  local d="$HOME/models/$1"
  [ -f "$d/model.safetensors.index.json" ] || return 1
  $PY - "$d" <<'P'
import json, os, sys
d = sys.argv[1]
idx = json.load(open(os.path.join(d, "model.safetensors.index.json")))
need = set(idx["weight_map"].values())
ok = all(os.path.exists(os.path.join(d, f)) for f in need)
ok = ok and not any(n.endswith(".incomplete") for _, _, fs in os.walk(os.path.join(d, ".cache")) for n in fs)
sys.exit(0 if ok else 1)
P
}

for m in $MODELS; do
  case "$m" in
    lpf)  until complete base; do sleep 30; done; [ -f ~/models/lpf/MERGED_FROM.json ] || $PY merge_lora.py ~/models/base ~/models/_lpf/peft ~/models/lpf || exit 1 ;;
    hana) until complete base; do sleep 30; done; [ -f ~/models/hana/MERGED_FROM.json ] || $PY merge_lora.py ~/models/base ~/models/_hana ~/models/hana || exit 1 ;;
    *)    until complete "$m"; do sleep 30; done ;;
  esac
  echo "== $m $(date -u +%FT%TZ) 立ち上げ"
  bash serve.sh "$m" || { echo "立ち上げ失敗 $m"; continue; }
  mkdir -p "results/$m"
  for c in $CONFIGS; do
    $PY run_gen.py --prompts prompts.jsonl --model-label "$m" --config "$c" --samples "$SAMPLES" --out "results/$m/$c.jsonl"
  done
  # 日本語能力の物差し（pfgen-bench）。モデルを立て直さないよう、同じ回で回す
  (cd pfgen-bench && $PY run_pfgen.py --model-label "$m" --num-trials 30 > "../results/$m/pfgen.log" 2>&1)
  docker logs vllm > "results/$m/vllm.log" 2>&1
  docker rm -f vllm >/dev/null
  echo "== $m $(date -u +%FT%TZ) 完了"
done
echo ALLDONE
