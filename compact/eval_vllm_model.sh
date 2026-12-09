#!/usr/bin/env bash
# 1 つのモデル（~/models/<名前>）を vLLM で立て、混入（dev_prompts 3 条件）・pfgen-bench 30 回・精度（JMMLU・MMLU・GSM8K・
# MGSM・HumanEval・IFEval、思考なし・温度 0）を同じ条件で測る。結果が既にある項目は測り直さない（再実行で続きから進む）。
# 使い方: eval_vllm_model.sh <モデルのフォルダ名> [<モデルのフォルダ名> ...]
set -euo pipefail
QJ=$HOME/work/qj
DATA=$HOME/work/acc_data
py=$HOME/venv/bin/python
cd "$QJ"
for name in "$@"; do
  echo "[$(date -Is)] === EVAL $name ==="
  bash runner/serve.sh "$name" > "$HOME/work/serve_$name.log" 2>&1
  mkdir -p "results/$name"
  for cfg in official_nothink_pp15 official_nothink_pp0 v3card; do
    [ -s "results/$name/$cfg.jsonl" ] || "$py" runner/run_gen.py --prompts p3/dev_prompts.jsonl --model-label "$name" --config "$cfg" --out "results/$name/$cfg.jsonl"
  done
  [ -s "results/$name/acc_greedy.jsonl" ] || "$py" runner/run_gen.py --prompts "$DATA/prompts_acc.jsonl" --model-label "$name" \
    --config greedy_nothink --concurrency 256 --out "results/$name/acc_greedy.jsonl"
  if ! ls "$HOME/work/pfgen-bench/result/$name"/*/trials.jsonl.xz >/dev/null 2>&1; then
    cd "$HOME/work/pfgen-bench"
    cp "$QJ/runner/run_pfgen.py" .
    rm -rf "result/$name"
    "$py" run_pfgen.py --model-label "$name" --num-trials 30 > "$HOME/work/pfgen_$name.log" 2>&1
    for dest in result/"$name"/*/; do
      cat "$dest"/trial_*.jsonl | xz -T4 > "$dest"/trials.jsonl.xz
      "$py" pfgen_eval.py "$dest"/trials.jsonl.xz >> "$HOME/work/pfgen_$name.log" 2>&1
    done
    cd "$QJ"
  fi
  docker rm -f vllm >/dev/null 2>&1 || true
  sleep 3
  "$HOME/venv-eval/bin/python" compact/acc_score.py --gold "$DATA/gold_acc.jsonl" --results "results/$name/acc_greedy.jsonl" \
    > "$HOME/work/acc_$name.json"
  cat "$HOME/work/acc_$name.json"
  "$py" -c "import json,glob,sys; [print('pfgen', p.split('/')[-3], json.load(open(p))['score']) for p in glob.glob(sys.argv[1])]" \
    "$HOME/work/pfgen-bench/result/$name/*/result.json"
done
"$py" compact/score_all.py "$QJ/results" "$HOME/work/pfgen-bench/result" > "$HOME/work/compact_all_scores.json" 2>&1 || true
