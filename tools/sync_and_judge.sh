#!/usr/bin/env bash
# 借りた GPU から回答を取り寄せ、届いた分から Claude の判定（語の混入・過剰な抑制）を進める。
# 判定は途中から続きを回せるので、15 分ごとに取り寄せと判定を繰り返す。GPU 側が全部終わったら止まる。
set -uo pipefail
shopt -s nullglob
HOST="${HOST:?Set HOST=user@host}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
export JUDGE_CWD="${JUDGE_CWD:-/tmp}"
while true; do
  rsync -az -e "ssh -i $HOME/.ssh/id_ed25519 -o BatchMode=yes" "$HOST:work/results/" results/ || true
  python3 -I scorer/judge_claude.py mix --in results/*/official_*.jsonl results/*/v3card.jsonl --out judge/mix.jsonl --workers "${WORKERS:-4}"
  python3 -I scorer/judge_claude.py over --in results/*/official_*.jsonl results/*/v3card.jsonl --out judge/over.jsonl --workers "${WORKERS:-4}"
  python3 -I scorer/report.py results judge > results/summary.md
  if ssh -i "$HOME/.ssh/id_ed25519" -o BatchMode=yes "$HOST" 'grep -q ALLDONE ~/work/run_all.log'; then
    rsync -az -e "ssh -i $HOME/.ssh/id_ed25519 -o BatchMode=yes" "$HOST:work/results/" results/
    ssh -i "$HOME/.ssh/id_ed25519" -o BatchMode=yes "$HOST" 'cd ~/work/pfgen-bench && for d in result/*/*/; do [ -f $d/trials.jsonl.xz ] || cat $d/trial_*.jsonl | xz -T4 > $d/trials.jsonl.xz; done && ~/venv/bin/python pfgen_eval.py result/*/*/trials.jsonl.xz' >/dev/null 2>&1
    rsync -az -e "ssh -i $HOME/.ssh/id_ed25519 -o BatchMode=yes" "$HOST:work/pfgen-bench/result/" results/pfgen/
    python3 -I scorer/report.py results judge > results/summary.md
    echo "GPU 側が全部終わった"
    break
  fi
  sleep 900
done
