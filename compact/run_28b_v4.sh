#!/usr/bin/env bash
# 第4版: 残す専門家を日本語寄りの重み（日本語 Wikipedia 0.45・日本語の会話 0.2・思考 0.05・外国語課題 0.05・
# 英語 Wikipedia 0.1・コード 0.075・数学 0.075）で選び直し、r2 から組み直して第2版と同じ手順で学習する。
# 第2版（分野均等）→ 第3版（教材と専門家の補正を追加）で JMMLU は 67.4% → 68.0% しか動かず、学習を足しても戻らない。
# 一方、初版（会話寄りの選び方、学習前の日本語 Wikipedia のずれ 0.286）→ 第2版（0.116）で JMMLU が 62.4% → 67.4% と
# 大きく動いたため、日本語の知識は学習前のずれで決まると見て、日本語 Wikipedia のずれが 0.073 まで下がる選び方を採る。
set -euo pipefail
cd ~/work/qj
CHAT=~/work/compact_teacher_cache
JA2=~/work/compact_teacher_cache_text_ja2
K=192 TAG=v4 SAL_FILE=~/work/compact_diag_v2/saliency_blends.pt PICK=jaB_K192 \
  TEACHER_CACHES="$CHAT,$CHAT,$JA2" bash compact/run_28b_v2.sh
