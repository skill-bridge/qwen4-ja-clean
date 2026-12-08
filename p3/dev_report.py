"""開発用の問題（p3/dev_prompts.jsonl、学習に使わない 300 問＋保持用 60 問）だけで、モデルどうしを並べる。

文字の混入（charmix）と、Claude の判定の語の混入（judge の mix*.jsonl にある分）を出す。
使い方: python3 -I p3/dev_report.py results judge [追加の結果フォルダ ...]
"""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scorer"))
from charmix import score_row, wilson  # noqa: E402

CATS = ["hangul", "zh_simplified_only", "zh_traditional_only", "cjk_non_jis_other", "bopomofo", "other_script"]
EXEMPT = re.compile(r"```.*?(```|$)|`[^`\n]+`|https?://\S+", re.S)
LATIN_WORD = re.compile(r"(?<![A-Za-z0-9_./-])[a-z]{2,}(?![A-Za-z0-9_])")


def main():
    dev = {json.loads(l)["id"] for l in open(ROOT / "p3/dev_prompts.jsonl", encoding="utf-8")}
    res_dirs = [Path(sys.argv[1])] + [Path(x) for x in sys.argv[3:]]
    judge = Path(sys.argv[2])
    spans = {}
    for p in judge.glob("mix*.jsonl"):
        for l in p.open(encoding="utf-8"):
            j = json.loads(l)
            spans[(j["model"], j["key"])] = j["judge"].get("spans") or []
    g = defaultdict(lambda: defaultdict(int))
    for d in res_dirs:
        for p in sorted(d.glob("*/official_nothink_pp15.jsonl")):
            for l in p.open(encoding="utf-8"):
                try:
                    r = json.loads(l)
                except json.JSONDecodeError:
                    continue
                if "error" in r or r["prompt_id"] not in dev or r["expect"] != "ja":
                    continue
                k = g[r["model"]]
                scored = score_row(r)
                s = scored["no_code"]
                k["n"] += 1
                k["any"] += any(s.get(c, 0) > 0 for c in CATS)
                k["simp"] += s.get("zh_simplified_only", 0) > 0
                allowed = set(LATIN_WORD.findall(r["prompt"]))
                k["latin"] += any(w not in allowed for w in LATIN_WORD.findall(EXEMPT.sub("", r["answer"])))
                k["truncated"] += scored["truncated"]
                k["empty"] += scored["empty_answer"]
                sp = spans.get((r["model"], r["key"]))
                if sp is not None:
                    k["jn"] += 1
                    k["j_any"] += bool(sp)
                    k["j_zh"] += any(x.get("lang") == "zh" for x in sp)
                    k["j_en"] += any(x.get("lang") == "en" for x in sp)
    print("| モデル | 件数 | 文字の混入 | 簡体字（95%信頼区間） | 英小文字の語 | 途中終了・空欄 | Claude 判定数 | 語の混入 | 中国語の語 | 英語の語 |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for m, k in sorted(g.items()):
        f = lambda a, b: f"{100 * a / b:.1f}%" if b else "-"
        p, lo, hi = wilson(k["simp"], k["n"])
        print(f"| {m} | {k['n']} | {f(k['any'], k['n'])} | {p:.1%}（{lo:.1%}〜{hi:.1%}） | "
              f"{f(k['latin'], k['n'])} | {k['truncated']}・{k['empty']} | {k['jn']} | "
              f"{f(k['j_any'], k['jn'])} | {f(k['j_zh'], k['jn'])} | {f(k['j_en'], k['jn'])} |")
    print("\n英小文字の語は、コード・URL・質問にある語を除いた機械計数。固有名詞など、必要な英字表記も含み得る。")


if __name__ == "__main__":
    main()
