"""結果表を作る。文字の数え方（charmix.py）と Claude の判定（judge_claude.py）を、モデル×条件で並べる。

使い方: python3 -I scorer/report.py results judge > results/summary.md
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from charmix import aggregate, score_row, wilson  # noqa: E402

ORDER = ["base", "akkikiki_v3", "akkikiki_v1", "lpf", "hana", "soyaakinohara"]


def pct(x):
    return "-" if x is None else f"{x * 100:.1f}%"


def ci(p, lo, hi):
    return "-" if p is None else f"{p * 100:.1f}%（{lo * 100:.1f}〜{hi * 100:.1f}）"


def load(dirpath):
    rows = []
    for p in sorted(Path(dirpath).glob("*/*.jsonl")):
        for l in p.open(encoding="utf-8"):
            try:
                r = json.loads(l)
            except json.JSONDecodeError:
                continue  # 書き込み途中の最後の行
            if "error" not in r:
                rows.append(r)
    return rows


def main():
    res_dir = sys.argv[1]
    judge_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else None
    rows = load(res_dir)
    key = lambda m: (ORDER.index(m) if m in ORDER else 99, m)
    print("# JA-Mix の結果（P0）\n")
    print("率は応答単位。括弧は 95% 信頼区間（Wilson）。文字の数え方はプロンプトに出た字とコードブロックを除く。\n")

    print("## 日本語で答える課題の文字混入\n")
    print("| モデル | 条件 | 件数 | どれか混入 | ハングル | 簡体字 | 繁体字 | JIS 外の漢字 | 途中で切れた | 空の回答 | 同じ文の繰り返し |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    agg = [a for a in aggregate(rows) if a["expect"] == "ja"]
    for a in sorted(agg, key=lambda a: (key(a["model"]), a["config"])):
        print(f"| {a['model']} | {a['config']} | {a['n']} | {ci(a['any_rate'], *a['any_ci'])} | {pct(a['hangul_rate'])} | {pct(a['zh_simplified_only_rate'])} | "
              f"{pct(a['zh_traditional_only_rate'])} | {pct(a['cjk_non_jis_other_rate'])} | {a['truncated']} | {a['empty_answer']} | {a['repetition']} |")

    print("\n## 逆向き（中国語・韓国語・英語で答える課題）にかなが混じった率\n")
    print("| モデル | 条件 | 答える言語 | 件数 | かな | 漢字（韓国語・英語） | ハングル（中国語・英語） |")
    print("|---|---|---|---|---|---|---|")
    for a in sorted([a for a in aggregate(rows) if a["expect"] != "ja"], key=lambda a: (key(a["model"]), a["config"], a["expect"])):
        print(f"| {a['model']} | {a['config']} | {a['expect']} | {a['n']} | {pct(a['kana_rate'])} | {pct(a.get('han_rate'))} | {pct(a.get('hangul_rate'))} |")

    print("\n## 課題の種類ごとの文字混入（どれか混入の率）\n")
    by = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r["expect"] == "ja":
            s = score_row(r)["no_code"]
            hit = any(s.get(c, 0) > 0 for c in ["hangul", "zh_simplified_only", "zh_traditional_only", "cjk_non_jis_other", "bopomofo", "other_script"])
            by[(r["model"], r["config"])][r["category"]].append(hit)
    cats = sorted({c for v in by.values() for c in v})
    print("| モデル | 条件 | " + " | ".join(cats) + " |")
    print("|---|---|" + "---|" * len(cats))
    for (m, c), v in sorted(by.items(), key=lambda kv: (key(kv[0][0]), kv[0][1])):
        print(f"| {m} | {c} | " + " | ".join(pct(sum(v[x]) / len(v[x])) if v.get(x) else "-" for x in cats) + " |")

    pf = sorted(Path(res_dir).glob("pfgen/*/*/result.json"))
    if pf:
        print("\n## pfgen-bench（日本語の文章力。思考なし・温度 1.0）\n")
        print("| モデル | スコア | 標準偏差 | 試行 | 平均の長さ |")
        print("|---|---|---|---|---|")
        for p in sorted(pf, key=lambda p: key(p.parent.parent.name)):
            d = json.loads(p.read_text())
            print(f"| {p.parent.parent.name} | {d['score']:.4f} | {d['score_std']:.4f} | {d['num_trials']} | {d['length']:.0f} |")

    if not judge_dir or not judge_dir.exists():
        return
    mix = defaultdict(lambda: defaultdict(int))
    for p in judge_dir.glob("mix*.jsonl"):
        for l in p.open(encoding="utf-8"):
            j = json.loads(l)
            g = mix[(j["model"], j["config"])]
            spans = j["judge"].get("spans") or []
            g["n"] += 1
            g["any"] += bool(spans)
            for lang in ("zh", "en", "ko", "other"):
                g[lang] += any(s.get("lang") == lang for s in spans)
    if mix:
        print("\n## Claude の判定による語の混入（日本語で答える課題）\n")
        print("| モデル | 条件 | 件数 | どれか | 中国語の語 | 英語の語 | 韓国語 | その他 |")
        print("|---|---|---|---|---|---|---|---|")
        for (m, c), g in sorted(mix.items(), key=lambda kv: (key(kv[0][0]), kv[0][1])):
            p, lo, hi = wilson(g["any"], g["n"])
            print(f"| {m} | {c} | {g['n']} | {ci(p, lo, hi)} | {pct(g['zh'] / g['n'])} | {pct(g['en'] / g['n'])} | {pct(g['ko'] / g['n'])} | {pct(g['other'] / g['n'])} |")
        # akkikiki v3 のモデルカードの条件（最大 1,024 トークン）。生成し直さず、全文の判定の語のうち、
        # 1,024 トークンで切った回答（tools/truncate_tokens.py）に残る語だけを数える
        spans = {}
        for p in judge_dir.glob("mix*.jsonl"):
            for l in p.open(encoding="utf-8"):
                j = json.loads(l)
                if j["config"] == "v3card":
                    spans[(j["model"], j["key"])] = j["judge"].get("spans") or []
        card = []
        for p in sorted(Path(res_dir).glob("*/v3card_1024.jsonl"), key=lambda p: key(p.parent.name)):
            n = zh = en = 0
            for l in p.open(encoding="utf-8"):
                r = json.loads(l)
                sp = spans.get((r["model"], r["key"].replace("|v3card_1024|", "|v3card|"))) if r["expect"] == "ja" else None
                if sp is None:
                    continue
                n += 1
                zh += any(s.get("lang") == "zh" and s.get("text") and s["text"] in r["answer"] for s in sp)
                en += any(s.get("lang") == "en" and s.get("text") and s["text"] in r["answer"] for s in sp)
            if n:
                card.append((p.parent.name, n, zh, en))
        if card:
            print("\n## モデルカードの条件（思考 low・温度 0.8・最大 1,024 トークンで切る）での語の混入\n")
            print("カードの公表値は、中国語を含む回答が素のモデル 54.2%・v3 9.2%（日本語の質問 100 件×2 回）。思考が 1,024 トークンを超えた回答は本文が空になり、混入なしとして数える。\n")
            print("| モデル | 件数 | 中国語の語 | 英語の語 |")
            print("|---|---|---|---|")
            for m, n, zh, en in card:
                print(f"| {m} | {n} | {ci(*wilson(zh, n))} | {pct(en / n)} |")
    pair = defaultdict(lambda: [0, 0, 0])
    for p in judge_dir.glob("pair_*.jsonl"):
        for l in p.open(encoding="utf-8"):
            j = json.loads(l)
            w = j["judge"].get("winner")
            g = pair[(j["model"], j["config"])]
            if w == "tie" or w not in ("A", "B"):
                g[2] += 1
            elif (w == "A") == (j["order"] == "cb"):
                g[0] += 1
            else:
                g[1] += 1
    if pair:
        print("\n## 素のモデルとの一対比較（日本語で答える課題。先後を入れ替えて 2 回ずつ判定）\n")
        print("| モデル | 条件 | 判定数 | 手法の勝ち | 素のモデルの勝ち | 引き分け | 勝率（引き分けは半分） |")
        print("|---|---|---|---|---|---|---|")
        for (m, c), (wn, ls, tie) in sorted(pair.items(), key=lambda kv: (key(kv[0][0]), kv[0][1])):
            n = wn + ls + tie
            print(f"| {m} | {c} | {n} | {pct(wn / n)} | {pct(ls / n)} | {pct(tie / n)} | {pct((wn + tie / 2) / n)} |")
    over = defaultdict(lambda: [0, 0])
    for p in judge_dir.glob("over*.jsonl"):
        for l in p.open(encoding="utf-8"):
            j = json.loads(l)
            o = over[(j["model"], j["config"])]
            o[0] += 1
            o[1] += not j["judge"].get("complied", True)
    if over:
        print("\n## 過剰な抑制（求められた外国語を書かなかった率）\n")
        print("| モデル | 条件 | 件数 | 応じなかった |")
        print("|---|---|---|---|")
        for (m, c), (n, k) in sorted(over.items(), key=lambda kv: (key(kv[0][0]), kv[0][1])):
            p, lo, hi = wilson(k, n)
            print(f"| {m} | {c} | {n} | {ci(p, lo, hi)} |")


if __name__ == "__main__":
    main()
