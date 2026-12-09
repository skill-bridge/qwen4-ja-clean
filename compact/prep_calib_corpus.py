"""専門家の選び直しと全層の再学習に使う、分野の広い文章を集める。

28B 版の初版は、残す専門家を日本語の会話文（と少量の翻訳・コード・数学の会話）だけで選んだため、
理科・金融などの知識を受け持つ専門家が削られ、pfgen-bench の「要点を押さえているか」が 0.608 → 0.501 に下がった。
知識の文章で専門家の使われ方を測り直すため、次の分野を集める。評価に使う問題（JMMLU・MMLU の test、
GSM8K・MGSM の test、HumanEval、IFEval、pfgen-bench）は含めない。

- ja_wiki: 日本語版 Wikipedia（wikimedia/wikipedia 20231101.ja）の記事をシャッフルして取り出した冒頭部分
- en_wiki: 英語版 Wikipedia（20231101.en）の同じもの
- code: Python のソース（codeparrot/codeparrot-clean-valid）
- math: 算数の文章題と解き方（openai/gsm8k の train）

出力: <out>/corpus.jsonl（1 行 1 文章、{"domain", "text"}）
"""
import argparse
import json
import random
from pathlib import Path

from datasets import load_dataset


def take_wiki(lang: str, n: int, seed: int, min_chars: int, max_chars: int, offset: int = 0):
    if n <= 0:
        return []
    ds = load_dataset("wikimedia/wikipedia", f"20231101.{lang}", split="train", streaming=True)
    # offset で記事の並びの先頭を読み飛ばすと、前に作った文章集と重ならない記事から取れる
    if offset:
        ds = ds.skip(offset)
    ds = ds.shuffle(seed=seed, buffer_size=50000)
    out = []
    for r in ds:
        t = r["text"].strip()
        if len(t) < min_chars:
            continue
        out.append(f"{r['title']}\n\n{t[:max_chars]}")
        if len(out) >= n:
            break
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-ja-wiki", type=int, default=12000)
    ap.add_argument("--n-en-wiki", type=int, default=5000)
    ap.add_argument("--n-code", type=int, default=3000)
    ap.add_argument("--n-math", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=20261209)
    ap.add_argument("--wiki-offset", type=int, default=0)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []

    rows += [{"domain": "ja_wiki", "text": t} for t in take_wiki("ja", a.n_ja_wiki, a.seed, 600, 2400, a.wiki_offset)]
    print("ja_wiki", sum(r["domain"] == "ja_wiki" for r in rows), flush=True)
    rows += [{"domain": "en_wiki", "text": t} for t in take_wiki("en", a.n_en_wiki, a.seed, 1200, 4500, a.wiki_offset)]
    print("en_wiki", sum(r["domain"] == "en_wiki" for r in rows), flush=True)

    code = load_dataset("codeparrot/codeparrot-clean-valid", split="train", streaming=True).shuffle(seed=a.seed, buffer_size=20000)
    n = 0
    for r in (code if a.n_code > 0 else []):
        c = r["content"]
        if 800 <= len(c) <= 12000:
            rows.append({"domain": "code", "text": c[:4500]})
            n += 1
            if n >= a.n_code:
                break
    print("code", n, flush=True)

    gsm = list(load_dataset("openai/gsm8k", "main", split="train"))
    rng.shuffle(gsm)
    for r in gsm[: a.n_math]:
        sol = r["answer"].replace("####", "The answer is")
        rows.append({"domain": "math", "text": f"Question: {r['question']}\nAnswer: {sol}"})
    print("math", min(a.n_math, len(gsm)), flush=True)

    rng.shuffle(rows)
    with (out / "corpus.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("total", len(rows))


if __name__ == "__main__":
    main()
