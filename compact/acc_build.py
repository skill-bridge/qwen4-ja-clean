"""混入以外の精度（知識・数学・コード・指示追従）を、元のモデル・35B 版・28B 版・GGUF 版で同じ物差しで測るための問題ファイルを作る。

測る項目と出典:
- jmmlu: 日本語の知識（nlp-waseda/JMMLU、56 科目・4 択）
- mmlu: 英語の知識（cais/mmlu の test、57 科目・4 択）
- gsm8k: 英語の算数文章題（openai/gsm8k の test）
- mgsm_ja: 日本語の算数文章題（juletxara/mgsm の ja）
- humaneval: Python のコード生成（openai/openai_humaneval、テストを実行して合否を見る）
- ifeval: 書式の指示を守れるか（google/IFEval、lm-eval の判定器で採点）

全モデルを思考なし・温度 0 で回す（runner/run_gen.py の greedy_nothink）。専門家を減らしたことによる差だけを見るため、
サンプリングの揺れを入れない。出力の長さは問題の種類ごとに max_tokens で縛り、温度 0 で繰り返しに入った回答が
文脈長いっぱいまで伸びて評価全体を止めないようにする。

出力: <out-dir>/prompts_acc.jsonl（run_gen.py の入力）と <out-dir>/gold_acc.jsonl（採点用の正解）。
"""
import argparse
import csv
import json
from pathlib import Path

from datasets import load_dataset

LETTERS = "ABCD"


def mc_block(question: str, choices: list[str]) -> str:
    return question.strip() + "\n" + "\n".join(f"{LETTERS[i]}. {c}" for i, c in enumerate(choices))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jmmlu-dir", required=True, help="JMMLU.zip を展開した JMMLU/test のパス")
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    prompts, gold = [], []

    def add(pid, task, content, max_tokens, g):
        prompts.append({"id": pid, "category": task, "expect": "acc", "max_tokens": max_tokens,
                        "messages": [{"role": "user", "content": content}]})
        gold.append({"id": pid, "task": task, **g})

    # 日本語の知識
    for f in sorted(Path(a.jmmlu_dir).glob("*.csv")):
        with f.open(encoding="utf-8-sig") as fh:
            for i, row in enumerate(csv.DictReader(fh)):
                q = mc_block(row["question"], [row[c] for c in LETTERS])
                add(f"jmmlu/{f.stem}/{i}", "jmmlu",
                    f"次の多肢選択問題の正しい答えを A、B、C、D から 1 つ選び、記号 1 文字だけで答えてください。\n\n{q}\n答え:",
                    16, {"answer": row["answer"].strip(), "subject": f.stem})

    # 英語の知識
    for i, r in enumerate(load_dataset("cais/mmlu", "all", split="test")):
        q = mc_block(r["question"], r["choices"])
        subj = r["subject"].replace("_", " ")
        add(f"mmlu/{r['subject']}/{i}", "mmlu",
            f"The following is a multiple choice question about {subj}. Answer with only the letter (A, B, C, or D) of the correct option.\n\n{q}\nAnswer:",
            16, {"answer": LETTERS[r["answer"]], "subject": r["subject"]})

    # 英語の算数
    for i, r in enumerate(load_dataset("openai/gsm8k", "main", split="test")):
        add(f"gsm8k/{i}", "gsm8k",
            "Solve the following math problem step by step. At the end, write the final answer as 'The answer is: <number>'.\n\n" + r["question"],
            2048, {"answer": r["answer"].split("####")[-1].strip()})

    # 日本語の算数
    for i, r in enumerate(load_dataset("juletxara/mgsm", "ja", split="test")):
        add(f"mgsm_ja/{i}", "mgsm_ja",
            "次の算数の問題を順を追って解いてください。最後に「答え: <数値>」の形で答えを書いてください。\n\n" + r["question"],
            2048, {"answer": str(r["answer_number"])})

    # コード
    for r in load_dataset("openai/openai_humaneval", split="test"):
        add(r["task_id"], "humaneval",
            "Complete the following Python function. Return the complete function (including the signature) in a single ```python code block, without explanations.\n\n```python\n"
            + r["prompt"] + "```",
            2048, {"prompt": r["prompt"], "test": r["test"], "entry_point": r["entry_point"]})

    # 指示追従
    for r in load_dataset("google/IFEval", split="train"):
        add(f"ifeval/{r['key']}", "ifeval", r["prompt"], 4096,
            {"doc": {"key": r["key"], "prompt": r["prompt"], "instruction_id_list": r["instruction_id_list"], "kwargs": r["kwargs"]}})

    with (out / "prompts_acc.jsonl").open("w", encoding="utf-8") as f:
        for p in prompts:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    with (out / "gold_acc.jsonl").open("w", encoding="utf-8") as f:
        for g in gold:
            f.write(json.dumps(g, ensure_ascii=False) + "\n")
    counts = {}
    for p in prompts:
        counts[p["category"]] = counts.get(p["category"], 0) + 1
    print(json.dumps(counts, ensure_ascii=False))


if __name__ == "__main__":
    main()
