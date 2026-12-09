"""acc_build.py の問題に対する各モデルの回答（runner/run_gen.py の出力）を採点し、項目ごとの正答率を JSON で出す。

採点の決まり:
- jmmlu / mmlu: 回答の中で最初に現れた A〜D の記号を答えとみなす（指示は「記号 1 文字だけ」）。記号が無ければ不正解。
- gsm8k: 'The answer is' の後の数値、無ければ回答の最後の数値を、カンマを除いて正解と数値で比べる。
- mgsm_ja: 「答え」の後の数値、無ければ回答の最後の数値で、gsm8k と同じく比べる。
- humaneval: 回答の最初のコードブロックを取り出し、問題文（関数の宣言と説明文、補助関数を含む）の後に置いて
  関数を定義し直し、公式のテストを別プロセスで 20 秒まで実行する。例外なく終われば合格。
- ifeval: lm-eval の IFEval 判定器（lm_eval.tasks.ifeval.utils.process_results）で、問題単位の厳格判定と
  指示単位の厳格判定を数える。
途中で切れた回答（finish_reason が length）も数え、件数を別に出す。

使い方: python acc_score.py --gold gold_acc.jsonl --results results/<label>/acc_greedy.jsonl [--results ...]
"""
import argparse
import json
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

NUM_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def to_num(s: str):
    try:
        return float(s.replace(",", "").rstrip("."))
    except ValueError:
        return None


def pick_number(text: str, markers: list[str]):
    for m in markers:
        idx = text.rfind(m)
        if idx >= 0:
            nums = NUM_RE.findall(text[idx + len(m):])
            if nums:
                return to_num(nums[0])
    nums = NUM_RE.findall(text)
    return to_num(nums[-1]) if nums else None


def pick_letter(text: str):
    # 単独の記号だけを答えとして拾う（"Based on ..." の B のような英単語の頭文字を答えにしない）
    m = re.search(r"(?<![A-Za-z])[ABCD](?![A-Za-z])", text)
    return m.group(0) if m else None


def extract_code(text: str):
    m = re.search(r"```(?:python|py)?\s*\n(.*?)```", text, re.S)
    if m:
        return m.group(1)
    m = re.search(r"```(?:python|py)?\s*\n(.*)", text, re.S)
    return m.group(1) if m else text


def run_humaneval(g: dict, answer: str) -> bool:
    code = extract_code(answer)
    if f"def {g['entry_point']}" in code:
        program = g["prompt"] + "\n\n" + code
    else:
        program = g["prompt"] + code
    program += "\n\n" + g["test"] + f"\n\ncheck({g['entry_point']})\n"
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "prog.py"
        path.write_text(program, encoding="utf-8")
        try:
            r = subprocess.run([sys.executable, "-I", str(path)], cwd=td, capture_output=True, timeout=20)
            return r.returncode == 0
        except subprocess.TimeoutExpired:
            return False


def score(gold_path: str, result_path: str) -> dict:
    gold = {}
    for line in open(gold_path, encoding="utf-8"):
        g = json.loads(line)
        gold[g["id"]] = g
    rows = []
    for line in open(result_path, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        if "error" in r or r.get("prompt_id") not in gold:
            continue
        rows.append(r)

    per = {}

    def bump(task, ok, truncated):
        d = per.setdefault(task, {"n": 0, "ok": 0, "truncated": 0})
        d["n"] += 1
        d["ok"] += int(bool(ok))
        d["truncated"] += int(bool(truncated))

    he_jobs = []
    ifeval_strict_inst = [0, 0]
    ifeval_loose_prompt = 0
    if any(gold[r["prompt_id"]]["task"] == "ifeval" for r in rows):
        from lm_eval.tasks.ifeval.utils import process_results
    for r in rows:
        g = gold[r["prompt_id"]]
        ans = r.get("answer") or ""
        trunc = r.get("finish_reason") == "length"
        t = g["task"]
        if t in ("jmmlu", "mmlu"):
            bump(t, pick_letter(ans) == g["answer"], trunc)
        elif t == "gsm8k":
            v = pick_number(ans, ["The answer is", "the answer is", "answer is"])
            bump(t, v is not None and abs(v - to_num(g["answer"])) < 1e-6, trunc)
        elif t == "mgsm_ja":
            v = pick_number(ans, ["答え", "答"])
            bump(t, v is not None and abs(v - to_num(g["answer"])) < 1e-6, trunc)
        elif t == "humaneval":
            he_jobs.append((g, ans, trunc))
        elif t == "ifeval":
            res = process_results(g["doc"], [ans])
            bump(t, res["prompt_level_strict_acc"], trunc)
            ifeval_strict_inst[0] += sum(res["inst_level_strict_acc"])
            ifeval_strict_inst[1] += len(res["inst_level_strict_acc"])
            ifeval_loose_prompt += int(res["prompt_level_loose_acc"])
    with ThreadPoolExecutor(16) as ex:
        for (g, ans, trunc), ok in zip(he_jobs, ex.map(lambda j: run_humaneval(j[0], j[1]), he_jobs)):
            bump("humaneval", ok, trunc)

    out = {}
    for t, d in sorted(per.items()):
        out[t] = {"acc": round(d["ok"] / d["n"], 4), "ok": d["ok"], "n": d["n"], "truncated": d["truncated"]}
    if "ifeval" in out:
        out["ifeval"]["inst_strict_acc"] = round(ifeval_strict_inst[0] / max(1, ifeval_strict_inst[1]), 4)
        out["ifeval"]["prompt_loose_acc"] = round(ifeval_loose_prompt / out["ifeval"]["n"], 4)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", required=True)
    ap.add_argument("--results", action="append", required=True)
    a = ap.parse_args()
    print(json.dumps({Path(p).parent.name: score(a.gold, p) for p in a.results}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
