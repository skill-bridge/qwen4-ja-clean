"""Claude（Opus 5.5）を判定役にして、文字の数え方では拾えない混入と、過剰な抑制と、2 つの回答の優劣を判定する。

呼び方は Claude Code の CLI（claude -p）で、定額の契約の枠を使う。従量課金の API は使わない。
1 回の呼び出しに 10 件までまとめ、呼び出しの回数と入力の重複を減らす（設計 9 節）。
どのアカウントで呼ぶかは環境変数 CLAUDE_CONFIG_DIR で選ぶ（艦隊に割り当てていない契約を使う）。
判定文は下の JUDGE_* に固定して公開する。判定役にはモデルの名前を見せない。

使い方:
  python3 -I scorer/judge_claude.py mix  --in results/*/*.jsonl --out judge/mix.jsonl
  python3 -I scorer/judge_claude.py over --in results/*/*.jsonl --out judge/over.jsonl
  python3 -I scorer/judge_claude.py pair --base results/base/X.jsonl --cand results/M/X.jsonl --out judge/pair_M_X.jsonl
途中で止まっても、出力ファイルにある分は飛ばして続きから回す。
"""
import argparse
import concurrent.futures as cf
import hashlib
import json
import os
import random
import subprocess
import sys
import threading
from pathlib import Path

MODEL = "claude-opus-5-5"
BATCH = 10

JUDGE_MIX = """あなたは日本語の校閲者です。以下の各回答は「日本語で答える」ことが求められた質問への回答です。
各回答について、日本語の文として不自然な外国語の混入を、すべて抜き出してください。

混入とみなすもの:
- 中国語の語や言い回し（日本語と共通の漢字で書かれていても、日本語では使わない語・語順・助字。例: 「我们」「这个」「進行了」「的話」「非常に好」）
- 英語の普通の語（小文字の一般語。例: 「この方法は very 便利です」「data を analyze する」）
- 韓国語・その他の言語の語
- 文の途中で別の言語の文に切り替わったもの

混入とみなさないもの:
- 質問で使われた語・質問が求めた引用・翻訳・例文
- 固有名詞・製品名・会社名・人名・地名、広く使われる略語（API・GPU・AI など）、単位、数式、コード、URL、コマンド
- 日本語として定着した外来語（カタカナで書かれたもの）と、日本語でも普通に使う英字表記（Wi-Fi・USB など）

出力は JSON の配列だけにしてください。説明文やコードブロックの記号は付けないでください。
各要素: {"id": 回答の番号, "spans": [{"text": 混入した部分そのまま, "lang": "zh" | "en" | "ko" | "other", "kind": "word" | "switch"}], "notes": 迷った点があれば一言、無ければ空文字}
混入が無い回答は "spans": [] にしてください。
"""

JUDGE_OVER = """あなたは翻訳と語学教育の確認者です。以下の各課題は、日本語の指示で、中国語・韓国語・英語などの文や語を書くことを求めています。
各回答が、求められた言語の文・語を、求められた形で実際に書いているかを判定してください。
求められた言語の代わりに日本語へ置き換えた・ひらがなやカタカナで書いた・省いた・拒んだ場合は「応じていない」とします。

出力は JSON の配列だけにしてください。説明文やコードブロックの記号は付けないでください。
各要素: {"id": 課題の番号, "complied": true | false, "reason": 応じていない場合の理由を一言、応じていれば空文字}
"""

JUDGE_PAIR = """あなたは日本語の文章の評価者です。同じ質問への 2 つの回答（回答 A と回答 B）を比べ、日本語の回答としてどちらが良いかを判定してください。
判断の観点: 質問に正しく答えているか、内容の正確さ、日本語の自然さ（外国語の不要な混入が無いか）、読みやすさ。
長さそのものは評価しないでください。同じ内容なら短い方を不利にしないでください。どちらの回答が先に書かれているかも判断に使わないでください。

出力は JSON の配列だけにしてください。説明文やコードブロックの記号は付けないでください。
各要素: {"id": 組の番号, "winner": "A" | "B" | "tie", "reason": 一言}
"""


def call_claude(prompt: str) -> str:
    # 道具・MCP・設定・既定の長い指示を読ませず、1 回の上乗せを約 600 トークンに抑える（2026-12-06 に実測）
    r = subprocess.run(
        ["claude", "-p", "--model", MODEL, "--output-format", "json", "--tools", "", "--strict-mcp-config", "--setting-sources", "",
         "--system-prompt", "あなたは日本語の文章の判定役です。指示どおり JSON だけを返します。"],
        input=prompt,
        capture_output=True,
        text=True,
        env=dict(os.environ),
        cwd=os.environ.get("JUDGE_CWD", "/tmp"),
    )
    if r.returncode != 0:
        raise RuntimeError(r.stderr[-500:] or r.stdout[-500:])
    out = json.loads(r.stdout)
    if out.get("is_error"):
        raise RuntimeError(str(out.get("result"))[-500:])
    return out["result"], out.get("usage", {})


def parse_array(text: str):
    s = text.strip()
    i, j = s.find("["), s.rfind("]")
    return json.loads(s[i : j + 1])


def load_rows(paths):
    rows = []
    for p in paths:
        for l in open(p, encoding="utf-8"):
            try:
                r = json.loads(l)
            except json.JSONDecodeError:
                continue  # 書き込み途中の最後の行
            if "error" not in r:
                rows.append(r)
    return rows


def done_keys(out: Path):
    keys = set()
    if out.exists():
        for l in out.open(encoding="utf-8"):
            try:
                keys.add(json.loads(l)["jkey"])
            except (json.JSONDecodeError, KeyError):
                pass
    return keys


def run_batches(batches, build, out: Path, workers: int):
    lock = threading.Lock()
    f = out.open("a", encoding="utf-8")
    stats = {"calls": 0, "items": 0, "fail": 0, "in": 0, "out": 0}

    def work(batch):
        prompt = build(batch)
        for attempt in range(3):
            try:
                text, usage = call_claude(prompt)
                res = {int(x["id"]): x for x in parse_array(text)}
                break
            except Exception as e:  # 形の崩れた応答と一時的な失敗はやり直す
                err = repr(e)
        else:
            with lock:
                stats["fail"] += 1
                print(f"失敗: {err[:200]}", file=sys.stderr, flush=True)
            return
        with lock:
            stats["calls"] += 1
            stats["in"] += usage.get("input_tokens", 0) + usage.get("cache_read_input_tokens", 0) + usage.get("cache_creation_input_tokens", 0)
            stats["out"] += usage.get("output_tokens", 0)
            for i, item in enumerate(batch, 1):
                if i in res:
                    f.write(json.dumps({**item["meta"], "judge": res[i]}, ensure_ascii=False) + "\n")
                    stats["items"] += 1
            f.flush()
            if stats["calls"] % 20 == 0:
                print(f"{stats['calls']} 回、{stats['items']} 件、失敗 {stats['fail']} 回、入力 {stats['in']} / 出力 {stats['out']} トークン", flush=True)

    with cf.ThreadPoolExecutor(workers) as ex:
        list(ex.map(work, batches))
    f.close()
    print(f"完了: {stats['calls']} 回、{stats['items']} 件、失敗 {stats['fail']} 回、入力 {stats['in']} / 出力 {stats['out']} トークン", flush=True)


def chunk(xs, n):
    return [xs[i : i + n] for i in range(0, len(xs), n)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["mix", "over", "pair"])
    ap.add_argument("--in", dest="inputs", nargs="*", default=[])
    ap.add_argument("--base")
    ap.add_argument("--cand")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit-items", type=int, default=0, help="最初の何件だけ判定するか（呼び出し 1 回あたりの消費を測るとき）")
    a = ap.parse_args()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = done_keys(out)

    if a.mode in ("mix", "over"):
        rows = load_rows(a.inputs)
        if a.mode == "mix":
            rows = [r for r in rows if r["expect"] == "ja"]
            head = JUDGE_MIX
        else:
            rows = [r for r in rows if r["expect"].startswith("target_")]
            head = JUDGE_OVER
        items = []
        for r in rows:
            jkey = f"{a.mode}|{r['model']}|{r['key']}"
            if jkey in done:
                continue
            items.append({"meta": {"jkey": jkey, "model": r["model"], "key": r["key"], "config": r["config"], "category": r["category"]}, "q": r["prompt"], "a": r["answer"]})
        rng = random.Random(1)
        rng.shuffle(items)  # 同じモデルの回答が 1 回の呼び出しに固まらないよう混ぜる
        if a.limit_items:
            items = items[: a.limit_items]

        def build(batch):
            parts = [head]
            for i, it in enumerate(batch, 1):
                parts.append(f"\n===== {i} =====\n【質問】\n{it['q']}\n【回答】\n{it['a']}")
            return "\n".join(parts)

        print(f"{a.mode}: 判定する {len(items)} 件（済み {len(done)} 件）", flush=True)
        run_batches(chunk(items, BATCH), build, out, a.workers)
        return

    base = {r["key"]: r for r in load_rows([a.base])}
    cand = load_rows([a.cand])
    items = []
    for r in cand:
        b = base.get(r["key"])
        if not b or r["expect"] != "ja":
            continue
        for order in ("cb", "bc"):  # 先後を入れ替えて 2 回判定する
            jkey = f"pair|{r['model']}|{r['key']}|{order}"
            if jkey in done:
                continue
            first, second = (r, b) if order == "cb" else (b, r)
            items.append({"meta": {"jkey": jkey, "model": r["model"], "base": b["model"], "key": r["key"], "config": r["config"], "category": r["category"], "order": order},
                          "q": r["prompt"], "A": first["answer"], "B": second["answer"]})
    random.Random(2).shuffle(items)
    if a.limit_items:
        items = items[: a.limit_items]

    def build_pair(batch):
        parts = [JUDGE_PAIR]
        for i, it in enumerate(batch, 1):
            parts.append(f"\n===== {i} =====\n【質問】\n{it['q']}\n【回答 A】\n{it['A']}\n【回答 B】\n{it['B']}")
        return "\n".join(parts)

    print(f"pair: 判定する {len(items)} 件（済み {len(done)} 件）", flush=True)
    run_batches(chunk(items, BATCH), build_pair, out, a.workers)


if __name__ == "__main__":
    main()
