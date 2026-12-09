"""llama-imatrix 較正用の日本語中心コーパス（日本語散文・実務文書・論理推論・コード・翻訳アンカー）を生成する。

評価セット（dev_prompts.jsonl / pfgen-bench）とは完全に分離された学習用 on-policy クリーン回答のみから抽出する。
英語中心の一般的な imatrix と異なり、日本語の助詞・敬語・漢字かな交じり表現およびコード/翻訳アンカーで発火する
チャネルの量子化誤差を重点的に最小化する。
"""
import argparse
import json
import random
import sys
from pathlib import Path

from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "p1"))
from prep_items import bytes_table  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tok", default="/home/ubuntu/work/qj/tokc")
    ap.add_argument("--events-onpolicy", default="/home/ubuntu/work/qj/p3/events_onpolicy_r2.jsonl")
    ap.add_argument("--events-r3", default="/home/ubuntu/work/qj/p3/events_r3.jsonl")
    ap.add_argument("--n-ja", type=int, default=140)
    ap.add_argument("--n-anc", type=int, default=40)
    ap.add_argument("--out", default="/home/ubuntu/work/imatrix_ja_clean.txt")
    a = ap.parse_args()

    rng = random.Random(7)
    tok = AutoTokenizer.from_pretrained(a.tok)
    tb = bytes_table(tok)

    onpol = [json.loads(l) for l in open(a.events_onpolicy, encoding="utf-8")]
    r3 = [json.loads(l) for l in open(a.events_r3, encoding="utf-8")]

    clean_ja = [r for r in onpol if not r.get("anchor") and not r.get("events")]
    anchors = [r for r in r3 if r.get("anchor")]
    rng.shuffle(clean_ja)
    rng.shuffle(anchors)

    samples = clean_ja[: a.n_ja] + anchors[: a.n_anc]
    rng.shuffle(samples)

    chunks = []
    for r in samples:
        s = tok.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        ans = b"".join(tb(i) for i in r["answer_ids"]).decode("utf-8", errors="ignore")
        chunks.append(s + ans + "<|im_end|>\n")

    full_text = "\n".join(chunks)
    Path(a.out).write_text(full_text, encoding="utf-8")
    print(f"Wrote {len(samples)} conversations ({len(full_text):,} chars) to {a.out}", flush=True)


if __name__ == "__main__":
    main()
