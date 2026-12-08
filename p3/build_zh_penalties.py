"""Qwen4 自身の中国語出力と混入のない日本語文から、JIS漢字（jis12/jis34）の範囲に含まれる中国語専用トークンの罰を計算する（設計 4.1・5.A）。

評価用（dev_prompts.jsonl・holdout）および共有条件のあるデータ（wikipedia-ja・ELYZA）は集計から完全に除外する。
BPE 境界の違い（例: 「明確」と「明確に」）で日本語の語を誤って罰しないよう、トークン ID の一致だけでなく、
混入のない日本語文（部分文字列）に 1 度でも現れた文字列はすべて除外する。

使い方:
  python p3/build_zh_penalties.py --tok tokc --answers results/base --labels p3/self_labels.jsonl \
      --classes p1/token_class.json --out p3/zh_penalties.json
"""
import argparse
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "p1"))
from prep_items import bytes_table  # noqa: E402
from token_classes import is_han  # noqa: E402
sys.path.insert(0, str(ROOT / "scorer"))
from charmix import JA_CATS, char_cat, score_row  # noqa: E402

SENT_SPLIT = re.compile(r"[。！？!?\n]+")


def read_rows(path: Path):
    if not path.exists():
        return
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def read_labels(path: Path) -> dict[str, list]:
    labels = {}
    for row in read_rows(path):
        if row.get("finish_reason") != "stop":
            continue
        text = row["answer"].strip()
        if text.startswith("```") and text.endswith("```"):
            text = text.partition("\n")[2][:-3].strip()
        try:
            spans = json.loads(text)["spans"]
        except (ValueError, KeyError, TypeError):
            continue
        if isinstance(spans, list):
            labels[row["prompt_id"]] = spans
    return labels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tok", required=True)
    ap.add_argument("--answers", type=Path, required=True)
    ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument("--classes", type=Path, required=True)
    ap.add_argument("--dev", type=Path, default=ROOT / "p3/dev_prompts.jsonl")
    ap.add_argument("--min-zh", type=int, default=3)
    ap.add_argument("--min-log-odds", type=float, default=3.5)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(a.tok)
    tb = bytes_table(tok)
    cd = json.loads(a.classes.read_text(encoding="utf-8"))
    names = cd["names"]
    cls = cd["cls"]
    jis_set = {names.index("jis12"), names.index("jis34")}

    excluded = {r["id"] for r in read_rows(a.dev)}
    prompts = {r["id"]: r for r in read_rows(ROOT / "bench/data/prompts.jsonl")}
    reserved = {
        json.dumps(p["messages"], sort_keys=True)
        for p in prompts.values()
        if p["id"] in excluded or p.get("holdout")
    }
    labels = read_labels(a.labels)

    zh_counts = Counter()
    ja_counts = Counter()
    clean_ja_chunks = []
    n_zh_toks = 0
    n_ja_toks = 0

    for cfg in ("official_nothink_pp15", "official_nothink_pp0", "official_think", "v3card"):
        for row in read_rows(a.answers / f"{cfg}.jsonl"):
            if "error" in row or row.get("finish_reason") != "stop":
                continue
            pid = row["prompt_id"]
            if pid in excluded:
                continue
            p = prompts.get(pid)
            if not p or p.get("holdout") or p.get("tools"):
                continue
            if p["source"] in {"wikipedia-ja", "ELYZA-tasks-100 (CC BY-SA 4.0)"}:
                continue
            if json.dumps(p["messages"], sort_keys=True) in reserved:
                continue
            ans = row.get("answer") or ""
            if not ans.strip():
                continue
            ex = p["expect"]
            if ex in ("zh", "target_zh"):
                ids = tok.encode(ans, add_special_tokens=False)
                zh_counts.update(ids)
                n_zh_toks += len(ids)
            elif ex == "ja" and cfg in ("official_nothink_pp15", "official_nothink_pp0"):
                sp = labels.get(row["key"])
                if sp is None:
                    continue
                if len(sp) == 0:
                    sc = score_row(row)["no_code"]
                    if not any(sc.get(c, 0) > 0 for c in JA_CATS):
                        ids = tok.encode(ans, add_special_tokens=False)
                        ja_counts.update(ids)
                        n_ja_toks += len(ids)
                        clean_ja_chunks.append(ans)
                else:
                    bad_texts = [
                        s["text"].strip()
                        for s in sp
                        if isinstance(s, dict) and isinstance(s.get("text"), str) and s["text"].strip()
                    ]
                    for s in sp:
                        if isinstance(s, dict) and s.get("lang") == "zh" and isinstance(s.get("text"), str):
                            t = s["text"].strip()
                            if t:
                                ids = tok.encode(t, add_special_tokens=False)
                                zh_counts.update(ids)
                                n_zh_toks += len(ids)
                    # 混入区間を含まない純和文の文も日本語語彙の保護に使う
                    for sent in SENT_SPLIT.split(ans):
                        if not sent:
                            continue
                        if any(bt in sent for bt in bad_texts):
                            continue
                        if any(char_cat(ord(ch)) is not None for ch in sent):
                            continue
                        if any("\u3040" <= ch <= "\u30ff" for ch in sent):
                            clean_ja_chunks.append(sent)

    clean_ja_blob = "\n".join(clean_ja_chunks)
    penalties = {}
    details = []
    for tid, c_zh in zh_counts.items():
        if c_zh < a.min_zh or tid >= len(cls) or cls[tid] not in jis_set:
            continue
        if ja_counts[tid] > 0:
            continue
        try:
            s = tb(tid).decode("utf-8")
        except Exception:
            continue
        st = s.strip()
        if len(st) < 2 or not all(is_han(ord(ch)) for ch in st):
            continue
        if st in clean_ja_blob:
            continue
        p_zh = c_zh / max(1, n_zh_toks)
        p_ja = 0.25 / max(1, n_ja_toks)
        log_odds = math.log(p_zh / p_ja)
        if log_odds < a.min_log_odds:
            continue
        pen = round(min(4.5, max(2.2, 0.75 * log_odds)), 3)
        penalties[str(tid)] = pen
        details.append((c_zh, log_odds, pen, tid, st))

    details.sort(reverse=True)
    a.out.write_text(
        json.dumps(
            {
                "n_zh_tokens": n_zh_toks,
                "n_clean_ja_tokens": n_ja_toks,
                "clean_ja_chars": len(clean_ja_blob),
                "count": len(penalties),
                "penalties": penalties,
            },
            ensure_ascii=False,
            indent=1,
        ),
        encoding="utf-8",
    )
    print(f"n_zh_toks={n_zh_toks}, n_clean_ja_toks={n_ja_toks}, clean_ja_chars={len(clean_ja_blob)}, selected={len(penalties)}")
    print("Top 80 pure-Chinese JIS tokens:", [(st, c_zh, pen) for c_zh, _, pen, _, st in details[:80]])


if __name__ == "__main__":
    main()
