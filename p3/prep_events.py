"""Qwen4 自身の回答と判定から、蒸留に使う混入開始位置（events）と混入継続位置（span_interior）を抽出する。

prepare で判定用の入力を作り、vLLM で run_gen.py を実行する。
collect で回答と混入位置を結びつける。評価用の問題は両段階で除く。
思考あり（official_think）の回答にも対応し、思考末尾＋</think> を文脈に入れて最終回答部分だけを監督する。
また Qwen4 の自己判定が見落とした以下も確定的に回収する:
1. 文字種確定の混入（簡体字専用・繁体字専用・JIS外漢字・ハングル・キリル等）
2. カタカナ・ひらがな・漢字の直後に空白なしで連結する英小文字（インtranet・カップola 等のサブワード混入）
3. 仏語・西語等のアクセント付きラテン文字（×・÷ と中国語読解のピンインを除く）
4. Qwen4 自身の出力統計から得た中国語専用の共通漢字トークン（zh_penalties.json）
"""
import argparse
import json
import random
import re
import sys
from bisect import bisect_right
from collections import Counter
from pathlib import Path

from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "p1"))
from prep_items import SIMP, bytes_table  # noqa: E402
sys.path.insert(0, str(ROOT / "scorer"))
from charmix import char_cat  # noqa: E402

CODE = re.compile(
    r"```.*?(```|$)|`[^`\n]+`|https?://\S+|\$\$[\s\S]*?\$\$|\\\[[\s\S]*?\\\]|\\\(.*?\\\)|\$[^$\n]+\$|\\[A-Za-z]+(?:\{[^{}\n]*\})*|\]\([^)\n]+\)",
    re.S,
)
SUBWORD_JOIN = re.compile(r"[\u3040-\u309f\u30a0-\u30ff\u30fc\u4e00-\u9fff]([a-z]{2,})")
SAFE_UNITS = {
    "km", "cm", "mm", "kg", "mg", "ml", "ms", "ns", "hz", "khz", "mhz", "ghz",
    "kb", "mb", "gb", "tb", "px", "pt", "db", "ph", "vs", "ii", "iii", "iv",
}
INSTRUCTION = """日本語で答える課題の回答を校閲し、地の文に意図せず混ざった外国語を原文どおり抜き出してください。
日本語と共通の漢字だけの中国語（例: 可以、進行了）、不要な英単語、フランス語等の外国語文も含めます。
質問にある語、求められた引用・訳・例文、固有名詞、一般的な略語、コード、数式、URL は含めません。
各項目を {"text":"原文の部分文字列","lang":"zh"} の形式にし、lang は zh, en, ko, other のいずれかにしてください。
結果は {"spans":[...]} の JSON だけで返してください。混入がなければ {"spans":[]} を返してください。"""


def is_latin_ext(cp: int) -> bool:
    return 0x00C0 <= cp <= 0x024F and cp not in (0x00D7, 0x00F7)


def read_rows(path):
    with path.open(encoding="utf-8") as source:
        for line in source:
            line = line.strip()
            if line:
                yield json.loads(line)


def training_rows(root, dev, tok, max_context, configs, max_rows=0):
    excluded = {r["id"] for r in read_rows(dev)}
    prompts = {r["id"]: r for r in read_rows(ROOT / "bench/data/prompts.jsonl")}
    reserved = {
        json.dumps(p["messages"], sort_keys=True)
        for p in prompts.values()
        if p["id"] in excluded or p.get("holdout")
    }
    collected = []
    for config in configs:
        fpath = root / f"{config}.jsonl"
        if not fpath.exists():
            continue
        is_think = config in ("official_think", "v3card")
        for row in read_rows(fpath):
            if "error" in row or row["prompt_id"] in excluded or row["finish_reason"] != "stop":
                continue
            p = prompts.get(row["prompt_id"])
            if not p or p.get("holdout") or p.get("tools") or not row["answer"].strip():
                continue
            if p["source"] in {"wikipedia-ja", "ELYZA-tasks-100 (CC BY-SA 4.0)"}:
                continue
            if json.dumps(p["messages"], sort_keys=True) in reserved:
                continue
            if is_think:
                reasoning = row.get("reasoning") or ""
                r_ids = tok.encode(reasoning, add_special_tokens=False)
                r_tail = tok.decode(r_ids[-1400:], skip_special_tokens=False) if len(r_ids) > 1400 else reasoning
                pre = (
                    tok.apply_chat_template(
                        p["messages"], tokenize=False, add_generation_prompt=True, enable_thinking=True
                    )
                    + r_tail
                    + "</think>"
                )
            else:
                r_tail = ""
                pre = tok.apply_chat_template(
                    p["messages"], tokenize=False, add_generation_prompt=True, enable_thinking=False
                )
            room = max_context - len(tok.encode(pre, add_special_tokens=False))
            if room < 2:
                continue
            answer_ids = tok.encode(row["answer"], add_special_tokens=False)[:room]
            if len(answer_ids) < 2:
                continue
            item = {
                "key": row["key"],
                "category": p["category"],
                "expect": p["expect"],
                "messages": p["messages"],
                "answer_ids": answer_ids,
                "anchor": p["expect"] != "ja",
            }
            if is_think:
                item["thinking"] = True
                item["reasoning_tail"] = r_tail
            collected.append(item)
    if max_rows and len(collected) > max_rows:
        rng = random.Random(42)
        anchors = [x for x in collected if x["anchor"]]
        jas = [x for x in collected if not x["anchor"]]
        rng.shuffle(anchors)
        rng.shuffle(jas)
        n_anc = min(len(anchors), max(120, max_rows // 5))
        collected = anchors[:n_anc] + jas[: max_rows - n_anc]
    yield from collected


def read_labels(paths):
    labels = {}
    for path in paths:
        if not path.exists():
            continue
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


def extract_events(answer, starts, spans, prompt_text, answer_ids, token_bytes, zh_pen_ids, category=""):
    exemptions = [m.span() for m in CODE.finditer(answer)]
    events = {}
    interior = set()

    def is_exempt_char(c0, c1):
        return any(x < c1 and c0 < y for x, y in exemptions)

    def add_char_span(c0, c1, word_kind):
        b0 = len(answer[:c0].encode("utf-8"))
        b1 = max(b0, len(answer[:c1].encode("utf-8")) - 1)
        k0 = max(0, bisect_right(starts, b0) - 1)
        k1 = max(k0, bisect_right(starts, b1) - 1)
        if k0 not in interior:
            events[k0] = [k0, word_kind]
        for k in range(k0 + 1, k1 + 1):
            if k not in events:
                interior.add(k)

    for span in spans:
        if not isinstance(span, dict) or not isinstance(span.get("text"), str):
            continue
        word, kind = span["text"].strip(), span.get("lang")
        if not word or kind not in {"zh", "en", "ko", "other"}:
            continue
        start = answer.find(word)
        while start >= 0:
            end = start + len(word)
            if not is_exempt_char(start, end):
                if kind == "zh":
                    word_kind = "zh_simp" if any(ord(c) in SIMP for c in word) else "zh_common"
                else:
                    word_kind = kind
                add_char_span(start, end, word_kind)
            start = answer.find(word, end)

    # 自己判定が見落とした確定的な他言語文字＋アクセント付きラテン文字を回収する
    prompt_chars = set(prompt_text)
    allow_pinyin = category == "oversuppress_read"
    i = 0
    n = len(answer)
    while i < n:
        ch = answer[i]
        cp = ord(ch)
        cc = None if ch in prompt_chars else char_cat(cp)
        if cc is None and not allow_pinyin and ch not in prompt_chars and is_latin_ext(cp):
            cc = "latin_ext"
        if cc is None or is_exempt_char(i, i + 1):
            i += 1
            continue
        j = i + 1
        while j < n:
            ch2 = answer[j]
            cp2 = ord(ch2)
            cc2 = None if ch2 in prompt_chars else char_cat(cp2)
            if cc2 is None and not allow_pinyin and ch2 not in prompt_chars and is_latin_ext(cp2):
                cc2 = "latin_ext"
            if cc2 is None or is_exempt_char(j, j + 1):
                break
            j += 1
        kind = (
            "ko"
            if cc == "hangul"
            else "zh_simp"
            if cc in ("zh_simp", "zh_simplified_only", "zh_traditional_only", "cjk_non_jis_other")
            else "other"
        )
        add_char_span(i, j, kind)
        i = j

    # カタカナ・ひらがな・漢字の直後に空白なしでつながる英小文字（インtranet・カップola 等）を回収する
    prompt_lower = prompt_text.lower()
    for m in SUBWORD_JOIN.finditer(answer):
        w = m.group(1)
        c0, c1 = m.start(1), m.end(1)
        if w in SAFE_UNITS or w in prompt_lower or is_exempt_char(c0, c1):
            continue
        add_char_span(c0, c1, "en_subword")

    # Qwen4 出力統計に基づく中国語専用 JIS 漢字トークンの見落としを回収する
    if zh_pen_ids:
        byte_exempt = [
            (len(answer[:x].encode("utf-8")), len(answer[:y].encode("utf-8"))) for x, y in exemptions
        ]
        for k, tid in enumerate(answer_ids):
            if tid not in zh_pen_ids or k in events or k in interior:
                continue
            b0 = starts[k]
            b1 = b0 + len(token_bytes(tid))
            if any(x < b1 and b0 < y for x, y in byte_exempt):
                continue
            s = token_bytes(tid).decode("utf-8", errors="ignore").strip()
            if s and s not in prompt_text:
                events[k] = [k, "zh_common"]

    interior -= set(events)
    return sorted(events.values()), sorted(interior)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("prepare", "collect"))
    parser.add_argument("--tok", required=True)
    parser.add_argument("--answers", type=Path, required=True)
    parser.add_argument("--configs", default="official_nothink_pp15,official_nothink_pp0")
    parser.add_argument("--max-rows", type=int, default=0)
    parser.add_argument("--dev", type=Path, default=ROOT / "p3/dev_prompts.jsonl")
    parser.add_argument("--max-context", type=int, default=4096)
    parser.add_argument("--labels", type=str, default="")
    parser.add_argument("--zh-penalties", type=Path, default=ROOT / "p3/zh_penalties.json")
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    if a.mode == "collect" and not a.labels:
        parser.error("collect には --labels が必要")
    tok = AutoTokenizer.from_pretrained(a.tok)
    token_bytes = bytes_table(tok)
    label_paths = [Path(x) for x in a.labels.split(",") if x.strip()] if a.labels else []
    labels = read_labels(label_paths)
    zh_pen_ids = set()
    if a.mode == "collect" and a.zh_penalties and a.zh_penalties.exists():
        zd = json.loads(a.zh_penalties.read_text(encoding="utf-8"))
        zh_pen_ids = {int(k) for k, v in zd.get("penalties", {}).items() if float(v) >= 4.1}
    configs = tuple(c.strip() for c in a.configs.split(",") if c.strip())
    counts = Counter()
    with a.out.open("w", encoding="utf-8") as dest:
        for row in training_rows(a.answers, a.dev, tok, a.max_context, configs, max_rows=a.max_rows):
            if row["anchor"]:
                if a.mode == "collect":
                    dest.write(json.dumps(row, ensure_ascii=False) + "\n")
                    counts["anchor"] += 1
                continue
            try:
                parts = [token_bytes(i) for i in row["answer_ids"]]
            except KeyError:
                counts["不正なトークン"] += 1
                continue
            answer = b"".join(parts).decode("utf-8", errors="ignore")
            if a.mode == "prepare":
                context = json.dumps({"課題": row["messages"], "回答": answer}, ensure_ascii=False)
                prompt = {
                    "id": row["key"],
                    "category": row["category"],
                    "expect": "ja",
                    "response_format": {"type": "json_object"},
                    "messages": [
                        {"role": "system", "content": INSTRUCTION},
                        {"role": "user", "content": context},
                    ],
                }
                dest.write(json.dumps(prompt, ensure_ascii=False) + "\n")
                counts["判定対象"] += 1
                continue
            if row["key"] not in labels:
                counts["判定なし"] += 1
                continue
            starts, offset = [], 0
            for part in parts:
                starts.append(offset)
                offset += len(part)
            ptxt = "\n".join(m["content"] for m in row["messages"] if isinstance(m.get("content"), str))
            evs, interior = extract_events(
                answer, starts, labels[row["key"]], ptxt, row["answer_ids"], token_bytes, zh_pen_ids, row["category"]
            )
            row["events"] = evs
            row["span_interior"] = interior
            dest.write(json.dumps(row, ensure_ascii=False) + "\n")
            counts["混入あり" if evs else "混入なし"] += 1
            counts["混入箇所"] += len(evs)
            counts["継続除外トークン"] += len(interior)
    print(dict(counts))


if __name__ == "__main__":
    main()
