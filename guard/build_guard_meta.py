"""推論時文字種・サブワード連結ガード（設計 5.C）用の前計算テーブルを作る。

vLLM のフロントエンド検証プロセスはインポート時に torch や CUDA の初期化を禁止するため、
語彙ごとの文字種マスク・末尾和文判定・デコード文字列を JSON に前計算しておく。

使い方:
  python guard/build_guard_meta.py --tok tokc --classes p1/token_class.json --out guard/guard_meta.json
"""
import argparse
import json
import re
import sys
from pathlib import Path

from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "p1"))
from prep_items import bytes_table  # noqa: E402
from token_classes import is_han  # noqa: E402

NOSPACE_LOWER = re.compile(r"^[a-z]{2,}$")
LATEX_CMD = re.compile(r"^\s*\\[A-Za-z]+\s*$")
SAFE_UNITS = {
    "km", "cm", "mm", "kg", "mg", "ml", "ms", "ns", "hz", "khz", "mhz", "ghz",
    "kb", "mb", "gb", "tb", "px", "pt", "db", "ph", "vs", "ii", "iii", "iv",
}


def is_ja_word_char(ch: str) -> bool:
    cp = ord(ch)
    return 0x3040 <= cp <= 0x30FF or 0x31F0 <= cp <= 0x31FF or is_han(cp)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tok", required=True)
    ap.add_argument("--classes", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(a.tok)
    tb = bytes_table(tok)
    cd = json.loads(a.classes.read_text(encoding="utf-8"))
    names = cd["names"]
    cls = cd["cls"]
    V = len(cls)

    think_end_ids = tok.encode("</think>", add_special_tokens=False)
    assert len(think_end_ids) == 1, f"unexpected </think> ids: {think_end_ids}"
    think_end_id = think_end_ids[0]

    zh_set = {names.index("zh_simp"), names.index("zh_trad"), names.index("han_other")}
    ko_set = {names.index("hangul"), names.index("part_hangul")}
    other_set = {names.index("script_other")}
    lower_idx = names.index("latin_lower")

    zh_bad_ids = []
    ko_bad_ids = []
    other_bad_ids = []
    nospace_latin_ids = []
    ends_ja_ids = []
    tok_strings = [""] * V

    special = set(tok.all_special_ids) | set(int(k) for k in getattr(tok, "added_tokens_decoder", {}))
    for tid in range(V):
        c = cls[tid]
        if c in zh_set:
            zh_bad_ids.append(tid)
        elif c in ko_set:
            ko_bad_ids.append(tid)
        elif c in other_set:
            other_bad_ids.append(tid)
        if tid in special or tid >= len(tok):
            continue
        try:
            s = tb(tid).decode("utf-8")
        except Exception:
            continue
        tok_strings[tid] = s
        if s and is_ja_word_char(s[-1]):
            ends_ja_ids.append(tid)
        if c == lower_idx and not LATEX_CMD.match(s) and s.strip().lower() not in SAFE_UNITS:
            if NOSPACE_LOWER.match(s):
                nospace_latin_ids.append(tid)

    a.out.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "vocab_size": V,
        "think_end_id": think_end_id,
        "zh_bad_ids": zh_bad_ids,
        "ko_bad_ids": ko_bad_ids,
        "other_bad_ids": other_bad_ids,
        "nospace_latin_ids": nospace_latin_ids,
        "ends_ja_ids": ends_ja_ids,
        "tok_strings": tok_strings,
    }
    a.out.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    print(
        f"Saved {a.out}: V={V}, think_end_id={think_end_id}, zh={len(zh_bad_ids)}, ko={len(ko_bad_ids)}, "
        f"other={len(other_bad_ids)}, nospace_latin={len(nospace_latin_ids)}, ends_ja={len(ends_ja_ids)}"
    )


if __name__ == "__main__":
    main()
