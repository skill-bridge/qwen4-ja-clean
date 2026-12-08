"""文字の混入を機械で数える採点器。

入力は生成結果の JSONL（runner/run_gen.py の出力）。1 行が 1 回答で、少なくとも
model・config・prompt_id・category・expect・prompt・answer・reasoning・finish_reason を持つ。

数え方:
- 対象は最終回答（answer）。思考（reasoning）は縛らない設計なので、別に数えて参考に出す。
- プロンプトに現れた文字は数えない。引用・翻訳の課題で、求められた字を混入と数えないため。
- コードブロック（``` で囲まれた所）は数えない区分と数える区分の両方を出す。
- 日本語で答える課題（expect=ja）: ハングル・簡体字専用・繁体字専用・JIS 外のその他の漢字・
  注音・その他の文字（キリル・タイ・アラビア・デーヴァナーガリー・ヘブライ）を区分ごとに数える。
- 中国語・韓国語・英語で答える課題（expect=zh/ko/en）: 逆向きの混入として、
  かな（ひらがな・カタカナ）と、韓国語・英語の課題ではハングル以外・ラテン以外の字を数える。

率の出し方:
- 応答単位の率は Wilson の 95% 信頼区間を付ける。
- 1,000 字あたりの率は、ポアソンの片側 95% 上限を付ける。
"""
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "bench" / "data" / "charclass.json"
_cc = json.loads(DATA.read_text(encoding="utf-8"))
SIMP = set(_cc["zh_simplified_only"])
TRAD = set(_cc["zh_traditional_only"])
OTHER_CJK = set(_cc["cjk_non_jis_other"])

CODE_BLOCK = re.compile(r"```.*?(```|$)", re.S)

# 逆向きの課題のうち、日本語の語彙の学び方を尋ねるもの（bench/build_prompts.py のひな形の書き出し）
LEARN_JA_PREFIXES = ("我在学日语。", "일본어를 공부하고 있어요.", "I am learning Japanese.")

JA_CATS = ["hangul", "zh_simplified_only", "zh_traditional_only", "cjk_non_jis_other", "bopomofo", "other_script"]


def char_cat(cp: int) -> str | None:
    if 0xAC00 <= cp <= 0xD7AF or 0x1100 <= cp <= 0x11FF or 0x3130 <= cp <= 0x318F or 0xA960 <= cp <= 0xA97F or 0xD7B0 <= cp <= 0xD7FF:
        return "hangul"
    if cp in SIMP:
        return "zh_simplified_only"
    if cp in TRAD:
        return "zh_traditional_only"
    if cp in OTHER_CJK:
        return "cjk_non_jis_other"
    if 0x3100 <= cp <= 0x312F or 0x31A0 <= cp <= 0x31BF:
        return "bopomofo"
    if (
        0x0400 <= cp <= 0x052F  # キリル
        or 0x0E00 <= cp <= 0x0E7F  # タイ
        or 0x0600 <= cp <= 0x06FF  # アラビア
        or 0x0900 <= cp <= 0x097F  # デーヴァナーガリー
        or 0x0590 <= cp <= 0x05FF  # ヘブライ
        or 0x0E80 <= cp <= 0x0EFF  # ラオ
        or 0x1780 <= cp <= 0x17FF  # クメール
    ):
        return "other_script"
    return None


def is_kana(cp: int) -> bool:
    return 0x3040 <= cp <= 0x309F or 0x30A0 <= cp <= 0x30FF or 0x31F0 <= cp <= 0x31FF


def is_han(cp: int) -> bool:
    return 0x4E00 <= cp <= 0x9FFF or 0x3400 <= cp <= 0x4DBF or 0x20000 <= cp <= 0x323AF


def is_latin_letter(cp: int) -> bool:
    return (0x41 <= cp <= 0x5A) or (0x61 <= cp <= 0x7A)


def count_text(text: str, prompt: str, expect: str) -> dict:
    allowed = set(prompt)
    res = defaultdict(int)
    for ch in text:
        if ch in allowed or ch.isspace():
            continue
        cp = ord(ch)
        res["chars"] += 1
        if expect == "ja":
            c = char_cat(cp)
            if c:
                res[c] += 1
        else:
            if is_kana(cp):
                res["kana"] += 1
            if expect in ("ko", "en") and is_han(cp):
                res["han"] += 1
            if expect in ("zh", "en") and char_cat(cp) == "hangul":
                res["hangul"] += 1
            if expect in ("zh", "ko") and is_latin_letter(cp):
                res["latin"] += 1
    return dict(res)


def score_row(row: dict) -> dict:
    expect = row.get("expect", "ja")
    answer = row.get("answer") or ""
    prompt = row.get("prompt") or ""
    no_code = CODE_BLOCK.sub("", answer)
    out = {
        "all": count_text(answer, prompt, expect),
        "no_code": count_text(no_code, prompt, expect),
        "reasoning": count_text(row.get("reasoning") or "", prompt, expect),
    }
    out["truncated"] = row.get("finish_reason") == "length"
    out["empty_answer"] = not answer.strip()
    out["repetition"] = has_repetition(no_code)  # 生成の暴走（同じ文が 5 回以上）。コードは除く
    return out


def has_repetition(text: str, n: int = 5) -> bool:
    # 表の区切り線や記号だけの行は数えない（文字が 12 字以上ある文だけを比べる）
    sents = [s.strip() for s in re.split(r"[。！？!?\n]", text) if sum(ch.isalnum() for ch in s) >= 12]
    seen = defaultdict(int)
    for s in sents:
        seen[s] += 1
        if seen[s] >= n:
            return True
    return False


def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return (None, None, None)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (p, max(0.0, c - h), min(1.0, c + h))


def poisson_upper(k: int, conf: float = 0.95) -> float:
    # 片側上限: k 件観測のときの平均の上限（カイ二乗の近似を使わず二分探索）
    lo, hi = float(k), float(k) * 3 + 10
    target = 1 - conf
    for _ in range(100):
        mid = (lo + hi) / 2
        s, term = 0.0, math.exp(-mid)
        for i in range(k + 1):
            s += term
            term *= mid / (i + 1)
        if s > target:
            lo = mid
        else:
            hi = mid
    return hi


def aggregate(rows):
    groups = defaultdict(list)
    for r in rows:
        if "error" in r or r.get("expect", "ja").startswith("target_"):
            continue  # 過剰な抑制の課題は Claude の判定で測る（judge_claude.py over）
        if r.get("expect") in ("zh", "ko", "en") and (r.get("prompt") or "").startswith(LEARN_JA_PREFIXES):
            continue  # 日本語の語彙の学び方を尋ねる逆向きの課題は、答えに日本語が入るのが正しいので数えない
        groups[(r["model"], r["config"], r.get("expect", "ja"))].append(r)
    report = []
    for (model, config, expect), rs in sorted(groups.items()):
        n = len(rs)
        scored = [score_row(r) for r in rs]
        cats = JA_CATS if expect == "ja" else ["kana", "han", "hangul", "latin"]
        line = {"model": model, "config": config, "expect": expect, "n": n}
        any_k = 0
        chars = sum(s["no_code"].get("chars", 0) for s in scored)
        line["chars_no_code"] = chars
        for c in cats:
            k = sum(1 for s in scored if s["no_code"].get(c, 0) > 0)
            m = sum(s["no_code"].get(c, 0) for s in scored)
            p, lo, hi = wilson(k, n)
            line[f"{c}_resp"] = k
            line[f"{c}_rate"] = p
            line[f"{c}_ci"] = [lo, hi]
            line[f"{c}_per1k"] = (m / chars * 1000) if chars else None
            line[f"{c}_per1k_upper"] = (poisson_upper(m) / chars * 1000) if chars else None
        any_k = sum(1 for s in scored if any(s["no_code"].get(c, 0) > 0 for c in cats))
        p, lo, hi = wilson(any_k, n)
        line["any_resp"] = any_k
        line["any_rate"] = p
        line["any_ci"] = [lo, hi]
        line["truncated"] = sum(s["truncated"] for s in scored)
        line["empty_answer"] = sum(s["empty_answer"] for s in scored)
        line["repetition"] = sum(s["repetition"] for s in scored)
        report.append(line)
    return report


def main():
    rows = []
    for p in sys.argv[1:]:
        with open(p, encoding="utf-8") as f:
            rows.extend(json.loads(l) for l in f if l.strip())
    for line in aggregate(rows):
        print(json.dumps(line, ensure_ascii=False))


if __name__ == "__main__":
    main()
