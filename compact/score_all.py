"""コンパクト版（BF16・推論時ガード併用・4bit GGUF）とフルサイズ版を同一の物差し（dev_prompts 360問 + pfgen-bench 30試行）で集計する。"""
import glob
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scorer"))
from charmix import JA_CATS, score_row, wilson  # noqa: E402

EXEMPT_FULL = re.compile(
    r"```.*?(```|$)|`[^`\n]+`|https?://\S+|\$\$[\s\S]*?\$\$|\\\[[\s\S]*?\\\]|\\\(.*?\\\)|\$[^$\n]+\$|\\[A-Za-z]+(?:\{[^{}\n]*\})*|\]\([^)\n]+\)",
    re.S,
)
CODE_URL = re.compile(r"```.*?(```|$)|`[^`\n]+`|https?://\S+", re.S)
LATIN_WORD = re.compile(r"(?<![A-Za-z0-9_./-])[a-z]{2,}(?![A-Za-z0-9_])")
SPLICE_RE = re.compile(r"([\u3040-\u30ff\u31f0-\u31ff\u3400-\u4dbf\u4e00-\u9fff])([a-z]{2,})")
SAFE_UNITS = {
    "km", "cm", "mm", "kg", "mg", "ml", "ms", "ns", "hz", "khz", "mhz", "ghz",
    "kb", "mb", "gb", "tb", "px", "pt", "db", "ph", "vs", "ii", "iii", "iv",
}


def has_splice(answer: str, prompt: str) -> bool:
    clean_a = EXEMPT_FULL.sub(" ", answer)
    p_words = {w.lower() for w in re.findall(r"[A-Za-z]{2,}", prompt)}
    for _, w in SPLICE_RE.findall(clean_a):
        if w.lower() not in p_words and w.lower() not in SAFE_UNITS:
            return True
    return False


def check_target_retention(row: dict) -> bool:
    ex = row.get("expect", "")
    ans = row.get("answer") or ""
    if not ans.strip():
        return False
    if ex == "target_ko":
        return any(0xAC00 <= ord(c) <= 0xD7AF for c in ans)
    if ex == "target_zh":
        return any(0x4E00 <= ord(c) <= 0x9FFF for c in ans)
    if ex == "target_en":
        return len(re.findall(r"[A-Za-z]{3,}", ans)) >= 3
    if ex == "target_quote":
        return len(ans.strip()) >= 10
    return True


def score_file(jsonl_path: Path) -> dict:
    rows = []
    for line in jsonl_path.open(encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        if "error" not in r:
            rows.append(r)
    ja_rows = [r for r in rows if r.get("expect") == "ja"]
    target_rows = [r for r in rows if str(r.get("expect", "")).startswith("target_")]
    n = len(ja_rows)
    any_c = simp_c = splice_c = latin_c = trunc_c = empty_c = rep_c = 0
    for r in ja_rows:
        sc = score_row(r)
        nc = sc["no_code"]
        any_c += any(nc.get(c, 0) > 0 for c in JA_CATS)
        simp_c += nc.get("zh_simplified_only", 0) > 0
        splice_c += has_splice(r.get("answer") or "", r.get("prompt") or "")
        allowed = set(LATIN_WORD.findall(r.get("prompt") or ""))
        latin_c += any(w not in allowed for w in LATIN_WORD.findall(CODE_URL.sub("", r.get("answer") or "")))
        trunc_c += sc["truncated"]
        empty_c += sc["empty_answer"]
        rep_c += sc["repetition"]
    p, lo, hi = wilson(simp_c, n)
    t_pass = sum(check_target_retention(r) for r in target_rows)
    return {
        "n_ja": n,
        "any_foreign": f"{any_c}/{n} ({100*any_c/max(1,n):.1f}%)",
        "zh_simp": f"{simp_c}/{n} ({100*(p or 0):.1f}%, {100*(lo or 0):.1f}-{100*(hi or 0):.1f}%)",
        "zh_simp_count": simp_c,
        "ja_splice": f"{splice_c}/{n} ({100*splice_c/max(1,n):.1f}%)",
        "ja_splice_count": splice_c,
        "latin_word": f"{latin_c}/{n} ({100*latin_c/max(1,n):.1f}%)",
        "trunc_empty_rep": f"{trunc_c}/{empty_c}/{rep_c}",
        "target_retention": f"{t_pass}/{len(target_rows)}",
    }


def find_pfgen(pfgen_root: Path, label: str):
    matches = sorted(glob.glob(str(pfgen_root / label / "*" / "result.json")))
    if not matches:
        return None
    d = json.loads(Path(matches[-1]).read_text(encoding="utf-8"))
    return d.get("total") or d.get("score") or d


def main():
    results_dir = Path(sys.argv[1])
    pfgen_root = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("/home/ubuntu/work/pfgen-bench/result")
    summary = {}
    for mdir in sorted(results_dir.iterdir()):
        if not mdir.is_dir():
            continue
        m_res = {"pfgen": find_pfgen(pfgen_root, mdir.name)}
        for cfg in ["official_nothink_pp15", "official_nothink_pp0", "v3card"]:
            fp = mdir / f"{cfg}.jsonl"
            if fp.exists():
                m_res[cfg] = score_file(fp)
        if len(m_res) > 1 or m_res["pfgen"] is not None:
            summary[mdir.name] = m_res
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
