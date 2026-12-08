"""Unihan から、日本語の文で混入とみなす漢字の区分表を作る。

区分の決め方:
- 日本語で使う漢字: Python の euc_jis_2004 コーデック（JIS X 0213:2004）で表せる字。
  mattyatea の手法と同じ基準にし、比較の物差しをそろえる。
- 簡体字専用: JIS で表せず、Unihan の kTraditionalVariant が自分と違う字を指し、中国本土の出典（G）を持つ字。
- 繁体字専用: JIS で表せず、kSimplifiedVariant が自分と違う字を指し、台湾・香港の出典（T・H）を持つ字。
- JIS 外のその他の漢字: 上のどれにも当たらない、JIS で表せない漢字。

使い方: python3 -I tools/build_charclass.py <Unihan を展開したフォルダ> bench/data/charclass.json
"""
import json
import sys
from pathlib import Path


def is_cjk_ideograph(cp: int) -> bool:
    return (
        0x4E00 <= cp <= 0x9FFF
        or 0x3400 <= cp <= 0x4DBF
        or 0x20000 <= cp <= 0x323AF
        or 0xF900 <= cp <= 0xFAFF
        or 0x2F800 <= cp <= 0x2FA1F
    )


def jis_ok(ch: str) -> bool:
    try:
        ch.encode("euc_jis_2004")
        return True
    except UnicodeEncodeError:
        return False


def parse(path: Path):
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#"):
            continue
        cp, field, value = line.split("\t", 2)
        out.setdefault(int(cp[2:], 16), {})[field] = value
    return out


def variants(value: str):
    return {int(v.split("<")[0][2:], 16) for v in value.split()}


def main():
    src = Path(sys.argv[1])
    dst = Path(sys.argv[2])
    var = parse(src / "Unihan_Variants.txt")
    irg = parse(src / "Unihan_IRGSources.txt")
    simp, trad, other = [], [], []
    for cp in sorted(set(irg) | set(var)):
        if not is_cjk_ideograph(cp):
            continue
        ch = chr(cp)
        if jis_ok(ch):
            continue
        v = var.get(cp, {})
        s = irg.get(cp, {})
        tv = variants(v["kTraditionalVariant"]) - {cp} if "kTraditionalVariant" in v else set()
        sv = variants(v["kSimplifiedVariant"]) - {cp} if "kSimplifiedVariant" in v else set()
        if tv and "kIRG_GSource" in s:
            simp.append(cp)
        elif sv and ("kIRG_TSource" in s or "kIRG_HSource" in s):
            trad.append(cp)
        else:
            other.append(cp)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(
        json.dumps(
            {
                "basis": "euc_jis_2004 で表せない漢字を、Unihan の異体字と出典で区分した",
                "zh_simplified_only": simp,
                "zh_traditional_only": trad,
                "cjk_non_jis_other": other,
            }
        ),
        encoding="utf-8",
    )
    print(f"簡体字専用 {len(simp)} 字、繁体字専用 {len(trad)} 字、JIS 外のその他 {len(other)} 字")


if __name__ == "__main__":
    main()
