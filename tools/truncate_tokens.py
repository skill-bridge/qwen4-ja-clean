"""生成した回答を、出力の先頭 N トークン（思考＋回答）で切った形を作る。

akkikiki v3 のモデルカードの条件（最大 1,024 トークン）を、生成し直さずに再現するために使う。
自己回帰の生成では、上限を付けて生成した先頭 N トークンと、上限なしで生成した先頭 N トークンは同じ分布になる。
そのため、上限なしで作った回答を後から先頭 N トークンで切れば、カードの条件で生成したのと同じになる。
思考が N トークンを超えた回答は、回答の本文が空になる（カードの条件でも同じ）。

使い方: python truncate_tokens.py <元のモデルのフォルダ（トークナイザ）> <入力 jsonl> <出力 jsonl> [N=1024]
出力の各行は元の行に answer・reasoning を切ったものへ置き換え、config に _<N> を付ける。
"""
import json
import sys

from transformers import AutoTokenizer


def main():
    tok_dir, src, dst = sys.argv[1:4]
    n = int(sys.argv[4]) if len(sys.argv) > 4 else 1024
    tok = AutoTokenizer.from_pretrained(tok_dir, trust_remote_code=True)
    with open(src, encoding="utf-8") as f, open(dst, "w", encoding="utf-8") as g:
        for l in f:
            try:
                r = json.loads(l)
            except json.JSONDecodeError:
                continue
            if "error" in r:
                continue
            rt = tok.encode(r.get("reasoning") or "", add_special_tokens=False)
            at = tok.encode(r.get("answer") or "", add_special_tokens=False)
            # 思考と回答の区切りの特殊トークンの分の差は数トークンなので無視する
            if len(rt) >= n:
                r["reasoning"], r["answer"] = tok.decode(rt[:n]), ""
                r["finish_reason"] = "length"
            elif len(rt) + len(at) > n:
                r["answer"] = tok.decode(at[: n - len(rt)])
                r["finish_reason"] = "length"
            r["config"] = f"{r['config']}_{n}"
            r["key"] = r["key"].replace(f"|{r['config'][: -len(str(n)) - 1]}|", f"|{r['config']}|")
            g.write(json.dumps(r, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
