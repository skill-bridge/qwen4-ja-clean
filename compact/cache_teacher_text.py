"""分野の広い文章（日本語・英語の Wikipedia、コード、数学）で、35B 版（qwen4-ja-clean-r2）の次の語の分布を記録する。

28B 版の初版の再学習は日本語の会話 2,596 本だけを教材にしたため、削った専門家が受け持っていた知識を残りの専門家へ
移せず、教師とのずれ（KL 情報量）が 0.14 前後のまま下がらなかった。知識の文章で教師の分布をなぞらせ、
削った専門家の知識を残りの専門家・共有専門家・注意機構へ移すために使う。

保存形式は cache_teacher.py と同じ（train_compact.py がそのまま読む）。文章は会話の形にせず、先頭から全トークンを
学習の対象にする（P=1）。中国語・韓国語の文字の混入を戻さないため、その文章に現れない混入文字種の語は
cache_teacher.py と同じく教師の分布から除く。
専門家の選び直しの検証に使った文章（各分野の先頭 --skip-per-domain 本）は使わない。
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, Qwen4MoeForConditionalGeneration

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cache_teacher import HARD  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", default="/home/ubuntu/models/qwen4-ja-clean-r2")
    ap.add_argument("--tok", default="/home/ubuntu/work/qj/tokc")
    ap.add_argument("--classes", default="/home/ubuntu/work/qj/p1/token_class.json")
    ap.add_argument("--corpus", default="/home/ubuntu/work/calib/corpus.jsonl")
    ap.add_argument("--n", default="ja_wiki=6000,en_wiki=2000,code=1000,math=1500")
    ap.add_argument("--skip-per-domain", default="1000",
                    help="各分野の先頭から読み飛ばす本数。数 1 つで全分野共通、または ja_wiki=8000,en_wiki=3500 の形で分野ごと")
    ap.add_argument("--min-tokens", type=int, default=200)
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--topk", type=int, default=128)
    ap.add_argument("--shard-size", type=int, default=200)
    ap.add_argument("--out", default="/home/ubuntu/work/compact_teacher_cache_text")
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    want = {k: int(v) for k, v in (x.split("=") for x in a.n.split(","))}
    if "=" in a.skip_per_domain:
        skip = {k: int(v) for k, v in (x.split("=") for x in a.skip_per_domain.split(","))}
    else:
        skip = {d: int(a.skip_per_domain) for d in want}
    tok = AutoTokenizer.from_pretrained(a.tok)

    seen = {d: 0 for d in want}
    picked = []
    for line in open(a.corpus, encoding="utf-8"):
        r = json.loads(line)
        d = r["domain"]
        if d not in want:
            continue
        seen[d] += 1
        if seen[d] <= skip.get(d, 0) or sum(1 for x in picked if x[0] == d) >= want[d]:
            continue
        ids = tok.encode(r["text"], add_special_tokens=False)[: a.max_len]
        if len(ids) >= a.min_tokens:
            picked.append((d, ids))
    print("picked", {d: sum(1 for x in picked if x[0] == d) for d in want}, flush=True)

    model = Qwen4MoeForConditionalGeneration.from_pretrained(
        a.teacher, dtype=torch.bfloat16, device_map="cuda", experts_implementation="grouped_mm"
    )
    model.eval()
    if getattr(model.model, "visual", None) is not None:
        model.model.visual.to("cpu")
        torch.cuda.empty_cache()
    V = model.lm_head.weight.size(0)
    cd = json.loads(Path(a.classes).read_text(encoding="utf-8"))
    names = cd["names"]
    cls = torch.tensor(list(cd["cls"])[:V], device="cuda")
    hard_mask = torch.zeros(V, dtype=torch.bool, device="cuda")
    hard_mask[: cls.numel()] = torch.isin(cls, torch.tensor([names.index(n) for n in HARD], device="cuda"))

    buf, shard, toks, t0 = [], 0, 0, time.time()
    with torch.no_grad():
        for i, (d, ids) in enumerate(picked):
            T = len(ids)
            tl = model(input_ids=torch.tensor([ids], device="cuda"), use_cache=False, logits_to_keep=T).logits[0, :-1].float()
            m = hard_mask.clone()
            m[torch.tensor(sorted(set(ids)), device="cuda")] = False
            tl[:, m] = -float("inf")
            tv, ti = torch.topk(tl, a.topk, dim=-1)
            buf.append({
                "ids": torch.tensor(ids, dtype=torch.int32),
                "P": 1,
                "seq_mult": 1.0,
                "w": torch.ones(T - 1, dtype=torch.bfloat16),
                "top_idx": ti.to(torch.int32).cpu(),
                "top_probs": F.softmax(tv, dim=-1).to(torch.bfloat16).cpu(),
                "domain": d,
            })
            toks += T - 1
            if len(buf) >= a.shard_size:
                shard += 1
                torch.save(buf, out / f"teacher_shard_text_{shard:04d}.pt")
                buf = []
            if (i + 1) % 500 == 0:
                print(f"  cached {i + 1}/{len(picked)} tokens={toks} {time.time() - t0:.0f}s", flush=True)
    if buf:
        shard += 1
        torch.save(buf, out / f"teacher_shard_text_{shard:04d}.pt")
    meta = {"teacher": a.teacher, "kept_seqs": len(picked), "total_tokens": toks, "num_shards": shard,
            "topk": a.topk, "elapsed_s": round(time.time() - t0, 1)}
    (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print("done", meta, flush=True)


if __name__ == "__main__":
    main()
