"""残す専門家を、分野ごとの使われ方から選び直し、候補ごとの劣化を学習なしで比べる。

28B 版の初版は、日本語の会話文を 75%・翻訳/コード/数学の会話を 25% の重みで混ぜた REAP 重要度（ルーター重み ×
専門家出力の L2 ノルム）の上位 192 個を残した。知識の文章で使われる専門家は会話文では出番が少なく、合計の重要度が
小さくなって削られ、pfgen-bench の知識問題の点が下がった。本スクリプトは次を行う。

1. 分野ごと（日本語の会話・思考あり・翻訳等の会話・日本語 Wikipedia・英語 Wikipedia・コード・数学）に REAP 重要度を
   別々に測る（35B 版 qwen4-ja-clean-r2 で、全 40 層＋MTP 層）。
2. 残し方の候補を作る: 初版の選び方（old）、分野ごとに正規化して平均（equal）、分野ごとの最大値（max）、
   分野ごとの順位の上位を順番に取り合う（roundrobin）。K は 192 を基本に、引数で増やせる。
3. 候補ごとに、学習していない状態で、分野別の検証用文章に対する 35B 版とのずれ（KL 情報量）と、
   次の語の一致率、正解の文章の負の対数尤度を測る。削った後の再学習で戻せる量には限りがあるため、
   学習前のずれが小さい選び方を採る。

出力: <out>/saliency_domains.pt（分野別の重要度と候補ごとの残す専門家）、<out>/ablation.json（候補ごとの分野別のずれ）
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, Qwen4MoeForConditionalGeneration
from transformers.integrations.moe import _grouped_linear, _unsort, _weighted_sum, grouped_mm_experts_forward
from transformers.models.qwen4_moe.modeling_qwen4_moe import create_compression_mask

sys.path.insert(0, str(Path(__file__).resolve().parent))
from diag_compact import build_sequence  # noqa: E402
from mtp_module import Qwen4MTPHead  # noqa: E402

RAW_DOMAINS = ["ja_wiki", "en_wiki", "code", "math"]
CHAT_DOMAINS = ["ja_chat", "ja_think", "anchor"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/home/ubuntu/models/qwen4-ja-clean-r2")
    ap.add_argument("--tok", default="/home/ubuntu/work/qj/tokc")
    ap.add_argument("--events-onpolicy", default="/home/ubuntu/work/qj/p3/events_onpolicy_r2.jsonl")
    ap.add_argument("--events-r3", default="/home/ubuntu/work/qj/p3/events_r3.jsonl")
    ap.add_argument("--corpus", default="/home/ubuntu/work/calib/corpus.jsonl")
    ap.add_argument("--old-saliency", default="/home/ubuntu/work/compact_diag/compact_saliency.pt")
    ap.add_argument("--n-cal", default="ja_chat=300,ja_think=80,anchor=120,ja_wiki=400,en_wiki=200,code=150,math=150")
    ap.add_argument("--n-val", type=int, default=24, help="分野ごとの検証用の文章の数")
    ap.add_argument("--ks", default="192")
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--out", default="/home/ubuntu/work/compact_diag_v2")
    # 既に測った分野別の重要度を読み直し、分野の重みを変えた残し方だけを比べる（重要度の収集を省く）
    ap.add_argument("--reuse-saliency", default="")
    # 「名前=分野:重み,分野:重み;名前=...」。分野ごとに正規化した重要度を重み付きで足し、上位 K 個を残す
    ap.add_argument("--blends", default="")
    ap.add_argument("--ablation-out", default="ablation.json")
    a = ap.parse_args()

    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(7)
    torch.manual_seed(7)
    tok = AutoTokenizer.from_pretrained(a.tok)
    n_cal = {k: int(v) for k, v in (x.split("=") for x in a.n_cal.split(","))}

    # 会話（初版と同じ出どころ。検証用は初版の検証用と重ならない後ろ側から取る）
    onpol = [json.loads(l) for l in open(a.events_onpolicy, encoding="utf-8")]
    r3 = [json.loads(l) for l in open(a.events_r3, encoding="utf-8")]
    chat_src = {
        "ja_chat": [r for r in onpol if not r.get("anchor")],
        "ja_think": [r for r in r3 if r.get("thinking")],
        "anchor": [r for r in r3 if r.get("anchor")],
    }
    cal, val = [], []
    for d, rows in chat_src.items():
        rng.shuffle(rows)
        built = []
        for r in rows:
            b = build_sequence(tok, r, a.max_len)
            if b is not None:
                built.append(b)
            if len(built) >= n_cal[d] + a.n_val:
                break
        cal += [(ids, P, d) for ids, P in built[: n_cal[d]]]
        val += [(ids, P, d) for ids, P in built[n_cal[d] : n_cal[d] + a.n_val]]

    # 分野の広い文章（全トークンを対象にする: P=1）
    by_dom = {d: [] for d in RAW_DOMAINS}
    for line in open(a.corpus, encoding="utf-8"):
        r = json.loads(line)
        if r["domain"] in by_dom:
            by_dom[r["domain"]].append(r["text"])
    for d in RAW_DOMAINS:
        texts = by_dom[d]
        need = n_cal[d] + a.n_val
        seqs = []
        for t in texts:
            ids = tok.encode(t, add_special_tokens=False)[: a.max_len]
            if len(ids) >= 256:
                seqs.append(ids)
            if len(seqs) >= need:
                break
        cal += [(ids, 1, d) for ids in seqs[: n_cal[d]]]
        val += [(ids, 1, d) for ids in seqs[n_cal[d] : need]]
    domains = CHAT_DOMAINS + RAW_DOMAINS
    print("cal", {d: sum(1 for x in cal if x[2] == d) for d in domains}, "val", {d: sum(1 for x in val if x[2] == d) for d in domains}, flush=True)

    model = Qwen4MoeForConditionalGeneration.from_pretrained(
        a.model, dtype=torch.bfloat16, device_map="cuda", experts_implementation="grouped_mm"
    )
    model.eval()
    if getattr(model.model, "visual", None) is not None:
        model.model.visual.to("cpu")
        torch.cuda.empty_cache()
    lm = model.model.language_model
    n_layers = len(lm.layers)
    n_exp = lm.config.num_experts
    mtp = Qwen4MTPHead.from_model_dir(a.model, lm.config, device="cuda", dtype=torch.bfloat16)
    mtp.eval()
    blocks = n_layers + 1
    reap = {d: torch.zeros(blocks, n_exp, dtype=torch.float64, device="cuda") for d in domains}
    state = {"collect": False, "dom": None, "tw": None, "mtp_tw": None, "keep": None, "trunk_multi": None}

    all_mlps = [(li, lm.layers[li].mlp) for li in range(n_layers)] + [(n_layers, mtp.layers[0].mlp)]
    for bi, mlp in all_mlps:
        def make_gate(bi, g):
            def fwd(hidden_states):
                hs = hidden_states.reshape(-1, g.hidden_dim)
                logits = F.linear(hs, g.weight)
                km = state["keep"]
                if km is not None:
                    logits = logits.masked_fill(~km[bi][None, :], float("-inf"))
                probs = F.softmax(logits, dtype=torch.float, dim=-1)
                tv, ti = torch.topk(probs, g.top_k, dim=-1)
                if g.norm_topk_prob:
                    tv = tv / tv.sum(dim=-1, keepdim=True).clamp_min(1e-12)
                return logits, tv.to(logits.dtype), ti
            return fwd

        def make_exp(bi, e):
            def fwd(hidden_states, top_k_index, top_k_weights):
                if not state["collect"]:
                    return grouped_mm_experts_forward(e, hidden_states, top_k_index, top_k_weights)
                k = top_k_index.size(-1)
                n = hidden_states.size(0)
                hd = hidden_states.size(-1)
                sw = top_k_weights.reshape(-1)
                eids, perm = torch.sort(top_k_index.reshape(-1))
                tidx = perm // k
                x = hidden_states[tidx]
                cnt = torch.histc(eids.int(), bins=e.num_experts, min=0, max=e.num_experts - 1)
                off = torch.cumsum(cnt, dim=0, dtype=torch.int32)
                y = _grouped_linear(x, e.gate_up_proj, off, is_transposed=e.is_transposed)
                y = e._apply_gate(y)
                y = _grouped_linear(y, e.down_proj, off, is_transposed=e.is_transposed)
                tw = state["mtp_tw"] if bi == n_layers else state["tw"]
                twg = tw[tidx] if (tw is not None and tw.numel() == n) else torch.ones_like(sw[perm].float())
                vals = (y.float().norm(dim=-1) * sw[perm].float() * twg).double()
                reap[state["dom"]][bi].scatter_add_(0, eids.long(), vals)
                y = _unsort(y, perm)
                return _weighted_sum(y.view(n, k, hd), sw.view(n, k)).to(hidden_states.dtype)
            return fwd

        mlp.gate.forward = make_gate(bi, mlp.gate)
        mlp.experts.forward = make_exp(bi, mlp.experts)

    def mixer_pre_hook(mod, args):
        if state["collect"]:
            state["trunk_multi"] = args[0].detach()

    lm.hyper_connection_mixer.register_forward_pre_hook(mixer_pre_hook)

    # 1. 分野別の重要度
    t0 = time.time()
    if a.reuse_saliency:
        prev = torch.load(a.reuse_saliency, map_location="cuda")
        for d in domains:
            reap[d] = prev["reap"][d].to("cuda")
        cal = []
    state["collect"] = True
    with torch.no_grad():
        for i, (ids, P, d) in enumerate(cal):
            inp = torch.tensor([ids], device="cuda")
            T = inp.size(1)
            tw = torch.full((T,), 0.25 if P > 1 else 1.0, dtype=torch.float32, device="cuda")
            tw[max(0, P - 1):] = 1.0
            state.update(dom=d, tw=tw, mtp_tw=tw[1:])
            model(input_ids=inp, use_cache=False, logits_to_keep=1)
            h_multi = state["trunk_multi"][:, :-1, :]
            e_next = lm.embed_tokens(inp[:, 1:])
            pos = torch.arange(1, T, device="cuda").view(1, 1, -1).expand(3, 1, -1)
            cs = lm.rotary_emb(e_next, pos)
            cm = create_compression_mask(config=lm.config, inputs_embeds=e_next, attention_mask=None, cache=None)
            mtp(h_multi, e_next, cs, attention_mask=cm)
            state["trunk_multi"] = None
            if (i + 1) % 200 == 0:
                print(f"  saliency {i + 1}/{len(cal)} {time.time() - t0:.0f}s", flush=True)
    state["collect"] = False

    norm = {d: reap[d] / reap[d].sum(dim=-1, keepdim=True).clamp_min(1e-12) for d in domains}
    stack = torch.stack([norm[d] for d in domains])  # [D, B, E]

    def topk_mask(score, K):
        m = torch.zeros(blocks, n_exp, dtype=torch.bool, device="cuda")
        m.scatter_(1, torch.topk(score, K, dim=-1).indices, True)
        return m

    def roundrobin(K):
        m = torch.zeros(blocks, n_exp, dtype=torch.bool, device="cuda")
        order = torch.argsort(stack, dim=-1, descending=True)  # [D, B, E]
        for bi in range(blocks):
            kept, ptr = set(), [0] * len(domains)
            while len(kept) < K:
                for di in range(len(domains)):
                    while ptr[di] < n_exp and int(order[di, bi, ptr[di]]) in kept:
                        ptr[di] += 1
                    if ptr[di] < n_exp and len(kept) < K:
                        kept.add(int(order[di, bi, ptr[di]]))
            m[bi, list(kept)] = True
        return m

    cands = {}
    for K in [int(x) for x in a.ks.split(",")]:
        cands[f"equal_K{K}"] = topk_mask(stack.mean(0), K)
        if a.blends:
            for spec in a.blends.split(";"):
                name, ws = spec.split("=", 1)
                w = {k: float(v) for k, v in (x.split(":") for x in ws.split(","))}
                score = sum(w.get(d, 0.0) * norm[d] for d in domains)
                cands[f"{name}_K{K}"] = topk_mask(score, K)
            continue
        old = torch.load(a.old_saliency, map_location="cuda")
        cands[f"old_K{K}"] = topk_mask(old["combined"].to("cuda").float(), K)
        cands[f"max_K{K}"] = topk_mask(stack.max(0).values, K)
        cands[f"roundrobin_K{K}"] = roundrobin(K)
    retained = {
        name: {d: round(float((norm[d] * m).sum(-1).mean()), 4) for d in domains} for name, m in cands.items()
    }
    torch.save({"domains": domains, "reap": {d: reap[d].cpu() for d in domains},
                "keep": {n: m.cpu() for n, m in cands.items()}, "retained": retained},
               out_dir / ("saliency_blends.pt" if a.blends else "saliency_domains.pt"))
    print("retained REAP mass", json.dumps(retained, ensure_ascii=False), flush=True)

    # 2. 学習なしでの分野別のずれ
    res = {n: {d: {"kl": 0.0, "agree": 0, "nll": 0.0, "tok": 0} for d in domains} for n in cands}
    full_nll = {d: [0.0, 0] for d in domains}
    t1 = time.time()
    with torch.no_grad():
        for i, (ids, P, d) in enumerate(val):
            inp = torch.tensor([ids], device="cuda")
            T = inp.size(1)
            keep_n = T - P + 1
            state["keep"] = None
            ref = model(input_ids=inp, use_cache=False, logits_to_keep=keep_n).logits[0, :-1].float()
            tgt = inp[0, P:]
            ref_lp = F.log_softmax(ref, dim=-1)
            full_nll[d][0] += float(-ref_lp.gather(1, tgt[:, None]).sum())
            full_nll[d][1] += int(tgt.numel())
            ref_top = ref.argmax(-1)
            for n, m in cands.items():
                state["keep"] = m
                lg = model(input_ids=inp, use_cache=False, logits_to_keep=keep_n).logits[0, :-1].float()
                lp = F.log_softmax(lg, dim=-1)
                r = res[n][d]
                r["kl"] += float((ref_lp.exp() * (ref_lp - lp)).sum())
                r["agree"] += int((lg.argmax(-1) == ref_top).sum())
                r["nll"] += float(-lp.gather(1, tgt[:, None]).sum())
                r["tok"] += int(tgt.numel())
            state["keep"] = None
            if (i + 1) % 20 == 0:
                print(f"  ablation {i + 1}/{len(val)} {time.time() - t1:.0f}s", flush=True)

    report = {"full_nll": {d: round(v[0] / max(1, v[1]), 4) for d, v in full_nll.items()}, "candidates": {}}
    for n in cands:
        per = {}
        for d in domains:
            r = res[n][d]
            per[d] = {"kl": round(r["kl"] / max(1, r["tok"]), 4), "top1_agree": round(r["agree"] / max(1, r["tok"]), 4),
                      "nll": round(r["nll"] / max(1, r["tok"]), 4)}
        per["mean_kl"] = round(sum(per[d]["kl"] for d in domains) / len(domains), 4)
        report["candidates"][n] = per
    (out_dir / a.ablation_out).write_text(json.dumps(report, ensure_ascii=False, indent=1))
    for n, per in sorted(report["candidates"].items(), key=lambda x: x[1]["mean_kl"]):
        print(n, "mean_kl", per["mean_kl"], {d: per[d]["kl"] for d in domains}, flush=True)


if __name__ == "__main__":
    main()
