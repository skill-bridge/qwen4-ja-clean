"""41GB の PLE (N-gram 辞書) を 1/10〜1/40（4bit で 0.3GB〜1.1GB）へ圧縮する
『頻度優先ベイズ Count-Sketch 折り畳み（Frequency-Prioritized Bayesian Hash Folding）』のゼロショット検証。

検証対象（すべて 128 専門家削減後・学習前のゼロショット状態で 80 件のホールドアウト系列を計測）:
1. PLE 完全ゼロ化（比較基準: ja_nll=2.1876）
2. PLE 平均ベクトル定数化（辞書サイズ 0GB: norm_query + conv1d 経路のみの寄与を分離）
3. 一様 Count-Sketch 折り畳み（コーパス不使用で b_old % P_new に平均折り畳み、B=524,288）
4. コーパス頻度優先ベイズ折り畳み:
   - B = 262,144 (1/38 圧縮: BF16 1.07GB / 4bit 約 0.30GB)
   - B = 524,288 (1/19 圧縮: BF16 2.15GB / 4bit 約 0.60GB)
   - B = 1,048,576 (1/9.5 圧縮: BF16 4.30GB / 4bit 約 1.15GB)
"""
import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer, Qwen4MoeForConditionalGeneration
from transformers.models.qwen4_moe import modeling_qwen4_moe as m


def compute_primes_and_offsets(base_size: int, ngram_heads: int = 16, ple_layer_index: int = 0, divisor: int = 512):
    sizes = []
    offsets = []
    tot = 0
    for h in range(ngram_heads):
        g_idx = ple_layer_index * ngram_heads + h
        sz = m._find_nth_prime_after(base_size - 1, g_idx + 1)
        sizes.append(sz)
        offsets.append(tot)
        tot += sz
    padded = math.ceil(tot / divisor) * divisor
    return sizes, offsets, tot, padded


def main():
    t0 = time.time()
    model_path = "/home/ubuntu/models/qwen4-ja-clean-r2"
    tok = AutoTokenizer.from_pretrained("/home/ubuntu/work/qj/tokc")
    sal = torch.load("/home/ubuntu/work/compact_diag/compact_saliency.pt", map_location="cpu")
    keep_128 = sal["keep_by_k"][128]

    # diag_compact.py と完全に同じ seed=42 分割で val_seqs (80件) を再現し、学習・集計側から完全除外する
    rng = random.Random(42)
    onpol_rows = [json.loads(l) for l in open("/home/ubuntu/work/qj/p3/events_onpolicy_r2.jsonl", encoding="utf-8")]
    r3_rows = [json.loads(l) for l in open("/home/ubuntu/work/qj/p3/events_r3.jsonl", encoding="utf-8")]
    clean_ja = [r for r in onpol_rows if not r.get("anchor") and not r.get("events")]
    anchors = [r for r in r3_rows if r.get("anchor")]
    rng.shuffle(clean_ja)
    rng.shuffle(anchors)
    val_ja_raw = clean_ja[:50]
    val_anc_raw = anchors[:30]

    val_prompt_texts = set()
    for r in val_ja_raw + val_anc_raw:
        val_prompt_texts.add(json.dumps(r["messages"], ensure_ascii=False))
    for l in open("/home/ubuntu/work/qj/p3/dev_prompts.jsonl", encoding="utf-8"):
        if l.strip():
            d = json.loads(l)
            val_prompt_texts.add(json.dumps(d["messages"], ensure_ascii=False))

    def build_seq(row, max_len=2048):
        is_think = bool(row.get("thinking"))
        r_tail = row.get("reasoning_tail") or ""
        if is_think:
            s = (
                tok.apply_chat_template(row["messages"], tokenize=False, add_generation_prompt=True, enable_thinking=True)
                + r_tail
                + "</think>"
            )
        else:
            s = tok.apply_chat_template(row["messages"], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        pre = tok.encode(s, add_special_tokens=False)
        if len(pre) + 4 > max_len:
            return None
        ans = row["answer_ids"][: max_len - len(pre)]
        if len(ans) < 4:
            return None
        return pre + ans, len(pre)

    val_seqs = []
    for r in val_ja_raw:
        b = build_seq(r)
        if b:
            val_seqs.append((b[0], b[1], "ja"))
    for r in val_anc_raw:
        b = build_seq(r)
        if b:
            val_seqs.append((b[0], b[1], "anc"))

    # コーパス収集（val_seqs と dev_prompts を厳密に除外した全学習テキスト・トークン列）
    print("Collecting Japanese/English/Code token stream for n-gram statistics...", flush=True)
    eos_id = 248044
    token_chunks = []
    tot_corpus_toks = 0

    for fn in ["events_train.jsonl", "events_r3.jsonl", "events_onpolicy_r2.jsonl"]:
        p = Path("/home/ubuntu/work/qj/p3") / fn
        for l in p.open(encoding="utf-8"):
            r = json.loads(l)
            if json.dumps(r.get("messages"), ensure_ascii=False) in val_prompt_texts:
                continue
            s = tok.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=True, enable_thinking=False)
            ids = tok.encode(s, add_special_tokens=False) + r["answer_ids"] + [eos_id]
            token_chunks.extend(ids)

    for fn in ["self_labels.jsonl", "self_labels_r2.jsonl", "self_labels_think.jsonl"]:
        p = Path("/home/ubuntu/work/qj/p3") / fn
        if not p.exists():
            continue
        for l in p.open(encoding="utf-8"):
            r = json.loads(l)
            txt = (r.get("prompt") or "") + "\n" + (r.get("reasoning") or "") + "\n" + (r.get("answer") or "")
            if len(txt) > 20:
                ids = tok.encode(txt, add_special_tokens=False) + [eos_id]
                token_chunks.extend(ids)

    corpus_ids = torch.tensor(token_chunks, dtype=torch.long)
    print(f"Collected {corpus_ids.numel():,} training tokens in {time.time() - t0:.1f}s", flush=True)

    print("Loading model (grouped_mm)...", flush=True)
    model = Qwen4MoeForConditionalGeneration.from_pretrained(
        model_path, dtype=torch.bfloat16, device_map="cuda", experts_implementation="grouped_mm"
    )
    model.eval()
    if hasattr(model.model, "visual") and model.model.visual is not None:
        model.model.visual.to("cpu")
        torch.cuda.empty_cache()

    lm = model.model.language_model
    ple_emb = lm.layers[1].ple.ple_embedding
    old_weight = ple_emb.ngram_embedding.weight.detach()  # [~160M, 128] BF16 on GPU
    old_sizes = ple_emb.head_vocab_sizes
    old_offsets = ple_emb.head_offsets
    mults = ple_emb.layer_multipliers.detach().cuda()  # [3]
    H_heads = ple_emb.ngram_heads  # 16
    D_head = old_weight.size(1)  # 128

    # Baseline full 256exp + full PLE cache for KL calculation
    base_cache = []
    with torch.no_grad():
        for ids, P, kind in val_seqs:
            inp = torch.tensor([ids], device="cuda")
            T = inp.size(1)
            logits = model(input_ids=inp, use_cache=False, logits_to_keep=T - P + 1).logits[0, :-1].float()
            targets = torch.tensor(ids[P:], device="cuda")
            logp = F.log_softmax(logits, dim=-1)
            t64_lp, t64_idx = torch.topk(logp, 64, dim=-1)
            base_cache.append(
                {
                    "n_tok": len(targets),
                    "top1": t64_idx[:, 0].cpu(),
                    "top64_idx": t64_idx.cpu(),
                    "top64_p": t64_lp.exp().cpu(),
                    "top64_lp": t64_lp.cpu(),
                }
            )

    # Set 128 experts mask across all 40 trunk layers
    for li in range(len(lm.layers)):
        gm = lm.layers[li].mlp.gate
        mask_b = torch.zeros(256, dtype=torch.bool, device="cuda")
        mask_b[keep_128[li]] = True

        def make_gate_fwd(g_mod, mb):
            def fwd(hidden_states):
                hs = hidden_states.reshape(-1, g_mod.hidden_dim)
                rl = F.linear(hs, g_mod.weight).masked_fill(~mb[None, :], float("-inf"))
                rp = F.softmax(rl, dtype=torch.float, dim=-1)
                tv, ti = torch.topk(rp, g_mod.top_k, dim=-1)
                if g_mod.norm_topk_prob:
                    tv = tv / tv.sum(dim=-1, keepdim=True).clamp_min(1e-12)
                return rl, tv.to(rl.dtype), ti

            return fwd

        gm.forward = make_gate_fwd(gm, mask_b)

    def eval_current(label: str, ple_gb_bf16: float):
        stats = {"ja": {"nll": 0.0, "kl": 0.0, "agree": 0, "tok": 0}, "anc": {"nll": 0.0, "kl": 0.0, "agree": 0, "tok": 0}}
        with torch.no_grad():
            for (ids, P, kind), bc in zip(val_seqs, base_cache):
                inp = torch.tensor([ids], device="cuda")
                T = inp.size(1)
                logits = model(input_ids=inp, use_cache=False, logits_to_keep=T - P + 1).logits[0, :-1].float()
                targets = torch.tensor(ids[P:], device="cuda")
                logp = F.log_softmax(logits, dim=-1)
                nll_sum = float(-logp.gather(1, targets[:, None]).sum().item())
                t64_idx = bc["top64_idx"].cuda()
                t64_p = bc["top64_p"].cuda()
                t64_lp = bc["top64_lp"].cuda()
                s_lp = logp.gather(1, t64_idx)
                kl_sum = float((t64_p * (t64_lp - s_lp)).sum().clamp_min(0.0).item())
                agree = int((logits.argmax(dim=-1).cpu() == bc["top1"]).sum().item())
                st = stats[kind]
                st["nll"] += nll_sum
                st["kl"] += kl_sum
                st["agree"] += agree
                st["tok"] += bc["n_tok"]
        res = {
            "label": label,
            "ple_bf16_GB": round(ple_gb_bf16, 2),
            "ple_q4_GB": round(ple_gb_bf16 * 4.5 / 16.0, 2),
            "total_q4_GB": round(12.02 + ple_gb_bf16 * 4.5 / 16.0, 2),
            "ja_nll": round(stats["ja"]["nll"] / stats["ja"]["tok"], 4),
            "ja_kl": round(stats["ja"]["kl"] / stats["ja"]["tok"], 4),
            "ja_top1_pct": round(100.0 * stats["ja"]["agree"] / stats["ja"]["tok"], 2),
            "anc_nll": round(stats["anc"]["nll"] / stats["anc"]["tok"], 4),
            "anc_kl": round(stats["anc"]["kl"] / stats["anc"]["tok"], 4),
            "anc_top1_pct": round(100.0 * stats["anc"]["agree"] / stats["anc"]["tok"], 2),
        }
        print("RESULT:", json.dumps(res, ensure_ascii=False), flush=True)
        return res

    # 1) Test Mean-Embedding Constant PLE (0 GB table)
    head_means = []
    with torch.no_grad():
        for h in range(H_heads):
            sl = old_weight[old_offsets[h] : old_offsets[h] + old_sizes[h]]
            # sample every 16th row for fast exact mean
            head_means.append(sl[::16].float().mean(dim=0).to(torch.bfloat16))
        mean_vec = torch.cat(head_means, dim=-1)  # [2048]

    orig_ple_emb_fwd = ple_emb.forward
    ple_emb.forward = lambda input_ids, *args, **kwargs: mean_vec.view(1, 1, -1).expand(input_ids.size(0), input_ids.size(1), -1)
    eval_current("128exp_ple_mean_const_0GB", 0.0)
    ple_emb.forward = orig_ple_emb_fwd

    # Precompute corpus mixed_ids for 2-grams and 3-grams in chunks on GPU
    # Let's build folded tables for B in [262144, 524288, 1048576]
    # Note: old_weight takes 41 GB on GPU; moving old_weight to CPU RAM (200 GB RAM!) frees 41 GB VRAM so we have 70 GB free VRAM!
    old_weight_cpu = old_weight.cpu()
    ple_emb.ngram_embedding.to("cpu")
    torch.cuda.empty_cache()

    for new_base in [262144, 524288, 1048576]:
        tf = time.time()
        new_sizes, new_offsets, new_tot, new_padded = compute_primes_and_offsets(new_base)
        e_sum = torch.zeros((new_padded, D_head), dtype=torch.float32, device="cuda")
        e_cnt = torch.zeros((new_padded,), dtype=torch.float32, device="cuda")

        # First compute uniform Count-Sketch prior (every old row b folded into b % P_new[h])
        prior_sum = torch.zeros((new_padded, D_head), dtype=torch.float32, device="cuda")
        prior_cnt = torch.zeros((new_padded,), dtype=torch.float32, device="cuda")
        with torch.no_grad():
            for h in range(H_heads):
                osz = old_sizes[h]
                ooff = old_offsets[h]
                nsz = new_sizes[h]
                noff = new_offsets[h]
                for s0 in range(0, osz, 1000000):
                    s1 = min(osz, s0 + 1000000)
                    chunk_w = old_weight_cpu[ooff + s0 : ooff + s1].cuda().float()
                    dst_idx = (torch.arange(s0, s1, device="cuda") % nsz) + noff
                    prior_sum.index_add_(0, dst_idx, chunk_w)
                    prior_cnt.index_add_(0, dst_idx, torch.ones_like(dst_idx, dtype=torch.float32))
            prior_mean = prior_sum / prior_cnt.clamp_min(1.0).unsqueeze(-1)
            del prior_sum, prior_cnt

        # Test uniform Count-Sketch fold alone for B=524288
        if new_base == 524288:
            ple_emb.head_vocab_sizes = new_sizes
            ple_emb.head_offsets = new_offsets
            ple_emb.ngram_heads_vocab_sizes = torch.tensor(new_sizes, dtype=torch.long, device="cuda")
            ple_emb.ngram_heads_offsets = torch.tensor(new_offsets, dtype=torch.long, device="cuda")
            ple_emb.ngram_embedding = nn.Embedding.from_pretrained(prior_mean.to(torch.bfloat16), freeze=True)
            eval_current(f"128exp_ple_uniform_fold_{new_base}", new_padded * D_head * 2 / 1e9)

        # Accumulate corpus frequency-weighted vectors across all 16 heads!
        old_sizes_t = torch.tensor(old_sizes, dtype=torch.long, device="cuda")
        old_offsets_t = torch.tensor(old_offsets, dtype=torch.long, device="cuda")
        new_sizes_t = torch.tensor(new_sizes, dtype=torch.long, device="cuda")
        new_offsets_t = torch.tensor(new_offsets, dtype=torch.long, device="cuda")

        chunk_len = 500000
        with torch.no_grad():
            for c0 in range(2, corpus_ids.numel(), chunk_len):
                c1 = min(corpus_ids.numel(), c0 + chunk_len)
                t_0 = corpus_ids[c0:c1].cuda()
                t_1 = corpus_ids[c0 - 1 : c1 - 1].cuda()
                t_2 = corpus_ids[c0 - 2 : c1 - 2].cuda()
                # Reset across eos boundaries just like _shift_right_ignore_eos
                t_1 = torch.where(t_1 == eos_id, torch.full_like(t_1, eos_id), t_1)
                t_2 = torch.where((t_1 == eos_id) | (t_2 == eos_id), torch.full_like(t_2, eos_id), t_2)

                mix2 = torch.bitwise_xor(t_0 * mults[0], t_1 * mults[1])  # [N]
                mix3 = torch.bitwise_xor(mix2, t_2 * mults[2])  # [N]

                old_id2 = torch.remainder(mix2.unsqueeze(-1), old_sizes_t[:8].unsqueeze(0)) + old_offsets_t[:8].unsqueeze(0)
                old_id3 = torch.remainder(mix3.unsqueeze(-1), old_sizes_t[8:].unsqueeze(0)) + old_offsets_t[8:].unsqueeze(0)
                old_flat = torch.cat([old_id2, old_id3], dim=-1).reshape(-1).cpu()

                new_id2 = torch.remainder(mix2.unsqueeze(-1), new_sizes_t[:8].unsqueeze(0)) + new_offsets_t[:8].unsqueeze(0)
                new_id3 = torch.remainder(mix3.unsqueeze(-1), new_sizes_t[8:].unsqueeze(0)) + new_offsets_t[8:].unsqueeze(0)
                new_flat = torch.cat([new_id2, new_id3], dim=-1).reshape(-1)

                vecs = old_weight_cpu[old_flat].cuda().float()
                e_sum.index_add_(0, new_flat, vecs)
                e_cnt.index_add_(0, new_flat, torch.ones_like(new_flat, dtype=torch.float32))

        hit_rate = float((e_cnt[:new_tot] > 0).float().mean().item())
        # Test Bayesian prior alpha=0.05 (hit buckets use empirical weighted average; unhit buckets fall back to Count-Sketch prior_mean)
        alpha = 0.05
        folded_w = ((alpha * prior_mean + e_sum) / (alpha + e_cnt.unsqueeze(-1))).to(torch.bfloat16)

        ple_emb.head_vocab_sizes = new_sizes
        ple_emb.head_offsets = new_offsets
        ple_emb.ngram_heads_vocab_sizes = new_sizes_t
        ple_emb.ngram_heads_offsets = new_offsets_t
        ple_emb.ngram_embedding = nn.Embedding.from_pretrained(folded_w, freeze=True)
        print(f"Built folded PLE base={new_base} (bucket_hit_rate={100*hit_rate:.1f}%) in {time.time()-tf:.1f}s", flush=True)
        eval_current(f"128exp_ple_bayes_fold_{new_base}", new_padded * D_head * 2 / 1e9)
        del e_sum, e_cnt, prior_mean, folded_w
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
