"""構造軽量化（Compact 版）の事前診断スクリプト。

測定項目:
1. 全 40 層 + MTP 1 層（各 256 専門家）の REAP 重要度スコア（ルーティング重み × 専門家出力 L2 ノルム）と
   選択回数を、日本語（通常＋思考あり）と多言語・コード・数学アンカーに分けて実測する。
2. 41GB の PLE（第 2 層 N-gram 辞書）除去、および専門家数 K ∈ {160, 128, 112, 96} への削減が、
   未学習（ゼロショット）状態で日本語・アンカーの負の対数尤度（NLL）・KL 情報量・Top-1 一致率に与える影響を
   80 件の診断用ホールドアウト系列（dev_prompts や pfgen-bench とは完全分離）で実測する。
"""
import argparse
import json
import math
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
from mtp_module import Qwen4MTPHead  # noqa: E402


def build_sequence(tok, row, max_len: int):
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/home/ubuntu/models/qwen4-ja-clean-r2")
    ap.add_argument("--tok", default="/home/ubuntu/work/qj/tokc")
    ap.add_argument("--events-onpolicy", default="/home/ubuntu/work/qj/p3/events_onpolicy_r2.jsonl")
    ap.add_argument("--events-r3", default="/home/ubuntu/work/qj/p3/events_r3.jsonl")
    ap.add_argument("--n-ja-cal", type=int, default=300)
    ap.add_argument("--n-think-cal", type=int, default=80)
    ap.add_argument("--n-anc-cal", type=int, default=120)
    ap.add_argument("--n-ja-val", type=int, default=50)
    ap.add_argument("--n-anc-val", type=int, default=30)
    ap.add_argument("--ja-weight", type=float, default=0.75)
    ap.add_argument("--max-len", type=int, default=2048)
    ap.add_argument("--out", default="/home/ubuntu/work/compact_diag")
    a = ap.parse_args()

    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(42)
    torch.manual_seed(42)

    print("Loading tokenizer and datasets...", flush=True)
    tok = AutoTokenizer.from_pretrained(a.tok)
    onpol_rows = [json.loads(l) for l in open(a.events_onpolicy, encoding="utf-8")]
    r3_rows = [json.loads(l) for l in open(a.events_r3, encoding="utf-8")]

    clean_ja = [r for r in onpol_rows if not r.get("anchor") and not r.get("events")]
    other_ja = [r for r in onpol_rows if not r.get("anchor") and r.get("events")]
    think_ja = [r for r in r3_rows if r.get("thinking")]
    anchors = [r for r in r3_rows if r.get("anchor")]
    rng.shuffle(clean_ja)
    rng.shuffle(other_ja)
    rng.shuffle(think_ja)
    rng.shuffle(anchors)

    val_ja_raw = clean_ja[: a.n_ja_val]
    cal_ja_raw = (clean_ja[a.n_ja_val :] + other_ja)[: a.n_ja_cal]
    cal_think_raw = think_ja[: a.n_think_cal]
    val_anc_raw = anchors[: a.n_anc_val]
    cal_anc_raw = anchors[a.n_anc_val : a.n_anc_val + a.n_anc_cal]

    def prep_list(raw_list, kind):
        res = []
        for r in raw_list:
            built = build_sequence(tok, r, a.max_len)
            if built is not None:
                res.append((built[0], built[1], kind))
        return res

    cal_seqs = prep_list(cal_ja_raw, "ja") + prep_list(cal_think_raw, "ja") + prep_list(cal_anc_raw, "anc")
    val_seqs = prep_list(val_ja_raw, "ja") + prep_list(val_anc_raw, "anc")
    print(f"Prepared calibration={len(cal_seqs)} seqs, validation={len(val_seqs)} seqs", flush=True)

    print(f"Loading model {a.model} (grouped_mm)...", flush=True)
    t0 = time.time()
    model = Qwen4MoeForConditionalGeneration.from_pretrained(
        a.model, dtype=torch.bfloat16, device_map="cuda", experts_implementation="grouped_mm"
    )
    model.eval()
    if hasattr(model.model, "visual") and model.model.visual is not None:
        model.model.visual.to("cpu")
        torch.cuda.empty_cache()
    lm = model.model.language_model
    n_layers = len(lm.layers)
    n_exp = lm.config.num_experts

    print("Loading MTP head...", flush=True)
    mtp = Qwen4MTPHead.from_model_dir(a.model, lm.config, device="cuda", dtype=torch.bfloat16)
    mtp.eval()
    print(f"Loaded trunk + MTP in {time.time() - t0:.1f}s", flush=True)

    # REAP accumulators: layers 0..39 + layer 40 (MTP)
    total_blocks = n_layers + 1
    reap_ja = torch.zeros(total_blocks, n_exp, dtype=torch.float64, device="cuda")
    reap_anc = torch.zeros(total_blocks, n_exp, dtype=torch.float64, device="cuda")
    hits_ja = torch.zeros(total_blocks, n_exp, dtype=torch.float64, device="cuda")
    hits_anc = torch.zeros(total_blocks, n_exp, dtype=torch.float64, device="cuda")

    state = {
        "collect_reap": False,
        "kind": "ja",
        "tok_weights": None,  # [T] float32 weight (prompt=0.25, answer=1.0)
        "mtp_tok_weights": None,  # [T-1]
        "ple_off": False,
        "keep_masks": None,  # dict[int, BoolTensor(256)] or None
        "trunk_multi": None,
    }

    # Wrap experts & gate for trunk layers (0..39) and MTP layer (40)
    all_mlps = [(li, lm.layers[li].mlp) for li in range(n_layers)] + [(n_layers, mtp.layers[0].mlp)]

    for b_idx, mlp in all_mlps:
        orig_gate_fwd = mlp.gate.forward
        orig_exp_fwd = mlp.experts.forward

        def make_gate_fwd(bi, ogf, gate_mod):
            def gate_fwd(hidden_states):
                hs = hidden_states.reshape(-1, gate_mod.hidden_dim)
                router_logits = F.linear(hs, gate_mod.weight)
                km = state["keep_masks"]
                if km is not None and bi in km:
                    router_logits = router_logits.masked_fill(~km[bi][None, :], float("-inf"))
                router_probs = F.softmax(router_logits, dtype=torch.float, dim=-1)
                router_top_value, router_indices = torch.topk(router_probs, gate_mod.top_k, dim=-1)
                if gate_mod.norm_topk_prob:
                    router_top_value = router_top_value / router_top_value.sum(dim=-1, keepdim=True).clamp_min(1e-12)
                router_top_value = router_top_value.to(router_logits.dtype)
                return router_logits, router_top_value, router_indices

            return gate_fwd

        def make_exp_fwd(bi, oef, exp_mod):
            def exp_fwd(hidden_states, top_k_index, top_k_weights):
                if not state["collect_reap"]:
                    return grouped_mm_experts_forward(exp_mod, hidden_states, top_k_index, top_k_weights)
                num_top_k = top_k_index.size(-1)
                num_tokens = hidden_states.size(0)
                hidden_dim = hidden_states.size(-1)
                sample_weights = top_k_weights.reshape(-1)
                expert_ids = top_k_index.reshape(-1)
                expert_ids_g, perm = torch.sort(expert_ids)
                tok_idx_g = perm // num_top_k
                selected_hidden_states_g = hidden_states[tok_idx_g]
                tokens_per_expert = torch.histc(
                    expert_ids_g.int(), bins=exp_mod.num_experts, min=0, max=exp_mod.num_experts - 1
                )
                offsets = torch.cumsum(tokens_per_expert, dim=0, dtype=torch.int32)
                proj_out = _grouped_linear(
                    selected_hidden_states_g, exp_mod.gate_up_proj, offsets, is_transposed=exp_mod.is_transposed
                )
                proj_out = exp_mod._apply_gate(proj_out)
                proj_out = _grouped_linear(
                    proj_out, exp_mod.down_proj, offsets, is_transposed=exp_mod.is_transposed
                )
                w_g = sample_weights[perm].float()
                tw = state["mtp_tok_weights"] if bi == n_layers else state["tok_weights"]
                tok_w_g = tw[tok_idx_g] if (tw is not None and tw.numel() == num_tokens) else torch.ones_like(w_g)
                reap_vals = (proj_out.float().norm(dim=-1) * w_g * tok_w_g).double()
                is_ja = state["kind"] == "ja"
                r_acc = reap_ja[bi] if is_ja else reap_anc[bi]
                h_acc = hits_ja[bi] if is_ja else hits_anc[bi]
                r_acc.scatter_add_(0, expert_ids_g.long(), reap_vals)
                h_acc.scatter_add_(0, expert_ids_g.long(), tok_w_g.double())
                proj_out = _unsort(proj_out, perm)
                return _weighted_sum(
                    proj_out.view(num_tokens, num_top_k, hidden_dim), sample_weights.view(num_tokens, num_top_k)
                ).to(hidden_states.dtype)

            return exp_fwd

        mlp.gate.forward = make_gate_fwd(b_idx, orig_gate_fwd, mlp.gate)
        mlp.experts.forward = make_exp_fwd(b_idx, orig_exp_fwd, mlp.experts)

    # Hook PLE on layer 1 and trunk multi-stream before hyper_connection_mixer
    for li in range(n_layers):
        if lm.layers[li].ple is not None:
            orig_ple_fwd = lm.layers[li].ple.forward

            def make_ple_fwd(opf):
                def ple_fwd(hidden_states, *args, **kwargs):
                    if state["ple_off"]:
                        return torch.zeros_like(hidden_states)
                    return opf(hidden_states, *args, **kwargs)

                return ple_fwd

            lm.layers[li].ple.forward = make_ple_fwd(orig_ple_fwd)

    def mixer_pre_hook(mod, args):
        if state["collect_reap"]:
            state["trunk_multi"] = args[0].detach()

    lm.hyper_connection_mixer.register_forward_pre_hook(mixer_pre_hook)

    # Quick MTP position-alignment verification on 5 calibration sequences
    print("Verifying MTP position alignment...", flush=True)
    with torch.no_grad():
        for shift_mode in ("pos_1_to_T", "pos_0_to_Tm1"):
            agree = 0
            tot = 0
            state["collect_reap"] = True
            for ids, P, _ in cal_seqs[:5]:
                inp = torch.tensor([ids], device="cuda")
                T = inp.size(1)
                state["tok_weights"] = None
                state["mtp_tok_weights"] = None
                out = model(input_ids=inp, use_cache=False)
                trunk_top1 = out.logits[0].argmax(dim=-1)  # trunk_top1[t] predicts token t+1
                h_multi = state["trunk_multi"][:, :-1, :]  # [1, T-1, 8192]
                e_next = lm.embed_tokens(inp[:, 1:])  # [1, T-1, 2048]
                pos_ids = torch.arange(T, device="cuda").view(1, 1, -1).expand(3, 1, -1)
                cos, sin = lm.rotary_emb(e_next, pos_ids[:, :, 1:] if shift_mode == "pos_1_to_T" else pos_ids[:, :, :-1])
                mask_kw = {"config": lm.config, "inputs_embeds": e_next, "attention_mask": None, "cache": None}
                comp_mask = create_compression_mask(**mask_kw)
                mtp_h = mtp(h_multi, e_next, (cos, sin), attention_mask=comp_mask)
                mtp_top1 = (mtp_h[0] @ model.lm_head.weight.T).argmax(dim=-1)
                # At index t (0..T-2), h_multi[t] + embed(ids[t+1]) predicts token t+2 -> compare with trunk_top1[t+1] / ids[t+2]
                if T > P + 2:
                    sl_mtp = mtp_top1[P - 1 : T - 2]
                    sl_trunk = trunk_top1[P : T - 1]
                    agree += int((sl_mtp == sl_trunk).sum().item())
                    tot += int(sl_mtp.numel())
            print(f"  MTP shift={shift_mode}: top-1 agreement with trunk = {agree}/{tot} ({100*agree/max(1,tot):.2f}%)", flush=True)
    # Reset accumulators after 5-seq check
    reap_ja.zero_()
    reap_anc.zero_()
    hits_ja.zero_()
    hits_anc.zero_()
    mtp_use_pos1 = True  # updated dynamically if needed

    # Pass 1: Collect REAP across all calibration sequences
    print(f"Pass 1: Collecting REAP saliency on {len(cal_seqs)} sequences...", flush=True)
    t1 = time.time()
    state["collect_reap"] = True
    state["ple_off"] = False
    state["keep_masks"] = None
    mtp_agree_sum, mtp_tok_sum = 0, 0

    with torch.no_grad():
        for idx_s, (ids, P, kind) in enumerate(cal_seqs):
            inp = torch.tensor([ids], device="cuda")
            T = inp.size(1)
            tw = torch.full((T,), 0.25, dtype=torch.float32, device="cuda")
            tw[max(0, P - 1) :] = 1.0
            state["kind"] = kind
            state["tok_weights"] = tw
            state["mtp_tok_weights"] = tw[1:]

            out = model(input_ids=inp, use_cache=False, logits_to_keep=T - P + 1)
            trunk_top1 = out.logits[0].argmax(dim=-1)  # length T - P + 1, index 0 is pos P-1
            del out

            h_multi = state["trunk_multi"][:, :-1, :]
            e_next = lm.embed_tokens(inp[:, 1:])
            pos_ids = torch.arange(1, T, device="cuda").view(1, 1, -1).expand(3, 1, -1)
            cos, sin = lm.rotary_emb(e_next, pos_ids)
            comp_mask = create_compression_mask(
                config=lm.config, inputs_embeds=e_next, attention_mask=None, cache=None
            )
            mtp_h = mtp(h_multi, e_next, (cos, sin), attention_mask=comp_mask)
            if T > P + 2:
                mtp_ans_h = mtp_h[0, P - 1 : T - 2]
                mtp_pred = (mtp_ans_h @ model.lm_head.weight.T).argmax(dim=-1)
                trunk_ref = trunk_top1[1 : 1 + mtp_pred.numel()]
                mtp_agree_sum += int((mtp_pred == trunk_ref).sum().item())
                mtp_tok_sum += int(mtp_pred.numel())
            state["trunk_multi"] = None
            del h_multi, e_next, mtp_h

            if (idx_s + 1) % 50 == 0 or idx_s + 1 == len(cal_seqs):
                print(
                    f"  [{idx_s + 1}/{len(cal_seqs)}] {time.time() - t1:.1f}s  "
                    f"MTP trunk-top1-agree={100*mtp_agree_sum/max(1,mtp_tok_sum):.2f}%",
                    flush=True,
                )

    state["collect_reap"] = False
    state["tok_weights"] = None
    state["mtp_tok_weights"] = None

    # Compute combined scores and keep_indices for candidate Ks
    s_ja = reap_ja / reap_ja.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    s_anc = reap_anc / reap_anc.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    combined = a.ja_weight * s_ja + (1.0 - a.ja_weight) * s_anc

    candidate_ks = [160, 128, 112, 96]
    keep_by_k = {}
    retention_summary = {}
    for K in candidate_ks:
        keep_idx = {}
        ja_ret_list, anc_ret_list = [], []
        for bi in range(total_blocks):
            top_i = torch.topk(combined[bi], K, dim=-1).indices
            top_sorted = torch.sort(top_i).values
            keep_idx[bi] = top_sorted.cpu().tolist()
            ja_ret_list.append(float(s_ja[bi, top_sorted].sum().item()))
            anc_ret_list.append(float(s_anc[bi, top_sorted].sum().item()))
        keep_by_k[K] = keep_idx
        retention_summary[str(K)] = {
            "mean_ja_reap_retained": round(sum(ja_ret_list) / len(ja_ret_list), 4),
            "min_ja_reap_retained": round(min(ja_ret_list), 4),
            "mean_anc_reap_retained": round(sum(anc_ret_list) / len(anc_ret_list), 4),
            "min_anc_reap_retained": round(min(anc_ret_list), 4),
        }
        print(f"K={K:3d} REAP mass retained: {retention_summary[str(K)]}", flush=True)

    torch.save(
        {
            "reap_ja": reap_ja.cpu(),
            "reap_anc": reap_anc.cpu(),
            "hits_ja": hits_ja.cpu(),
            "hits_anc": hits_anc.cpu(),
            "combined": combined.cpu(),
            "ja_weight": a.ja_weight,
            "keep_by_k": keep_by_k,
            "retention_summary": retention_summary,
            "baseline_mtp_top1_agree": mtp_agree_sum / max(1, mtp_tok_sum),
        },
        out_dir / "compact_saliency.pt",
    )

    # Pass 2: Zero-Shot Ablation on Held-Out Validation Sequences
    print(f"Pass 2: Running zero-shot NLL & KL ablation on {len(val_seqs)} held-out sequences...", flush=True)
    # First cache baseline logprobs & top-1 tokens on CPU so we can measure exact KL(baseline || variant)
    base_cache = []
    state["ple_off"] = False
    state["keep_masks"] = None
    with torch.no_grad():
        for ids, P, kind in val_seqs:
            inp = torch.tensor([ids], device="cuda")
            T = inp.size(1)
            logits = model(input_ids=inp, use_cache=False, logits_to_keep=T - P + 1).logits[0, :-1].float()
            targets = torch.tensor(ids[P:], device="cuda")
            logp = F.log_softmax(logits, dim=-1)
            nll_sum = float(-logp.gather(1, targets[:, None]).sum().item())
            top64_lp, top64_idx = torch.topk(logp, 64, dim=-1)
            base_cache.append(
                {
                    "n_tok": len(targets),
                    "kind": kind,
                    "nll_sum": nll_sum,
                    "top1": top64_idx[:, 0].cpu(),
                    "top64_idx": top64_idx.cpu(),
                    "top64_p": top64_lp.exp().cpu(),
                    "top64_lp": top64_lp.cpu(),
                }
            )
            del logits, logp

    configs = [
        ("256exp_ple_on", 256, False),
        ("256exp_ple_off", 256, True),
        ("160exp_ple_off", 160, True),
        ("128exp_ple_on", 128, False),
        ("128exp_ple_off", 128, True),
        ("112exp_ple_off", 112, True),
        ("96exp_ple_off", 96, True),
    ]

    ablation_results = []
    with torch.no_grad():
        for label, K, ple_off in configs:
            state["ple_off"] = ple_off
            if K == 256:
                state["keep_masks"] = None
            else:
                km = {}
                for bi in range(n_layers):
                    m_b = torch.zeros(n_exp, dtype=torch.bool, device="cuda")
                    m_b[keep_by_k[K][bi]] = True
                    km[bi] = m_b
                state["keep_masks"] = km

            stats = {
                "ja": {"nll": 0.0, "kl": 0.0, "agree": 0, "tok": 0},
                "anc": {"nll": 0.0, "kl": 0.0, "agree": 0, "tok": 0},
            }
            tc = time.time()
            for (ids, P, kind), bc in zip(val_seqs, base_cache):
                if label == "256exp_ple_on":
                    st = stats[kind]
                    st["nll"] += bc["nll_sum"]
                    st["agree"] += bc["n_tok"]
                    st["tok"] += bc["n_tok"]
                    continue
                inp = torch.tensor([ids], device="cuda")
                T = inp.size(1)
                logits = model(input_ids=inp, use_cache=False, logits_to_keep=T - P + 1).logits[0, :-1].float()
                targets = torch.tensor(ids[P:], device="cuda")
                logp = F.log_softmax(logits, dim=-1)
                nll_sum = float(-logp.gather(1, targets[:, None]).sum().item())

                t64_idx = bc["top64_idx"].to("cuda")
                t64_p = bc["top64_p"].to("cuda")
                t64_lp = bc["top64_lp"].to("cuda")
                s_lp = logp.gather(1, t64_idx)
                # Top-64 truncated KL (captures >99.9% of teacher probability mass)
                kl_sum = float((t64_p * (t64_lp - s_lp)).sum().clamp_min(0.0).item())
                agree = int((logits.argmax(dim=-1).cpu() == bc["top1"]).sum().item())

                st = stats[kind]
                st["nll"] += nll_sum
                st["kl"] += kl_sum
                st["agree"] += agree
                st["tok"] += bc["n_tok"]
                del logits, logp

            # Parameter and size estimates
            routed_b = (32.212 + 0.805) * (K / 256.0)
            ple_b = 0.0 if ple_off else 20.501
            dense_b = 1.017 + 1.787 + 0.053  # embed+head + trunk dense/shared + mtp dense/shared
            text_params_b = routed_b + ple_b + dense_b
            # GGUF Q4_K_M / IQ4_XS estimate: routed experts ~4.65 bits/param, embed(Q6_K)+lm_head(Q8_0)+dense(Q5_K) ~6.8 bits/param
            gguf_4bit_gb = (routed_b * 4.65 / 8.0) + (ple_b * 4.5 / 8.0) + (dense_b * 6.8 / 8.0)

            ja_nll = stats["ja"]["nll"] / max(1, stats["ja"]["tok"])
            anc_nll = stats["anc"]["nll"] / max(1, stats["anc"]["tok"])
            row_res = {
                "config": label,
                "num_experts": K,
                "ple_removed": ple_off,
                "text_params_B": round(text_params_b, 2),
                "bf16_text_GB": round(text_params_b * 2.0, 2),
                "est_gguf_4bit_GB": round(gguf_4bit_gb, 2),
                "ja_nll": round(ja_nll, 4),
                "ja_ppl": round(math.exp(min(20.0, ja_nll)), 3),
                "ja_kl_from_full": round(stats["ja"]["kl"] / max(1, stats["ja"]["tok"]), 4),
                "ja_top1_agree_pct": round(100.0 * stats["ja"]["agree"] / max(1, stats["ja"]["tok"]), 2),
                "anc_nll": round(anc_nll, 4),
                "anc_ppl": round(math.exp(min(20.0, anc_nll)), 3),
                "anc_kl_from_full": round(stats["anc"]["kl"] / max(1, stats["anc"]["tok"]), 4),
                "anc_top1_agree_pct": round(100.0 * stats["anc"]["agree"] / max(1, stats["anc"]["tok"]), 2),
                "elapsed_s": round(time.time() - tc, 1),
            }
            ablation_results.append(row_res)
            print("ABLATION:", json.dumps(row_res, ensure_ascii=False), flush=True)

    report = {
        "model": a.model,
        "n_cal_seqs": len(cal_seqs),
        "n_val_seqs": len(val_seqs),
        "baseline_mtp_top1_agree_pct": round(100.0 * mtp_agree_sum / max(1, mtp_tok_sum), 2),
        "retention_summary": retention_summary,
        "ablation_results": ablation_results,
    }
    (out_dir / "diag_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Saved diagnostic report to", out_dir / "diag_report.json", flush=True)


if __name__ == "__main__":
    main()
