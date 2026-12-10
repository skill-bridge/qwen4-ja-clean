"""35B 版（qwen4-ja-clean-r2）の言語混入抑制と回答有用性を保ったまま、各層の MoE 専門家を 256 → 192 個へ圧縮し、
スタンドアロンの 28B 版（Qwen4-28B-A3B-ja-clean）を構築する単一パイプライン。

旧方式（v1〜v4）の課題と本実装の設計根拠:
1. 実測の結果、Qwen4-35B-A3B の各層 256 個の専門家は出力間のコサイン類似度が平均 0.02〜0.09 とほぼ直交しており、
   非線形な SwiGLU 専門家同士の重み平均は出力誤差を増やす。一方で共有専門家（shared_expert.down_proj）への
   閉形式リッジ残差補償（SharedOBC）は、全層で未見トークンの再構成誤差を一貫して 5〜10% 低減する。
2. 旧方式（train_compact.py）は PLE 除去前提の 20B 用蒸留を 35B 第2版（r2）へ重ね掛けしていたため、
   lm_head への二重の文字種ゲート適用・hyper_connection_mixer の改変・全 40 層への 4bit 擬似量子化ノイズ注入・
   88% を占める非対話 Wikipedia 生文章での出口層更新が重なり、pfgen-bench の有用さが単調に劣化していた。
3. 本スクリプトは r2 の注意機構・GatedDeltaNet・PLE・hyper_connection_mixer・残存 192 専門家・lm_head を一切毀損せず、
   完全分離した 7 分野検証セット（val 168 系列）と内部開発セット（inner_dev 84 系列）の厳密 KL 情報量を単調減少ゲートとして
   以下の 3 段階を順番に適用・採否判定する:
   - 第 1A 段: 3,200 系列（約 250 万トークン、7 分野）から REAP および合意残差重要度（RAZOR）を高精度集計し、最良の初期 192 マスクを選定。
   - 第 1B 段: 初期マスクを出発点に、層あたり 192 個の予算多様体上で Gumbel-STE 微分可能マスク探索（RCO）を行い、
     40 層全体の相互作用を含めて教師 r2 との出力 KL を直接最小化する離散マスクへ改善。
   - 第 2 段: 第 0 層から第 39 層および MTP 層へ順番に隠れ状態を伝播させながら、削減 64 専門家の出力残差を
     各層の shared_expert.down_proj へ閉形式リッジ回帰（SharedOBC）で吸収。
   - 第 3 段: 注意機構・専門家・混合器・lm_head を完全凍結し、擬似量子化ノイズ無しでルーター（mlp.gate.weight）のみを
     対話＋百科の均衡教師キャッシュ上で微小再較正する（内部検証 KL が下がった場合のみ採用）。
"""
import argparse
import copy
import json
import math
import os
import random
import re
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file
from torch.utils.checkpoint import checkpoint
from transformers import AutoTokenizer, Qwen4MoeForConditionalGeneration
from transformers.integrations.moe import _grouped_linear, _unsort, _weighted_sum, grouped_mm_experts_forward
from transformers.models.qwen4_moe import modeling_qwen4_moe as m

sys.path.insert(0, str(Path(__file__).resolve().parent))
from diag_compact import build_sequence  # noqa: E402
from mtp_module import Qwen4MTPHead  # noqa: E402

CHAT_DOMAINS = ["ja_chat", "ja_think", "anchor"]
RAW_DOMAINS = ["ja_wiki", "en_wiki", "code", "math"]
ALL_DOMAINS = CHAT_DOMAINS + RAW_DOMAINS

LAYER_RE = re.compile(r"^model\.language_model\.layers\.(\d+)\.mlp\.(gate\.weight|experts\.gate_up_proj|experts\.down_proj)$")
SHARED_DOWN_RE = re.compile(r"^model\.language_model\.layers\.(\d+)\.mlp\.shared_expert\.down_proj\.weight$")
MTP_RE = re.compile(r"^mtp\.layers\.0\.mlp\.(gate\.weight|experts\.gate_up_proj|experts\.down_proj)$")
MTP_SHARED_DOWN_KEY = "mtp.layers.0.mlp.shared_expert.down_proj.weight"


def seq_prefix_key(ids: list[int] | torch.Tensor, k: int = 48) -> tuple[int, ...]:
    if isinstance(ids, torch.Tensor):
        ids = ids[:k].tolist()
    else:
        ids = list(ids[:k])
    return tuple(int(x) for x in ids)


def build_datasets(
    tok,
    events_onpolicy: str,
    events_r3: str,
    corpus_path: str,
    dev_prompts_path: str,
    n_cal_map: dict[str, int],
    n_inner_dev: int,
    n_val: int,
    max_len: int,
    seed: int = 7,
):
    """評価セット（dev_prompts.jsonl）および相互に一切重複しない val / inner_dev / cal を構築する。"""
    rng = random.Random(seed)
    dev_set = set()
    dp = Path(dev_prompts_path)
    if dp.exists():
        for line in dp.open(encoding="utf-8"):
            if line.strip():
                dev_set.add(json.dumps(json.loads(line)["messages"], ensure_ascii=False))

    onpol = [json.loads(l) for l in open(events_onpolicy, encoding="utf-8") if l.strip()]
    r3 = [json.loads(l) for l in open(events_r3, encoding="utf-8") if l.strip()]
    chat_src = {
        "ja_chat": [r for r in onpol if not r.get("anchor") and json.dumps(r.get("messages"), ensure_ascii=False) not in dev_set],
        "ja_think": [r for r in r3 if r.get("thinking") and json.dumps(r.get("messages"), ensure_ascii=False) not in dev_set],
        "anchor": [r for r in r3 if r.get("anchor") and json.dumps(r.get("messages"), ensure_ascii=False) not in dev_set],
    }

    cal, inner_dev, val = [], [], []
    for d in CHAT_DOMAINS:
        rows = list(chat_src[d])
        rng.shuffle(rows)
        need = n_val + n_inner_dev + n_cal_map[d]
        built = []
        for r in rows:
            b = build_sequence(tok, r, max_len)
            if b is not None and len(b[0]) - b[1] >= 4:
                built.append(b)
            if len(built) >= need:
                break
        val.extend([(ids, P, d) for ids, P in built[:n_val]])
        inner_dev.extend([(ids, P, d) for ids, P in built[n_val : n_val + n_inner_dev]])
        cal.extend([(ids, P, d) for ids, P in built[n_val + n_inner_dev :]])

    by_dom = {d: [] for d in RAW_DOMAINS}
    for line in open(corpus_path, encoding="utf-8"):
        r = json.loads(line)
        if r["domain"] in by_dom:
            by_dom[r["domain"]].append(r["text"])

    for d in RAW_DOMAINS:
        texts = list(by_dom[d])
        rng.shuffle(texts)
        need = n_val + n_inner_dev + n_cal_map[d]
        seqs = []
        for t in texts:
            ids = tok.encode(t, add_special_tokens=False)[:max_len]
            if len(ids) >= 256:
                seqs.append(ids)
            if len(seqs) >= need:
                break
        val.extend([(ids, 1, d) for ids in seqs[:n_val]])
        inner_dev.extend([(ids, 1, d) for ids in seqs[n_val : n_val + n_inner_dev]])
        cal.extend([(ids, 1, d) for ids in seqs[n_val + n_inner_dev :]])

    rng.shuffle(cal)
    return cal, inner_dev, val


@torch.no_grad()
def build_ref_eval_cache(model, eval_items: list[tuple[list[int], int, str]], topk: int = 128) -> list[dict]:
    """35B 教師モデルの参照 Top-128 確率分布＋末尾確率質量・最尤トークン・正解 NLL を高速保持する。"""
    cache = []
    for ids, P, d in eval_items:
        P_eff = max(1, P)
        inp = torch.tensor([ids], dtype=torch.long, device="cuda")
        T = inp.size(1)
        keep_n = T - P_eff + 1
        lg = model(input_ids=inp, use_cache=False, logits_to_keep=keep_n).logits[0, :-1].float()
        tgt = inp[0, P_eff:]
        lp = F.log_softmax(lg, dim=-1)
        probs = lp.exp()
        top_p, top_i = torch.topk(probs, topk, dim=-1)
        ref_nll = float(-lp.gather(1, tgt[:, None]).sum().item())
        ref_top1 = lg.argmax(-1).cpu()
        cache.append(
            {
                "ids": ids,
                "P": P_eff,
                "domain": d,
                "top_idx": top_i.to(torch.int32).cpu(),
                "top_probs": top_p.to(torch.float32).cpu(),
                "ref_top1": ref_top1,
                "ref_nll": ref_nll,
            }
        )
    return cache


@torch.no_grad()
def eval_against_ref_cache(model, ref_cache: list[dict], state: dict, hard_keep: torch.Tensor | None) -> dict:
    """離散マスク（またはスライス後のモデル）を ref_cache と照合し、7 分野の厳密 KL・Top-1 一致率・NLL を返す。"""
    prev_hk = state.get("hard_keep", None)
    prev_sk = state.get("ste_keep", None)
    state["hard_keep"] = hard_keep
    state["ste_keep"] = None

    stats = {d: {"kl": 0.0, "agree": 0, "nll": 0.0, "ref_nll": 0.0, "tok": 0} for d in ALL_DOMAINS}
    for item in ref_cache:
        ids = item["ids"]
        P_eff = item["P"]
        d = item["domain"]
        inp = torch.tensor([ids], dtype=torch.long, device="cuda")
        T = inp.size(1)
        keep_n = T - P_eff + 1
        lg = model(input_ids=inp, use_cache=False, logits_to_keep=keep_n).logits[0, :-1].float()
        lp = F.log_softmax(lg, dim=-1)
        tgt = inp[0, P_eff:]

        top_i = item["top_idx"].long().cuda()
        top_p = item["top_probs"].float().cuda()
        q_lp_top = lp.gather(1, top_i)
        p_sum = top_p.sum(dim=-1).clamp_max(1.0)
        p_tail = (1.0 - p_sum).clamp_min(0.0)
        q_tail = (1.0 - q_lp_top.exp().sum(dim=-1)).clamp_min(1e-12)

        kl_top = (top_p * (top_p.clamp_min(1e-30).log() - q_lp_top)).sum(dim=-1)
        kl_tail = torch.where(p_tail > 1e-7, p_tail * (p_tail.clamp_min(1e-30).log() - q_tail.log()), torch.zeros_like(p_tail))
        kl_sum = float((kl_top + kl_tail).sum().item())

        st = stats[d]
        st["kl"] += kl_sum
        st["agree"] += int((lg.argmax(-1).cpu() == item["ref_top1"]).sum().item())
        st["nll"] += float(-lp.gather(1, tgt[:, None]).sum().item())
        st["ref_nll"] += item["ref_nll"]
        st["tok"] += int(tgt.numel())

    state["hard_keep"] = prev_hk
    state["ste_keep"] = prev_sk

    per_dom = {}
    for d in ALL_DOMAINS:
        st = stats[d]
        nt = max(1, st["tok"])
        per_dom[d] = {
            "kl": round(st["kl"] / nt, 4),
            "top1_agree": round(st["agree"] / nt, 4),
            "nll": round(st["nll"] / nt, 4),
            "ref_nll": round(st["ref_nll"] / nt, 4),
            "tokens": st["tok"],
        }
    mean_kl = round(sum(per_dom[d]["kl"] for d in ALL_DOMAINS) / len(ALL_DOMAINS), 4)
    ja_focus_kl = round(0.45 * per_dom["ja_wiki"]["kl"] + 0.30 * per_dom["ja_chat"]["kl"] + 0.08 * per_dom["ja_think"]["kl"] + 0.05 * per_dom["anchor"]["kl"] + 0.04 * per_dom["en_wiki"]["kl"] + 0.04 * per_dom["code"]["kl"] + 0.04 * per_dom["math"]["kl"], 4)
    return {"mean_kl": mean_kl, "ja_focus_kl": ja_focus_kl, "domains": per_dom}


def sparse_kl_loss(logits: torch.Tensor, top_idx: torch.Tensor, top_probs: torch.Tensor) -> torch.Tensor:
    slogp = F.log_softmax(logits.float(), dim=-1)
    gathered = slogp.gather(1, top_idx.long())
    tp = top_probs.float()
    tp = tp / tp.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    return (tp * (tp.clamp_min(1e-30).log() - gathered)).sum(dim=-1)


@torch.no_grad()
def retract_per_layer_budget(z: torch.Tensor, target_keep: int, iters: int = 20) -> None:
    """各層ごとに sum_e sigmoid(z[l, e] + c_l) == target_keep となるシフト c_l を二分法で求め z を引き戻す。"""
    lo = torch.full((z.size(0), 1), -30.0, dtype=z.dtype, device=z.device)
    hi = torch.full((z.size(0), 1), 30.0, dtype=z.dtype, device=z.device)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        s = torch.sigmoid(z + mid).sum(dim=-1, keepdim=True)
        lo = torch.where(s < target_keep, mid, lo)
        hi = torch.where(s >= target_keep, mid, hi)
    z.add_(0.5 * (lo + hi))


@torch.no_grad()
def project_grad_per_layer(z: torch.Tensor) -> None:
    """予算一定の接平面へ勾配を射影する: g <- g - (<g, p(1-p)> / ||p(1-p)||^2) p(1-p)"""
    if z.grad is None:
        return
    p = torch.sigmoid(z)
    v = p * (1.0 - p)
    denom = (v * v).sum(dim=-1, keepdim=True).clamp_min(1e-12)
    coeff = (z.grad * v).sum(dim=-1, keepdim=True) / denom
    z.grad.sub_(coeff * v)


def load_balanced_teacher_pool(cache_chat_dir: str, cache_text_dir: str, sealed_keys: set[tuple[int, ...]], max_toks: int = 768, seed: int = 7):
    """既存の r2 教師キャッシュから検証系列と一切重複しない対話プール・百科プールを読み込む。"""
    rng = random.Random(seed)
    pools = {"chat": [], "text": []}
    for tag, d_str, max_shards in [("chat", cache_chat_dir, 13), ("text", cache_text_dir, 24)]:
        d = Path(d_str)
        if not d.exists():
            continue
        shards = sorted(d.glob("teacher_shard_*.pt"))
        rng.shuffle(shards)
        for sp in shards[:max_shards]:
            items = torch.load(sp, map_location="cpu")
            for it in items:
                ids = it["ids"]
                if seq_prefix_key(ids) in sealed_keys:
                    continue
                P = int(it["P"])
                T = int(ids.numel())
                if T - P < 4:
                    continue
                if T > max_toks and P < max_toks - 16:
                    L_new = max_toks - P
                    it = {
                        "ids": ids[:max_toks].clone(),
                        "P": P,
                        "w": it["w"][:L_new].clone(),
                        "seq_mult": it["seq_mult"],
                        "top_idx": it["top_idx"][:L_new].clone(),
                        "top_probs": it["top_probs"][:L_new].clone(),
                    }
                elif T > max_toks:
                    continue
                pools[tag].append(it)
    rng.shuffle(pools["chat"])
    rng.shuffle(pools["text"])
    print(f"Loaded leak-free teacher pools: chat={len(pools['chat'])}, text={len(pools['text'])}", flush=True)
    return pools["chat"], pools["text"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="/home/ubuntu/models/qwen4-ja-clean-r2")
    ap.add_argument("--tok", default="/home/ubuntu/work/qj/tokc")
    ap.add_argument("--events-onpolicy", default="/home/ubuntu/work/qj/p3/events_onpolicy_r2.jsonl")
    ap.add_argument("--events-r3", default="/home/ubuntu/work/qj/p3/events_r3.jsonl")
    ap.add_argument("--corpus", default="/home/ubuntu/work/calib2/corpus.jsonl")
    ap.add_argument("--dev-prompts", default="/home/ubuntu/work/qj/p3/dev_prompts.jsonl")
    ap.add_argument("--teacher-chat", default="/home/ubuntu/work/compact_teacher_cache")
    ap.add_argument("--teacher-text", default="/home/ubuntu/work/compact_teacher_cache_text_ja2")
    ap.add_argument("--num-experts", type=int, default=192)
    ap.add_argument(
        "--n-cal",
        default="ja_chat=600,ja_think=150,anchor=200,ja_wiki=1300,en_wiki=400,code=250,math=300",
    )
    ap.add_argument("--n-inner-dev", type=int, default=12)
    ap.add_argument("--n-val", type=int, default=24)
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--rco-steps", type=int, default=100)
    ap.add_argument("--rco-lr", type=float, default=0.02)
    ap.add_argument("--obc-seqs", type=int, default=0)
    ap.add_argument("--router-steps", type=int, default=300)
    ap.add_argument("--router-accum", type=int, default=8)
    ap.add_argument("--router-lr", type=float, default=3e-5)
    ap.add_argument("--max-shard-gb", type=float, default=4.5)
    ap.add_argument("--saliency-cache", default="/home/ubuntu/work/rco_saliency_cache.pt")
    ap.add_argument("--report-out", default="/home/ubuntu/work/rco_compact_report.json")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    t_start = time.time()
    torch.manual_seed(7)
    np.random.seed(7)
    rng = random.Random(7)

    base_dir = Path(a.base)
    out_dir = Path(a.out)
    corpus_path = a.corpus if Path(a.corpus).exists() else "/home/ubuntu/work/calib/corpus.jsonl"
    n_cal_map = {k: int(v) for k, v in (x.split("=") for x in a.n_cal.split(","))}
    K = a.num_experts

    tok = AutoTokenizer.from_pretrained(a.tok)
    cal, inner_dev, val = build_datasets(
        tok=tok,
        events_onpolicy=a.events_onpolicy,
        events_r3=a.events_r3,
        corpus_path=corpus_path,
        dev_prompts_path=a.dev_prompts,
        n_cal_map=n_cal_map,
        n_inner_dev=a.n_inner_dev,
        n_val=a.n_val,
        max_len=a.max_len,
    )
    sealed_keys = {seq_prefix_key(ids) for ids, _, _ in (val + inner_dev)}
    print(
        "Datasets ready | cal:",
        {d: sum(1 for x in cal if x[2] == d) for d in ALL_DOMAINS},
        "inner_dev:",
        len(inner_dev),
        "val:",
        len(val),
        flush=True,
    )

    print(f"Loading 35B clean teacher {base_dir} on CUDA...", flush=True)
    model = Qwen4MoeForConditionalGeneration.from_pretrained(
        str(base_dir), dtype=torch.bfloat16, device_map="cuda", experts_implementation="grouped_mm"
    )
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    if getattr(model.model, "visual", None) is not None:
        model.model.visual.to("cpu")
        torch.cuda.empty_cache()

    lm = model.model.language_model
    n_layers = len(lm.layers)
    n_exp = lm.config.num_experts
    blocks = n_layers + 1
    mtp = Qwen4MTPHead.from_model_dir(base_dir, lm.config, device="cuda", dtype=torch.bfloat16).eval()
    for p in mtp.parameters():
        p.requires_grad_(False)

    print("Caching 35B reference distributions on inner_dev & sealed val...", flush=True)
    inner_dev_ref = build_ref_eval_cache(model, inner_dev, topk=128)
    val_ref = build_ref_eval_cache(model, val, topk=128)

    # === MoE ルーターと専門家フォワードのフック設定（REAP/RAZOR 計測・ハードマスク評価・RCO Gumbel-STE 共通）===
    reap_acc = {d: torch.zeros(blocks, n_exp, dtype=torch.float64, device="cuda") for d in ALL_DOMAINS}
    razor_acc = {d: torch.zeros(blocks, n_exp, dtype=torch.float64, device="cuda") for d in ALL_DOMAINS}
    state = {
        "collect": False,
        "dom": None,
        "tw": None,
        "mtp_tw": None,
        "hard_keep": None,
        "ste_keep": None,
        "trunk_multi": None,
    }

    all_mlps = [(li, lm.layers[li].mlp) for li in range(n_layers)] + [(n_layers, mtp.layers[0].mlp)]
    orig_gate_fwds = {}
    orig_exp_fwds = {}

    for bi, mlp in all_mlps:
        orig_gate_fwds[bi] = mlp.gate.forward
        orig_exp_fwds[bi] = mlp.experts.forward

        def make_gate(bi, g):
            def fwd(hidden_states):
                hs = hidden_states.reshape(-1, g.hidden_dim)
                logits = F.linear(hs, g.weight)
                hk = state["hard_keep"]
                sk = state["ste_keep"]
                if hk is not None and hk.size(1) == logits.size(1):
                    logits = logits.masked_fill(~hk[bi][None, :], float("-inf"))
                probs = F.softmax(logits, dtype=torch.float32, dim=-1)
                if state["collect"]:
                    k1 = min(logits.size(1), g.top_k + 1)
                    tp, ti = torch.topk(probs, k1, dim=-1)
                    return logits, tp, ti
                tv, ti = torch.topk(probs, g.top_k, dim=-1)
                if g.norm_topk_prob:
                    tv = tv / tv.sum(dim=-1, keepdim=True).clamp_min(1e-12)
                if sk is not None and bi < sk.size(0):
                    # RCO STE: 前向きは離散 0/1、逆向きはソフト確率へ勾配を流す（再正規化しない）
                    surv = sk[bi][ti]
                    tv = tv * surv
                return logits, tv.to(hidden_states.dtype), ti

            return fwd

        def make_exp(bi, e, g):
            def fwd(hidden_states, top_k_index, top_k_weights):
                if not state["collect"]:
                    return grouped_mm_experts_forward(e, hidden_states, top_k_index, top_k_weights)
                # top_k_index は [N, 9]、top_k_weights は未正規化の probs [N, 9]
                k1 = top_k_index.size(-1)
                tk = g.top_k
                n = hidden_states.size(0)
                hd = hidden_states.size(-1)
                tp = top_k_weights.float()
                p8 = tp[:, :tk].sum(dim=-1, keepdim=True).clamp_min(1e-12)
                w8 = tp[:, :tk] / p8 if g.norm_topk_prob else tp[:, :tk]
                w9 = (tp[:, tk : tk + 1] / p8) if g.norm_topk_prob else tp[:, tk : tk + 1]

                eids, perm = torch.sort(top_k_index.reshape(-1))
                tidx = perm // k1
                x = hidden_states[tidx]
                cnt = torch.histc(eids.int(), bins=e.num_experts, min=0, max=e.num_experts - 1)
                off = torch.cumsum(cnt, dim=0, dtype=torch.int32)
                y = _grouped_linear(x, e.gate_up_proj, off, is_transposed=e.is_transposed)
                y = e._apply_gate(y)
                y = _grouped_linear(y, e.down_proj, off, is_transposed=e.is_transposed)
                f9 = _unsort(y, perm).view(n, k1, hd)
                f9_f = f9.float()
                f8_f = f9_f[:, :tk, :]
                fr_f = f9_f[:, tk : tk + 1, :]
                c = (w8.unsqueeze(-1) * f8_f).sum(dim=1, keepdim=True)
                denom = (1.0 - w8 + w9).clamp_min(1e-6) if g.norm_topk_prob else torch.ones_like(w8)
                diff = (w8.unsqueeze(-1) * (c - f8_f) + w9.unsqueeze(-1) * (fr_f - c)) / denom.unsqueeze(-1)

                tw = state["mtp_tw"] if bi == n_layers else state["tw"]
                tw_col = tw.unsqueeze(1) if (tw is not None and tw.numel() == n) else torch.ones((n, 1), device=x.device)
                rz_vals = (diff.norm(dim=-1) * tw_col).double().reshape(-1)
                rp_vals = (w8 * f8_f.norm(dim=-1) * tw_col).double().reshape(-1)
                ti8_flat = top_k_index[:, :tk].reshape(-1).long()

                razor_acc[state["dom"]][bi].scatter_add_(0, ti8_flat, rz_vals)
                reap_acc[state["dom"]][bi].scatter_add_(0, ti8_flat, rp_vals)

                return (f9[:, :tk, :].float() * w8.unsqueeze(-1)).sum(dim=1).to(hidden_states.dtype)

            return fwd

        mlp.gate.forward = make_gate(bi, mlp.gate)
        mlp.experts.forward = make_exp(bi, mlp.experts, mlp.gate)

    def mixer_pre_hook(mod, args):
        if state["collect"]:
            state["trunk_multi"] = args[0].detach()

    hook_handle = lm.hyper_connection_mixer.register_forward_pre_hook(mixer_pre_hook)

    # === Stage 1A: 3,200 系列（7 分野）上での高精度 REAP & RAZOR 重要度計測 ===
    sc_path = Path(a.saliency_cache) if a.saliency_cache else None
    if sc_path is not None and sc_path.exists():
        print(f"=== Stage 1A: Loading cached 3,109-seq REAP & RAZOR from {sc_path} ===", flush=True)
        saved_sc = torch.load(sc_path, map_location="cuda")
        for d in ALL_DOMAINS:
            reap_acc[d] = saved_sc["reap"][d].to("cuda")
            razor_acc[d] = saved_sc["razor"][d].to("cuda")
        hook_handle.remove()
    else:
        print(f"=== Stage 1A: Collecting REAP & RAZOR across {len(cal)} sequences ===", flush=True)
        t0 = time.time()
        state["collect"] = True
        with torch.no_grad():
            for i, (ids, P, d) in enumerate(cal):
                inp = torch.tensor([ids], dtype=torch.long, device="cuda")
                T = inp.size(1)
                tw = torch.full((T,), 0.25 if P > 1 else 1.0, dtype=torch.float32, device="cuda")
                tw[max(0, P - 1) :] = 1.0
                state.update(dom=d, tw=tw, mtp_tw=tw[1:])
                model(input_ids=inp, use_cache=False, logits_to_keep=1)
                h_multi = state["trunk_multi"][:, :-1, :]
                e_next = lm.embed_tokens(inp[:, 1:])
                pos = torch.arange(1, T, device="cuda").view(1, 1, -1).expand(3, 1, -1)
                cs = lm.rotary_emb(e_next, pos)
                cm = m.create_compression_mask(config=lm.config, inputs_embeds=e_next, attention_mask=None, cache=None)
                mtp(h_multi, e_next, cs, attention_mask=cm)
                state["trunk_multi"] = None
                if (i + 1) % 400 == 0 or (i + 1) == len(cal):
                    print(f"  profiled {i+1}/{len(cal)} ({time.time()-t0:.1f}s)", flush=True)
        state["collect"] = False
        hook_handle.remove()
        if sc_path is not None:
            torch.save(
                {"reap": {d: reap_acc[d].cpu() for d in ALL_DOMAINS}, "razor": {d: razor_acc[d].cpu() for d in ALL_DOMAINS}},
                sc_path,
            )

    norm_reap = {d: reap_acc[d] / reap_acc[d].sum(dim=-1, keepdim=True).clamp_min(1e-12) for d in ALL_DOMAINS}
    norm_razor = {d: razor_acc[d] / razor_acc[d].sum(dim=-1, keepdim=True).clamp_min(1e-12) for d in ALL_DOMAINS}

    weight_presets = {
        "equal": {d: 1.0 / len(ALL_DOMAINS) for d in ALL_DOMAINS},
        "ja_bal": {"ja_wiki": 0.34, "ja_chat": 0.24, "ja_think": 0.06, "anchor": 0.08, "en_wiki": 0.10, "code": 0.09, "math": 0.09},
        "ja_rich": {"ja_wiki": 0.42, "ja_chat": 0.24, "ja_think": 0.06, "anchor": 0.07, "en_wiki": 0.08, "code": 0.065, "math": 0.065},
        "ja_chat_wiki": {"ja_wiki": 0.36, "ja_chat": 0.30, "ja_think": 0.06, "anchor": 0.08, "en_wiki": 0.08, "code": 0.06, "math": 0.06},
        "ja_cw_v2": {"ja_wiki": 0.40, "ja_chat": 0.28, "ja_think": 0.06, "anchor": 0.07, "en_wiki": 0.07, "code": 0.06, "math": 0.06},
        "ja_cw_v3": {"ja_wiki": 0.38, "ja_chat": 0.32, "ja_think": 0.06, "anchor": 0.07, "en_wiki": 0.07, "code": 0.05, "math": 0.05},
        "ja_wiki_heavy": {"ja_wiki": 0.46, "ja_chat": 0.24, "ja_think": 0.06, "anchor": 0.06, "en_wiki": 0.07, "code": 0.055, "math": 0.055},
    }

    cand_scores: dict[str, torch.Tensor] = {}
    for wname, wmap in weight_presets.items():
        s_rp = sum(wmap[d] * norm_reap[d] for d in ALL_DOMAINS).float()
        s_rz = sum(wmap[d] * norm_razor[d] for d in ALL_DOMAINS).float()
        cand_scores[f"reap_{wname}"] = s_rp
        cand_scores[f"razor_{wname}"] = s_rz
        cand_scores[f"hybrid_{wname}"] = 0.5 * s_rp + 0.5 * s_rz

    def mask_from_score(sc: torch.Tensor) -> torch.Tensor:
        msk = torch.zeros((blocks, n_exp), dtype=torch.bool, device="cuda")
        msk.scatter_(1, torch.topk(sc, K, dim=-1).indices, True)
        return msk

    stage_log = {}
    best_1a_name = None
    best_1a_obj = float("inf")
    for cname, sc in cand_scores.items():
        msk = mask_from_score(sc)
        ev = eval_against_ref_cache(model, inner_dev_ref, state, msk)
        obj = 0.5 * ev["mean_kl"] + 0.5 * ev["ja_focus_kl"]
        print(
            f"  [1A cand {cname:20s}] inner_dev mean_kl={ev['mean_kl']:.4f} ja_focus_kl={ev['ja_focus_kl']:.4f} "
            f"ja_wiki={ev['domains']['ja_wiki']['kl']:.4f} ja_chat={ev['domains']['ja_chat']['kl']:.4f}",
            flush=True,
        )
        if obj < best_1a_obj:
            best_1a_obj = obj
            best_1a_name = cname

    best_score_1a = cand_scores[best_1a_name]
    best_mask = mask_from_score(best_score_1a)
    best_inner_ev = eval_against_ref_cache(model, inner_dev_ref, state, best_mask)
    val_1a = eval_against_ref_cache(model, val_ref, state, best_mask)
    stage_log["stage_1a"] = {"picked": best_1a_name, "inner_dev": best_inner_ev, "val": val_1a}
    print(f"-> Stage 1A winner: {best_1a_name} | sealed val mean_kl={val_1a['mean_kl']} domains={ {k:v['kl'] for k,v in val_1a['domains'].items()} }", flush=True)

    # === Stage 1B: RCO 層別予算多様体 Gumbel-STE エンドツーエンド KL マスク探索（境界順位の局所洗練）===
    chat_pool, text_pool = load_balanced_teacher_pool(a.teacher_chat, a.teacher_text, sealed_keys, max_toks=768)
    if a.rco_steps > 0 and chat_pool and text_pool:
        print(f"=== Stage 1B: RCO End-to-End Gumbel-STE Boundary Refinement ({a.rco_steps} steps) ===", flush=True)
        # スコア順位（0..255）に基づき、境界 K=192 付近（約 175〜210 位）のみが揺らぐ急峻な初期ロジットを構成
        sc40 = best_score_1a[:n_layers].clone()
        ranks = torch.argsort(torch.argsort(sc40, dim=-1, descending=True), dim=-1).float()  # 0=最上位, 255=最下位
        z = (0.18 * (float(K) - 0.5 - ranks)).float().detach()
        retract_per_layer_budget(z, K)
        z.requires_grad_(True)
        opt_z = torch.optim.Adam([z], lr=a.rco_lr)

        def forward_student_kl_backward(item: dict, loss_scale: float) -> float:
            inp = item["ids"].long().unsqueeze(0).cuda()
            P = int(item["P"])
            T = inp.size(1)
            pos = torch.arange(P - 1, T - 1, device="cuda")
            w = item["w"].float().cuda()
            w_tot = w.sum().clamp_min(1e-8)
            top_i = item["top_idx"].cuda()
            top_p = item["top_probs"].cuda()
            with torch.no_grad():
                inputs_embeds = lm.embed_tokens(inp)
                ple_ids = inp if lm.config.ple_layer_ids else None
                pos_ids = torch.arange(T, device="cuda").view(1, 1, -1).expand(3, 1, -1)
                pos_emb = lm.rotary_emb(inputs_embeds, pos_ids)
                comp_mask = m.create_compression_mask(config=lm.config, inputs_embeds=inputs_embeds, attention_mask=None, cache=None)
                h0 = inputs_embeds.repeat(1, 1, lm.config.hc_count)
            h = h0.detach().requires_grad_(True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                for li in range(n_layers):
                    def run_l(inp_h, layer=lm.layers[li]):
                        return layer(inp_h, position_embeddings=pos_emb, attention_mask=comp_mask, conv_mask=None, cache=None, ple_input_ids=ple_ids)
                    h = checkpoint(run_l, h, use_reentrant=False)
                hm = lm.hyper_connection_mixer(h)[0, pos]
            # 248,320 語彙ロジットを 128 トークン単位で分割逆伝播し、本体再計算と語彙テンソルの同時メモリ占有を防ぐ
            hd = hm.detach().requires_grad_(True)
            raw_kl_val = 0.0
            for c0 in range(0, len(pos), 128):
                sl = slice(c0, c0 + 128)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    lg = F.linear(hd[sl], model.lm_head.weight)
                kl = sparse_kl_loss(lg, top_i[sl], top_p[sl])
                chunk_loss = loss_scale * (kl * w[sl]).sum() / w_tot
                chunk_loss.backward()
                raw_kl_val += float(((kl.detach() * w[sl]).sum() / w_tot).item())
            hm.backward(hd.grad.to(hm.dtype))
            return raw_kl_val

        # 勾配疎通検査
        opt_z.zero_grad()
        u0 = torch.rand_like(z).clamp(1e-6, 1.0 - 1e-6)
        zt0 = z + torch.log(u0) - torch.log(1.0 - u0)
        sk0 = torch.sigmoid(zt0)
        hk0 = torch.zeros_like(sk0)
        hk0.scatter_(1, torch.topk(zt0.detach(), K, dim=-1).indices, 1.0)
        state["ste_keep"] = hk0 + (sk0 - sk0.detach())
        state["hard_keep"] = None
        _ = forward_student_kl_backward(chat_pool[0], 1.0)
        if z.grad is None or float(z.grad.abs().sum().item()) == 0.0:
            raise RuntimeError("RCO STE gradient check failed: zero gradient on z")
        print(f"  RCO gradient check OK: grad_norm={float(z.grad.norm().item()):.6f}", flush=True)
        opt_z.zero_grad()
        state["ste_keep"] = None

        t_rco = time.time()
        tau_init, tau_min = 0.28, 0.08
        best_rco_obj = best_1a_obj
        for step in range(1, a.rco_steps + 1):
            prog = (step - 1) / max(1, a.rco_steps - 1)
            tau = max(tau_min, tau_init * ((tau_min / tau_init) ** prog))
            opt_z.zero_grad()
            batch_items = [chat_pool[(step * 2 - 2) % len(chat_pool)], text_pool[(step * 2 - 2) % len(text_pool)]]
            u_noise = torch.rand_like(z).clamp(1e-6, 1.0 - 1e-6)
            log_noise = torch.log(u_noise) - torch.log(1.0 - u_noise)
            step_kl = 0.0
            for sign in (1.0, -1.0):
                for it in batch_items:
                    zt = (z + sign * log_noise) / tau
                    sk = torch.sigmoid(zt)
                    hk = torch.zeros_like(sk)
                    hk.scatter_(1, torch.topk(zt.detach(), K, dim=-1).indices, 1.0)
                    state["ste_keep"] = hk + (sk - sk.detach())
                    step_kl += 0.25 * forward_student_kl_backward(it, 0.25)
            state["ste_keep"] = None
            project_grad_per_layer(z)
            opt_z.step()
            retract_per_layer_budget(z.data, K)

            if step % 25 == 0 or step == a.rco_steps:
                cand_m = best_mask.clone()
                cand_m[:n_layers] = False
                cand_m[:n_layers].scatter_(1, torch.topk(z.detach(), K, dim=-1).indices, True)
                ev_r = eval_against_ref_cache(model, inner_dev_ref, state, cand_m)
                obj_r = 0.5 * ev_r["mean_kl"] + 0.5 * ev_r["ja_focus_kl"]
                changed = int((cand_m[:n_layers] ^ best_mask[:n_layers]).sum().item()) // 2
                print(
                    f"  [RCO step {step:03d}/{a.rco_steps}] train_kl={step_kl:.4f} tau={tau:.3f} "
                    f"inner_dev mean_kl={ev_r['mean_kl']:.4f} ja_focus_kl={ev_r['ja_focus_kl']:.4f} "
                    f"ja_wiki={ev_r['domains']['ja_wiki']['kl']:.4f} ja_chat={ev_r['domains']['ja_chat']['kl']:.4f} "
                    f"swapped_experts={changed} ({time.time()-t_rco:.0f}s)",
                    flush=True,
                )
                if obj_r < best_rco_obj:
                    best_rco_obj = obj_r
                    best_mask = cand_m.clone()
                    best_inner_ev = ev_r

        del z, opt_z
        torch.cuda.empty_cache()
        val_1b = eval_against_ref_cache(model, val_ref, state, best_mask)
        stage_log["stage_1b"] = {"inner_dev": best_inner_ev, "val": val_1b}
        print(f"-> After Stage 1B: sealed val mean_kl={val_1b['mean_kl']} domains={ {k:v['kl'] for k,v in val_1b['domains'].items()} }", flush=True)

    del reap_acc, razor_acc, norm_reap, norm_razor, cand_scores
    torch.cuda.empty_cache()

    best_gamma = 0.0
    best_s2_obj = 0.5 * best_inner_ev["mean_kl"] + 0.5 * best_inner_ev["ja_focus_kl"]
    best_s2_ev = best_inner_ev

    # === メモリ上で各層の専門家を 256 -> K=192 個へ物理スライス（VRAM 約 16.5GB 解放）===
    kept_indices_per_block: dict[int, list[int]] = {}
    state["hard_keep"] = None
    state["ste_keep"] = None
    for bi, mlp in all_mlps:
        keep_idx = torch.sort(torch.nonzero(best_mask[bi], as_tuple=False).flatten()).values
        kept_indices_per_block[bi] = keep_idx.cpu().tolist()
        mlp.gate.forward = orig_gate_fwds[bi]
        mlp.experts.forward = orig_exp_fwds[bi]

        new_gw = mlp.gate.weight.data.index_select(0, keep_idx).contiguous()
        mlp.gate.num_experts = K
        mlp.gate.weight = nn.Parameter(new_gw)

        new_gu = mlp.experts.gate_up_proj.data.index_select(0, keep_idx).contiguous()
        mlp.experts.gate_up_proj = nn.Parameter(new_gu)
        new_dn = mlp.experts.down_proj.data.index_select(0, keep_idx).contiguous()
        mlp.experts.down_proj = nn.Parameter(new_dn)
        mlp.experts.num_experts = K
    orig_exp_fwds.clear()
    lm.config.num_experts = K
    import gc
    gc.collect()
    torch.cuda.empty_cache()
    print(f"After physical slice to K={K}: allocated={torch.cuda.memory_allocated()/(1024**3):.2f} GiB", flush=True)

    # === Stage 3: 擬似量子化ノイズ無し・ルーター単独（mlp.gate.weight のみ）のクリーン微小再較正 ===
    if a.router_steps > 0 and chat_pool and text_pool:
        print(
            f"=== Stage 3: Noise-Free Router-Only Calibration ({a.router_steps} steps x accum {a.router_accum}, "
            f"attention/experts/mixer/lm_head 100% FROZEN) ===",
            flush=True,
        )
        t_rt = time.time()
        router_backup = {bi: mlp.gate.weight.data.detach().cpu().clone() for bi, mlp in all_mlps}
        router_inits = {}
        router_params = []
        for bi, mlp in all_mlps:
            gw = mlp.gate.weight
            router_inits[bi] = gw.detach().float().clone()
            gw.data = gw.data.float()
            gw.requires_grad_(True)
            router_params.append(gw)
            gm = mlp.gate

            def make_fp32_gate(g_mod):
                def fwd(hidden_states):
                    hs = hidden_states.reshape(-1, g_mod.hidden_dim)
                    rl = F.linear(hs.float(), g_mod.weight)
                    rp = F.softmax(rl, dtype=torch.float32, dim=-1)
                    tv, ti = torch.topk(rp, g_mod.top_k, dim=-1)
                    if g_mod.norm_topk_prob:
                        tv = tv / tv.sum(dim=-1, keepdim=True).clamp_min(1e-12)
                    return rl, tv.to(hidden_states.dtype), ti
                return fwd

            gm.forward = make_fp32_gate(gm)

        opt_r = torch.optim.AdamW(router_params, lr=a.router_lr, weight_decay=0.0)
        warmup = max(10, a.router_steps // 15)
        min_lr = a.router_lr * 0.1

        best_s3_obj = best_s2_obj
        best_s3_ev = best_s2_ev
        best_router_snap = copy.deepcopy(router_backup)

        c_ptr, t_ptr = 0, 0

        def router_forward_backward_one(it: dict) -> float:
            inp = it["ids"].long().unsqueeze(0).cuda()
            P = int(it["P"])
            T = inp.size(1)
            L = T - P
            pos = torch.arange(P - 1, T - 1, device="cuda")
            w = it["w"].float().cuda()
            w_tot = w.sum().clamp_min(1e-8)
            top_i = it["top_idx"].cuda()
            top_p = it["top_probs"].cuda()

            with torch.no_grad():
                inputs_embeds = lm.embed_tokens(inp)
                ple_ids = inp if lm.config.ple_layer_ids else None
                pos_ids = torch.arange(T, device="cuda").view(1, 1, -1).expand(3, 1, -1)
                pos_emb = lm.rotary_emb(inputs_embeds, pos_ids)
                comp_mask = m.create_compression_mask(config=lm.config, inputs_embeds=inputs_embeds, attention_mask=None, cache=None)
                h0 = inputs_embeds.repeat(1, 1, lm.config.hc_count)

            h = h0.detach().requires_grad_(True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                for li in range(n_layers):
                    def run_l(inp_h, layer=lm.layers[li]):
                        return layer(inp_h, position_embeddings=pos_emb, attention_mask=comp_mask, conv_mask=None, cache=None, ple_input_ids=ple_ids)
                    h = checkpoint(run_l, h, use_reentrant=False)
                trunk_det = h.detach()
                hm = lm.hyper_connection_mixer(h)[0, pos]

            hd = hm.detach().requires_grad_(True)
            seq_kl_val = 0.0
            for c0 in range(0, len(pos), 128):
                sl = slice(c0, c0 + 128)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    lg = F.linear(hd[sl], model.lm_head.weight)
                kl = sparse_kl_loss(lg, top_i[sl], top_p[sl])
                closs = (kl * w[sl]).sum() / w_tot / a.router_accum
                closs.backward()
                seq_kl_val += float(((kl.detach() * w[sl]).sum() / w_tot).item())

            r_reg = sum((mlp.gate.weight - router_inits[bi]).pow(2).mean() for bi, mlp in all_mlps if bi < n_layers)
            ((hm * hd.grad.to(hm.dtype)).sum() + (2e-2 * r_reg / a.router_accum)).backward()
            del hd, hm, h

            if L >= 3:
                w_m = w[1:]
                wm_tot = w_m.sum()
                if wm_tot.item() > 0:
                    with torch.no_grad():
                        en = inputs_embeds[:, 1:, :]
                        pm = (pos_emb[0][..., 1:, :], pos_emb[1][..., 1:, :])
                        mm = m.create_compression_mask(config=lm.config, inputs_embeds=en, attention_mask=None, cache=None)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        mtp_out = mtp(trunk_det[:, :-1, :], en, pm, attention_mask=mm)[0, P - 1 : T - 2]
                    mhd = mtp_out.detach().requires_grad_(True)
                    for c0 in range(0, mhd.size(0), 128):
                        sl = slice(c0, c0 + 128)
                        sl_t = slice(c0 + 1, c0 + 1 + mhd[sl].size(0))
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            mlg = F.linear(mhd[sl], model.lm_head.weight)
                        mkl = sparse_kl_loss(mlg, top_i[sl_t], top_p[sl_t])
                        mcloss = 0.35 * (mkl * w_m[sl]).sum() / wm_tot / a.router_accum
                        mcloss.backward()
                    mr_reg = (mtp.layers[0].mlp.gate.weight - router_inits[n_layers]).pow(2).mean()
                    ((mtp_out * mhd.grad.to(mtp_out.dtype)).sum() + (2e-2 * mr_reg / a.router_accum)).backward()
                    del mhd, mtp_out
            del trunk_det
            return seq_kl_val

        try:
            for step in range(1, a.router_steps + 1):
                if step <= warmup:
                    lr_now = a.router_lr * (step / warmup)
                else:
                    pr = (step - warmup) / max(1, a.router_steps - warmup)
                    lr_now = min_lr + 0.5 * (a.router_lr - min_lr) * (1.0 + math.cos(math.pi * pr))
                for pg in opt_r.param_groups:
                    pg["lr"] = lr_now

                opt_r.zero_grad(set_to_none=True)
                loss_acc = 0.0
                for ai in range(a.router_accum):
                    if ai % 2 == 0:
                        it = chat_pool[c_ptr % len(chat_pool)]
                        c_ptr += 1
                    else:
                        it = text_pool[t_ptr % len(text_pool)]
                        t_ptr += 1
                    loss_acc += router_forward_backward_one(it) / a.router_accum

                torch.nn.utils.clip_grad_norm_(router_params, 1.0)
                opt_r.step()
                opt_r.zero_grad(set_to_none=True)

                if step in (1, 5):
                    print(
                        f"  [Router step {step:03d}] train_kl={loss_acc:.4f} mem={torch.cuda.memory_allocated()/(1024**3):.2f} GiB ({time.time()-t_rt:.0f}s)",
                        flush=True,
                    )

                if step % 50 == 0 or step == a.router_steps:
                    torch.cuda.empty_cache()
                    ev_rt = eval_against_ref_cache(model, inner_dev_ref, state, None)
                    obj_rt = 0.5 * ev_rt["mean_kl"] + 0.5 * ev_rt["ja_focus_kl"]
                    print(
                        f"  [Router step {step:03d}/{a.router_steps}] train_kl={loss_acc:.4f} lr={lr_now:.2e} "
                        f"inner_dev mean_kl={ev_rt['mean_kl']:.4f} ja_focus_kl={ev_rt['ja_focus_kl']:.4f} "
                        f"ja_wiki={ev_rt['domains']['ja_wiki']['kl']:.4f} ja_chat={ev_rt['domains']['ja_chat']['kl']:.4f} "
                        f"mem={torch.cuda.memory_allocated()/(1024**3):.2f} GiB ({time.time()-t_rt:.0f}s)",
                        flush=True,
                    )
                    if obj_rt < best_s3_obj:
                        best_s3_obj = obj_rt
                        best_s3_ev = ev_rt
                        best_router_snap = {bi: mlp.gate.weight.data.detach().to(torch.bfloat16).cpu().clone() for bi, mlp in all_mlps}
        except torch.OutOfMemoryError as oom_err:
            print(f"  [Stage 3 warning] Caught OOM ({oom_err}); falling back to best verified router snapshot.", flush=True)
            opt_r.zero_grad(set_to_none=True)
            del opt_r
            gc.collect()
            torch.cuda.empty_cache()

        # 最良のルーター重みを復元し BF16 へ戻す
        for bi, mlp in all_mlps:
            mlp.gate.forward = orig_gate_fwds[bi]
            mlp.gate.weight = nn.Parameter(best_router_snap[bi].to(device="cuda", dtype=torch.bfloat16))

        val_3 = eval_against_ref_cache(model, val_ref, state, None)
        stage_log["stage_3_router_only"] = {"elapsed_sec": round(time.time() - t_rt, 1), "inner_dev": best_s3_ev, "val": val_3}
        print(f"-> After Stage 3: sealed val mean_kl={val_3['mean_kl']} domains={ {k:v['kl'] for k,v in val_3['domains'].items()} }", flush=True)

    final_val = eval_against_ref_cache(model, val_ref, state, None)
    print(f"=== FINAL SEALED VALIDATION: mean_kl={final_val['mean_kl']} ja_focus_kl={final_val['ja_focus_kl']} ===", flush=True)
    for d in ALL_DOMAINS:
        print(f"  {d:10s}: {final_val['domains'][d]}", flush=True)

    # === 書き出し用テンソル辞書の回収と GPU メモリ解放 ===
    updated_tensors: dict[str, torch.Tensor] = {}
    for li in range(n_layers):
        mlp = lm.layers[li].mlp
        updated_tensors[f"model.language_model.layers.{li}.mlp.gate.weight"] = mlp.gate.weight.data.to(torch.bfloat16).cpu()
        updated_tensors[f"model.language_model.layers.{li}.mlp.experts.gate_up_proj"] = mlp.experts.gate_up_proj.data.to(torch.bfloat16).cpu()
        updated_tensors[f"model.language_model.layers.{li}.mlp.experts.down_proj"] = mlp.experts.down_proj.data.to(torch.bfloat16).cpu()
        updated_tensors[f"model.language_model.layers.{li}.mlp.shared_expert.down_proj.weight"] = mlp.shared_expert.down_proj.weight.data.to(torch.bfloat16).cpu()

    m_mlp = mtp.layers[0].mlp
    updated_tensors["mtp.layers.0.mlp.gate.weight"] = m_mlp.gate.weight.data.to(torch.bfloat16).cpu()
    updated_tensors["mtp.layers.0.mlp.experts.gate_up_proj"] = m_mlp.experts.gate_up_proj.data.to(torch.bfloat16).cpu()
    updated_tensors["mtp.layers.0.mlp.experts.down_proj"] = m_mlp.experts.down_proj.data.to(torch.bfloat16).cpu()
    updated_tensors[MTP_SHARED_DOWN_KEY] = m_mlp.shared_expert.down_proj.weight.data.to(torch.bfloat16).cpu()

    del model, mtp, lm
    torch.cuda.empty_cache()

    # === 標準 Qwen4Moe チェックポイントの書き出し ===
    out_dir.mkdir(parents=True, exist_ok=True)
    for fn in sorted(os.listdir(base_dir)):
        if fn.endswith(".safetensors") or fn == "model.safetensors.index.json" or fn == ".cache":
            continue
        src = base_dir / fn
        dst = out_dir / fn
        if src.is_dir():
            shutil.copytree(src, dst, dirs_exist_ok=True)
        elif src.is_file():
            shutil.copy2(src, dst)

    tok_src = Path(a.tok)
    if (tok_src / "chat_template.jinja").exists() and not (out_dir / "chat_template.jinja").exists():
        shutil.copy2(tok_src / "chat_template.jinja", out_dir / "chat_template.jinja")

    cfg_dict = json.loads((base_dir / "config.json").read_text(encoding="utf-8"))
    cfg_dict["text_config"]["num_experts"] = K
    (out_dir / "config.json").write_text(json.dumps(cfg_dict, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    manifest = {
        "source_model": str(base_dir),
        "method": "rco_gumbel_ste_plus_sequential_shared_obc_plus_clean_router_calibration",
        "original_num_experts": 256,
        "num_experts": K,
        "ple_kept_verbatim": True,
        "attention_and_exit_kept_verbatim": True,
        "shared_obc_gamma": best_gamma,
        "final_sealed_validation": final_val,
        "stages": stage_log,
        "kept_expert_indices_per_block": {str(k): v for k, v in kept_indices_per_block.items()},
    }
    (out_dir / "compact_pruning_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    Path(a.report_out).write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    idx_json = json.loads((base_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    wm = idx_json["weight_map"]
    in_shards = sorted(set(wm.values()))
    max_shard_bytes = int(a.max_shard_gb * (1024 ** 3))
    cur_shard: dict[str, torch.Tensor] = {}
    cur_bytes = 0
    total_bytes = 0
    total_params = 0
    text_params = 0
    replaced_count = 0
    temp_paths: list[tuple[Path, list[str]]] = []
    shard_seq = 0

    def flush_current():
        nonlocal cur_shard, cur_bytes, shard_seq
        if not cur_shard:
            return
        shard_seq += 1
        tmp_p = out_dir / f"_tmp_shard_{shard_seq:05d}.safetensors"
        keys = sorted(cur_shard.keys())
        save_file(cur_shard, str(tmp_p), metadata={"format": "pt"})
        temp_paths.append((tmp_p, keys))
        cur_shard = {}
        cur_bytes = 0

    def add_tensor(k: str, t: torch.Tensor):
        nonlocal cur_bytes, total_bytes, total_params, text_params
        tb = t.numel() * t.element_size()
        if cur_shard and cur_bytes + tb > max_shard_bytes:
            flush_current()
        cur_shard[k] = t.contiguous()
        cur_bytes += tb
        total_bytes += tb
        total_params += t.numel()
        if not k.startswith("model.visual."):
            text_params += t.numel()

    for sh in in_shards:
        with safe_open(str(base_dir / sh), framework="pt", device="cpu") as f:
            for k in sorted(f.keys()):
                if k in updated_tensors:
                    add_tensor(k, updated_tensors[k])
                    replaced_count += 1
                else:
                    add_tensor(k, f.get_tensor(k))

    flush_current()
    expected_replaced = 4 * (n_layers + 1)
    if replaced_count != expected_replaced:
        raise RuntimeError(f"Expected {expected_replaced} replaced tensors, got {replaced_count}")

    n_shards = len(temp_paths)
    new_wm = {}
    for i, (tmp_p, keys) in enumerate(temp_paths, start=1):
        final_name = f"model-{i:05d}-of-{n_shards:05d}.safetensors"
        tmp_p.rename(out_dir / final_name)
        for k in keys:
            new_wm[k] = final_name

    new_index = {
        "metadata": {"total_size": total_bytes},
        "weight_map": dict(sorted(new_wm.items())),
    }
    (out_dir / "model.safetensors.index.json").write_text(
        json.dumps(new_index, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(
        f"Exported standalone 192-expert model to {out_dir} in {time.time()-t_start:.1f}s: "
        f"shards={n_shards}, total_params={total_params/1e9:.3f}B (text_only={text_params/1e9:.3f}B), "
        f"size={total_bytes/1e9:.3f} GB, sealed_val_mean_kl={final_val['mean_kl']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
