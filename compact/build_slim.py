"""診断結果（compact_saliency.pt）と頻度優先ベイズ Count-Sketch 折り畳みに基づき、
Qwen4-35B-A3B（第2版）から構造軽量化モデル（20B-A3B クラス）の標準 Qwen4Moe チェックポイントを生成する。

構造変更（すべて標準 Qwen4Moe 形式の範囲内・transformers / vLLM / llama.cpp 無改造で動作）:
1. PLE 19倍圧縮（--ple-vocab-base 524288 --ple-parts 16）:
   第 2 層の 41.0GB N-gram 辞書（ngram_vocab_size_base=10,000,000）を、3,760 万トークンの日本語・英語・コード学習コーパスによる
   頻度優先ベイズ Count-Sketch 折り畳みで 2.15GB（4bit 時約 0.60GB）へ圧縮（または --remove-ple で完全除去）。
2. 専門家半減（--num-experts 128）:
   本体 40 層および MTP 1 層の各層で REAP 重要度上位 K 個の専門家のみを残し、66.0GB → 33.0GB（4bit 時約 8.9〜10.0GB）へ半減。
"""
import argparse
import json
import math
import os
import re
import shutil
import time
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import AutoTokenizer
from transformers.models.qwen4_moe import modeling_qwen4_moe as m

LAYER_RE = re.compile(r"^model\.language_model\.layers\.(\d+)\.mlp\.(gate\.weight|experts\.gate_up_proj|experts\.down_proj)$")
MTP_RE = re.compile(r"^mtp\.layers\.0\.mlp\.(gate\.weight|experts\.gate_up_proj|experts\.down_proj)$")
PLE_SHARD_RE = re.compile(r"^model\.language_model\.layers\.1\.ple\.ple_embedding\.ngram_embedding\.shard_(\d+)\.weight$")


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


def build_folded_ple(
    base_dir: Path,
    tok_dir: str,
    corpus_dir: Path,
    new_base: int,
    new_parts: int,
    alpha: float = 0.05,
) -> tuple[list[int], list[int], list[torch.Tensor], float]:
    t0 = time.time()
    idx = json.loads((base_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    wm = idx["weight_map"]
    cfg = json.loads((base_dir / "config.json").read_text(encoding="utf-8"))["text_config"]

    old_base = int(cfg["ngram_vocab_size_base"])
    old_parts = int(cfg["split_ngram_parts"])
    divisor = int(cfg["make_ngram_vocab_size_divisible_by"])
    eos_id = cfg["eos_token_id"][0] if isinstance(cfg["eos_token_id"], list) else int(cfg["eos_token_id"])
    old_sizes, old_offsets, _, old_padded = compute_primes_and_offsets(old_base, divisor=divisor)
    new_sizes, new_offsets, new_tot, new_padded = compute_primes_and_offsets(new_base, divisor=divisor)
    if new_padded % new_parts != 0:
        raise ValueError(f"new_padded ({new_padded}) must be divisible by new_parts ({new_parts})")

    # 元の 128 シャード PLE 埋め込みと layer_multipliers を CPU メモリへ読み込む
    print(f"Loading original PLE shards ({old_parts} parts, {old_padded:,} rows) to CPU...", flush=True)
    mult_key = "model.language_model.layers.1.ple.ple_embedding.layer_multipliers"
    with safe_open(str(base_dir / wm[mult_key]), framework="pt", device="cpu") as f:
        mults = f.get_tensor(mult_key).long().cuda()

    shard_tensors = []
    for si in range(old_parts):
        sk = f"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{si}.weight"
        with safe_open(str(base_dir / wm[sk]), framework="pt", device="cpu") as f:
            shard_tensors.append(f.get_tensor(sk))
    old_weight_cpu = torch.cat(shard_tensors, dim=0)
    del shard_tensors
    D_head = old_weight_cpu.size(1)

    # 評価プロンプト（dev_prompts.jsonl）を除外した学習トークンストリームを構築
    tok = AutoTokenizer.from_pretrained(tok_dir)
    dev_set = set()
    dev_p = corpus_dir / "dev_prompts.jsonl"
    if dev_p.exists():
        for l in dev_p.open(encoding="utf-8"):
            if l.strip():
                dev_set.add(json.dumps(json.loads(l)["messages"], ensure_ascii=False))

    token_chunks = []
    for fn in ["events_train.jsonl", "events_r3.jsonl", "events_onpolicy_r2.jsonl"]:
        p = corpus_dir / fn
        if not p.exists():
            continue
        for l in p.open(encoding="utf-8"):
            r = json.loads(l)
            if json.dumps(r.get("messages"), ensure_ascii=False) in dev_set:
                continue
            s = tok.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=True, enable_thinking=False)
            token_chunks.extend(tok.encode(s, add_special_tokens=False) + r["answer_ids"] + [eos_id])

    for fn in ["self_labels.jsonl", "self_labels_r2.jsonl", "self_labels_think.jsonl"]:
        p = corpus_dir / fn
        if not p.exists():
            continue
        for l in p.open(encoding="utf-8"):
            r = json.loads(l)
            txt = (r.get("prompt") or "") + "\n" + (r.get("reasoning") or "") + "\n" + (r.get("answer") or "")
            if len(txt) > 20:
                token_chunks.extend(tok.encode(txt, add_special_tokens=False) + [eos_id])

    corpus_ids = torch.tensor(token_chunks, dtype=torch.long)
    del token_chunks
    print(f"Folding PLE across {corpus_ids.numel():,} tokens into base={new_base:,} ({new_padded:,} rows)...", flush=True)

    with torch.no_grad():
        prior_sum = torch.zeros((new_padded, D_head), dtype=torch.float32, device="cuda")
        prior_cnt = torch.zeros((new_padded,), dtype=torch.float32, device="cuda")
        for h in range(16):
            osz, ooff = old_sizes[h], old_offsets[h]
            nsz, noff = new_sizes[h], new_offsets[h]
            for s0 in range(0, osz, 1000000):
                s1 = min(osz, s0 + 1000000)
                cw = old_weight_cpu[ooff + s0 : ooff + s1].cuda().float()
                dst = (torch.arange(s0, s1, device="cuda") % nsz) + noff
                prior_sum.index_add_(0, dst, cw)
                prior_cnt.index_add_(0, dst, torch.ones_like(dst, dtype=torch.float32))
        prior_mean = prior_sum / prior_cnt.clamp_min(1.0).unsqueeze(-1)
        del prior_sum, prior_cnt

        e_sum = torch.zeros((new_padded, D_head), dtype=torch.float32, device="cuda")
        e_cnt = torch.zeros((new_padded,), dtype=torch.float32, device="cuda")
        old_sizes_t = torch.tensor(old_sizes, dtype=torch.long, device="cuda")
        old_offsets_t = torch.tensor(old_offsets, dtype=torch.long, device="cuda")
        new_sizes_t = torch.tensor(new_sizes, dtype=torch.long, device="cuda")
        new_offsets_t = torch.tensor(new_offsets, dtype=torch.long, device="cuda")

        for c0 in range(2, corpus_ids.numel(), 500000):
            c1 = min(corpus_ids.numel(), c0 + 500000)
            t_0 = corpus_ids[c0:c1].cuda()
            t_1 = corpus_ids[c0 - 1 : c1 - 1].cuda()
            t_2 = corpus_ids[c0 - 2 : c1 - 2].cuda()
            t_1 = torch.where(t_1 == eos_id, torch.full_like(t_1, eos_id), t_1)
            t_2 = torch.where((t_1 == eos_id) | (t_2 == eos_id), torch.full_like(t_2, eos_id), t_2)

            mix2 = torch.bitwise_xor(t_0 * mults[0], t_1 * mults[1])
            mix3 = torch.bitwise_xor(mix2, t_2 * mults[2])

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
        folded_w = ((alpha * prior_mean + e_sum) / (alpha + e_cnt.unsqueeze(-1))).to(torch.bfloat16).cpu()
        del e_sum, e_cnt, prior_mean, old_weight_cpu
        torch.cuda.empty_cache()

    rows_per_part = new_padded // new_parts
    new_shards = [folded_w[i * rows_per_part : (i + 1) * rows_per_part].contiguous() for i in range(new_parts)]
    print(
        f"PLE folded in {time.time() - t0:.1f}s: hit_rate={100*hit_rate:.1f}%, "
        f"{new_parts} parts x {rows_per_part} rows ({folded_w.numel()*2/1e9:.3f} GB BF16)",
        flush=True,
    )
    return new_sizes, new_offsets, new_shards, hit_rate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--saliency", required=True)
    ap.add_argument("--tok", default="/home/ubuntu/work/qj/tokc")
    ap.add_argument("--corpus-dir", default="/home/ubuntu/work/qj/p3")
    ap.add_argument("--num-experts", type=int, default=128)
    ap.add_argument("--ple-vocab-base", type=int, default=524288, help="0 の場合は PLE を完全除去、正なら指定サイズへベイズ折り畳み")
    ap.add_argument("--keep-ple", action="store_true", default=False, help="元の 10M PLE 辞書を無圧縮のまま保持する（llama.cpp では TENSOR_READ_LAZY により VRAM 0GB）")
    ap.add_argument("--ple-parts", type=int, default=16)
    ap.add_argument("--ple-alpha", type=float, default=0.05)
    ap.add_argument("--drop-visual", action="store_true", default=False)
    ap.add_argument("--max-shard-gb", type=float, default=4.5)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    base = Path(a.base)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    sal = torch.load(a.saliency, map_location="cpu")
    K = a.num_experts
    if K in sal["keep_by_k"]:
        keep_idx = sal["keep_by_k"][K]
    else:
        combined = sal["combined"]
        keep_idx = {
            bi: torch.sort(torch.topk(combined[bi], K, dim=-1).indices).values.tolist()
            for bi in range(combined.size(0))
        }
    mtp_block_idx = max(keep_idx.keys())

    keep_full_ple = bool(a.keep_ple)
    remove_ple = (a.ple_vocab_base <= 0) and not keep_full_ple
    folded_ple = None
    ple_hit_rate = None
    if not remove_ple and not keep_full_ple:
        folded_ple = build_folded_ple(
            base, a.tok, Path(a.corpus_dir), a.ple_vocab_base, a.ple_parts, alpha=a.ple_alpha
        )
        ple_hit_rate = folded_ple[3]

    # 非 safetensors ファイルをコピー（chat_template が transformers 単体でも動くよう tokc の chat_template も補完）
    for fn in sorted(os.listdir(base)):
        if fn.endswith(".safetensors") or fn == "model.safetensors.index.json" or fn == ".cache":
            continue
        src = base / fn
        dst = out / fn
        if src.is_dir():
            shutil.copytree(src, dst, dirs_exist_ok=True)
        elif src.is_file():
            shutil.copy2(src, dst)

    tok_src = Path(a.tok)
    if (tok_src / "chat_template.jinja").exists() and not (out / "chat_template.jinja").exists():
        shutil.copy2(tok_src / "chat_template.jinja", out / "chat_template.jinja")

    cfg = json.loads((base / "config.json").read_text(encoding="utf-8"))
    cfg["text_config"]["num_experts"] = K
    if remove_ple:
        cfg["text_config"]["ple_layer_ids"] = []
    elif not keep_full_ple:
        cfg["text_config"]["ple_layer_ids"] = [2]
        cfg["text_config"]["ngram_vocab_size_base"] = a.ple_vocab_base
        cfg["text_config"]["split_ngram_parts"] = a.ple_parts
    if a.drop_visual:
        cfg["language_model_only"] = True
    (out / "config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    slim_meta = {
        "source_model": str(base),
        "original_num_experts": 256,
        "num_experts": K,
        "original_ngram_vocab_size_base": 10000000,
        "ngram_vocab_size_base": 10000000 if keep_full_ple else (0 if remove_ple else a.ple_vocab_base),
        "split_ngram_parts": 128 if keep_full_ple else (0 if remove_ple else a.ple_parts),
        "ple_kept_verbatim": keep_full_ple,
        "ple_bayesian_prior_alpha": None if (remove_ple or keep_full_ple) else a.ple_alpha,
        "ple_bucket_hit_rate": ple_hit_rate,
        "visual_dropped": a.drop_visual,
        "ja_weight": sal.get("ja_weight", 0.75),
        "retention_summary": sal.get("retention_summary", {}).get(str(K), {}),
        "kept_expert_indices_per_block": {str(k): v for k, v in keep_idx.items()},
    }
    (out / "compact_pruning_manifest.json").write_text(
        json.dumps(slim_meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    idx = json.loads((base / "model.safetensors.index.json").read_text(encoding="utf-8"))
    wm = idx["weight_map"]
    in_shards = sorted(set(wm.values()))

    max_shard_bytes = int(a.max_shard_gb * (1024**3))
    cur_shard: dict[str, torch.Tensor] = {}
    cur_bytes = 0
    total_bytes = 0
    total_params = 0
    text_params = 0
    sliced_moe = 0
    temp_paths: list[tuple[Path, list[str]]] = []
    shard_seq = 0

    def flush_current():
        nonlocal cur_shard, cur_bytes, shard_seq
        if not cur_shard:
            return
        shard_seq += 1
        tmp_p = out / f"_tmp_shard_{shard_seq:05d}.safetensors"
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
        cur_shard[k] = t
        cur_bytes += tb
        total_bytes += tb
        total_params += t.numel()
        if not k.startswith("model.visual."):
            text_params += t.numel()

    for sh in in_shards:
        with safe_open(str(base / sh), framework="pt", device="cpu") as f:
            for k in sorted(f.keys()):
                if a.drop_visual and k.startswith("model.visual."):
                    continue
                if remove_ple and ".ple." in k:
                    continue
                if not remove_ple and not keep_full_ple:
                    if PLE_SHARD_RE.match(k):
                        continue  # 新しい 16 シャードを後で一括追加
                    if k == "model.language_model.layers.1.ple.ple_embedding.ngram_heads_offsets":
                        add_tensor(k, torch.tensor(folded_ple[1], dtype=torch.int64))
                        continue
                    if k == "model.language_model.layers.1.ple.ple_embedding.ngram_heads_vocab_sizes":
                        add_tensor(k, torch.tensor(folded_ple[0], dtype=torch.int64))
                        continue

                t = f.get_tensor(k)
                m_l = LAYER_RE.match(k)
                m_m = MTP_RE.match(k)
                if m_l:
                    li = int(m_l.group(1))
                    t = t.index_select(0, torch.tensor(keep_idx[li], dtype=torch.long)).contiguous()
                    sliced_moe += 1
                elif m_m:
                    t = t.index_select(0, torch.tensor(keep_idx[mtp_block_idx], dtype=torch.long)).contiguous()
                    sliced_moe += 1
                add_tensor(k, t)

    if not remove_ple and not keep_full_ple and folded_ple is not None:
        for si, st in enumerate(folded_ple[2]):
            sk = f"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{si}.weight"
            add_tensor(sk, st)

    flush_current()

    n_shards = len(temp_paths)
    new_wm = {}
    for i, (tmp_p, keys) in enumerate(temp_paths, start=1):
        final_name = f"model-{i:05d}-of-{n_shards:05d}.safetensors"
        tmp_p.rename(out / final_name)
        for k in keys:
            new_wm[k] = final_name

    new_index = {
        "metadata": {"total_size": total_bytes},
        "weight_map": dict(sorted(new_wm.items())),
    }
    (out / "model.safetensors.index.json").write_text(
        json.dumps(new_index, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(
        f"Done! shards={n_shards}, total_params={total_params/1e9:.3f}B (text_only={text_params/1e9:.3f}B), "
        f"total_size={total_bytes/1e9:.3f} GB ({total_bytes/(1024**3):.2f} GiB), sliced_moe={sliced_moe}",
        flush=True,
    )


if __name__ == "__main__":
    main()
