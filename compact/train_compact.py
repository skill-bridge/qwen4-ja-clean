"""構造軽量化モデルの統合蒸留（PLE 代替初期層 LoRA ＋ 全層ルータ再較正 ＋ 4bit 量子化耐性 STE 出口蒸留 ＋ MTP 自己蒸留）。

cache_teacher.py が保存したフルサイズ第2版（qwen4-ja-clean-r2）のクリーン日本語 Top-K 分布を教師とし、
軽量化後の生徒モデルに対して以下を単一ループで同時最適化する（推論時はすべて標準重みへ統合され追加計算ゼロ）:
1. 初期層 LoRA（既定: 第 1〜6 層の注意＋共有専門家）: 41GB の PLE 辞書除去による局所語彙特徴を吸収。
2. 全 40 層の専門家ルータ（mlp.gate.weight）微小再較正: 削減後に残った K 個の専門家への配分を滑らかに再調整。
3. 出口層 LoRA（既定: 第 32〜39 層）＋ hyper_connection_mixer ＋ lm_head 低ランク差分 ＋ 文字種共有文脈ゲート:
   結合重み W + BA に対して group-32 4bit 擬似量子化（STE）を掛けて学習し、GGUF 4bit 化後の劣化と混入再発を相殺。
4. MTP（1層投機的ヘッド）の日本語自己蒸留: 軽量化後の本体マルチストリーム出力から次々トークンのクリーン日本語分布を予測させ、
   MTP 投機的デコードの採択率と生成速度を高める。
"""
import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers import AutoTokenizer, Qwen4MoeForConditionalGeneration
from transformers.integrations.moe import _grouped_linear, _unsort, _weighted_sum
from transformers.models.qwen4_moe.modeling_qwen4_moe import create_compression_mask

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "p1"))
from mtp_module import Qwen4MTPHead  # noqa: E402
from prep_items import bytes_table  # noqa: E402

GATE_CLASSES = [
    "hangul", "zh_simp", "zh_trad", "han_other", "script_other", "part_hangul",
    "latin_lower", "latin_cap", "latin_ext",
]
LATEX_CMD_TOKEN = __import__("re").compile(r"^\s*\\[A-Za-z]+\s*$")
SAFE_UNIT_TOKENS = {
    "km", "cm", "mm", "kg", "mg", "ml", "ms", "ns", "hz", "khz", "mhz", "ghz",
    "kb", "mb", "gb", "tb", "px", "pt", "db", "ph", "vs", "ii", "iii", "iv",
}


def is_latin_ext(cp: int) -> bool:
    return 0x00C0 <= cp <= 0x024F and cp not in (0x00D7, 0x00F7)


def fake_quant_ste(w: torch.Tensor, bits: int = 4, group_size: int = 32) -> torch.Tensor:
    orig_shape = w.shape
    numel = w.numel()
    if numel % group_size != 0:
        return w
    wf = w.reshape(-1, group_size)
    qmax = (1 << (bits - 1)) - 1
    scale = wf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / float(qmax)
    wq = (wf / scale).round().clamp(-qmax, qmax) * scale
    wq = wq.reshape(orig_shape)
    return w + (wq - w).detach()


class QATLoRA(nn.Module):
    def __init__(self, base: nn.Linear, r: int, alpha: float, qat_bits: int = 4):
        super().__init__()
        self.base = base
        self.A = nn.Parameter(
            torch.randn(r, base.in_features, device=base.weight.device, dtype=torch.float32)
            / math.sqrt(base.in_features)
        )
        self.B = nn.Parameter(torch.zeros(base.out_features, r, device=base.weight.device, dtype=torch.float32))
        self.scale = alpha / r
        self.qat_bits = qat_bits
        self.qat_on = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.qat_on and self.qat_bits > 0:
            delta = ((self.B @ self.A) * self.scale).to(self.base.weight.dtype)
            w_eff = fake_quant_ste(self.base.weight + delta, bits=self.qat_bits, group_size=32)
            return F.linear(x, w_eff, self.base.bias)
        y = self.base(x)
        return y + ((x.float() @ self.A.T) @ self.B.T * self.scale).to(y.dtype)


def sparse_kl_loss(logits: torch.Tensor, top_idx: torch.Tensor, top_probs: torch.Tensor) -> torch.Tensor:
    """教師の Top-K 確率分布と生徒の全語彙 log_softmax の間の正確な KL 情報量を計算する。
    log_softmax は全 248,320 語彙に対して取るため、Top-K 外の外国語トークンへの確率漏れにも正確な抑制勾配が掛かる。
    """
    slogp = F.log_softmax(logits.float(), dim=-1)
    gathered_slogp = slogp.gather(1, top_idx.long())
    tp = top_probs.float()
    tp = tp / tp.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    kl = (tp * (tp.clamp_min(1e-30).log() - gathered_slogp)).sum(dim=-1)
    return kl


def attach_loras(root_mod: nn.Module, prefix: str, targets: list[str], rank: int, qat_bits: int, store: dict):
    for name, mod in list(root_mod.named_modules()):
        if "indexer." in name or "experts." in name:
            continue
        if isinstance(mod, nn.Linear) and any(name == t or name.endswith("." + t) for t in targets):
            parent = root_mod.get_submodule(name.rsplit(".", 1)[0]) if "." in name else root_mod
            lo = QATLoRA(mod, rank, float(rank), qat_bits=qat_bits)
            setattr(parent, name.rsplit(".", 1)[-1], lo)
            store[f"{prefix}.{name}"] = lo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slim-model", required=True)
    ap.add_argument("--tok", default="/home/ubuntu/work/qj/tokc")
    ap.add_argument("--teacher-cache", required=True)
    ap.add_argument("--classes", default="/home/ubuntu/work/qj/p1/token_class.json")
    ap.add_argument("--early-layers", default="1,2,3,4,5,6")
    ap.add_argument("--exit-layers", default="32,33,34,35,36,37,38,39")
    ap.add_argument(
        "--targets",
        default="q_proj,k_proj,v_proj,o_proj,in_proj_z,out_proj,gate_proj,up_proj,down_proj,key_proj,value_proj",
    )
    ap.add_argument("--rank", type=int, default=32)
    # 残した専門家そのものへの低ランク補正（0 で無効）。削った専門家の知識を、残した専門家の重みへ直接移すために使う。
    ap.add_argument("--expert-lora-rank", type=int, default=0)
    ap.add_argument("--expert-lora-layers", default="", help="カンマ区切りの層番号。空なら全層")
    ap.add_argument("--head-rank", type=int, default=128)
    ap.add_argument("--train-routers", action="store_true", default=True)
    ap.add_argument("--no-train-routers", action="store_false", dest="train_routers")
    ap.add_argument("--router-start-layer", type=int, default=0)
    ap.add_argument("--train-mixer", action="store_true", default=True)
    ap.add_argument("--no-train-mixer", action="store_false", dest="train_mixer")
    ap.add_argument("--freeze-head", action="store_true", default=False)
    ap.add_argument("--chat-only-head", action="store_true", default=False, help="P==1（非対話の生文章）では lm_head 差分と文字種ゲートを更新せず、対話回答の整合を保護する")
    ap.add_argument("--max-shards-per-dir", type=int, default=0, help="正なら各教師キャッシュフォルダから読み込む最大シャード数を制限する")
    ap.add_argument("--train-mtp", action="store_true", default=True)
    ap.add_argument("--qat-prob", type=float, default=0.5)
    ap.add_argument("--qat-bits", type=int, default=4)
    ap.add_argument("--router-l2", type=float, default=1e-2)
    ap.add_argument("--mtp-loss-weight", type=float, default=0.35)
    ap.add_argument("--lr", type=float, default=1.2e-4)
    ap.add_argument("--min-lr", type=float, default=1.5e-5)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--chunk", type=int, default=128)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(a), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    torch.manual_seed(0)
    rng = random.Random(0)

    tok = AutoTokenizer.from_pretrained(a.tok)
    token_bytes = bytes_table(tok)

    print(f"Loading slim student {a.slim_model} (grouped_mm)...", flush=True)
    model = Qwen4MoeForConditionalGeneration.from_pretrained(
        a.slim_model, dtype=torch.bfloat16, device_map="cuda", experts_implementation="grouped_mm"
    )
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    if hasattr(model.model, "visual") and model.model.visual is not None:
        model.model.visual.to("cpu")
        torch.cuda.empty_cache()

    lm = model.model.language_model
    layers = lm.layers
    early_layers = [int(x) for x in a.early_layers.split(",") if x.strip()]
    exit_layers = [int(x) for x in a.exit_layers.split(",") if x.strip()]
    train_layers = sorted(set(early_layers + exit_layers))
    router_layer_ids = list(range(a.router_start_layer, len(layers))) if a.train_routers else []
    L0 = min(train_layers + router_layer_ids) if (train_layers or router_layer_ids) else 0
    targets = [x.strip() for x in a.targets.split(",") if x.strip()]

    loras: dict[str, QATLoRA] = {}
    for li in train_layers:
        attach_loras(layers[li], f"model.language_model.layers.{li}", targets, a.rank, a.qat_bits, loras)

    # 専門家ごとの低ランク補正: W_eff[e] = W[e] + B[e] @ A[e]（gate_up_proj [E, 2I, H]・down_proj [E, H, I]）。
    # 推論時は merge_compact.py が W へ足し込むので計算量は増えない。4bit 擬似量子化（STE）は他の補正と同じ確率で掛ける。
    elora: dict[int, dict] = {}
    if a.expert_lora_rank > 0:
        el_layers = [int(x) for x in a.expert_lora_layers.split(",") if x.strip()] or list(range(len(layers)))
        r = a.expert_lora_rank
        for li in el_layers:
            e = layers[li].mlp.experts
            E, I2, H_ = e.gate_up_proj.shape
            I = e.down_proj.shape[2]
            P = {
                "A_gu": nn.Parameter(torch.randn(E, r, H_, device="cuda") / math.sqrt(H_)),
                "B_gu": nn.Parameter(torch.zeros(E, I2, r, device="cuda")),
                "A_d": nn.Parameter(torch.randn(E, r, I, device="cuda") / math.sqrt(I)),
                "B_d": nn.Parameter(torch.zeros(E, H_, r, device="cuda")),
                "qat": False,
            }
            elora[li] = P

            def make_fwd(e=e, P=P):
                def fwd(hidden_states, top_k_index, top_k_weights):
                    dt = e.gate_up_proj.dtype
                    w_gu = e.gate_up_proj + torch.bmm(P["B_gu"].to(dt), P["A_gu"].to(dt))
                    w_d = e.down_proj + torch.bmm(P["B_d"].to(dt), P["A_d"].to(dt))
                    if P["qat"] and a.qat_bits > 0:
                        w_gu = fake_quant_ste(w_gu, bits=a.qat_bits, group_size=32)
                        w_d = fake_quant_ste(w_d, bits=a.qat_bits, group_size=32)
                    k = top_k_index.size(-1)
                    n = hidden_states.size(0)
                    hd = hidden_states.size(-1)
                    sw = top_k_weights.reshape(-1)
                    eids, perm = torch.sort(top_k_index.reshape(-1))
                    x = hidden_states[perm // k]
                    cnt = torch.histc(eids.int(), bins=e.num_experts, min=0, max=e.num_experts - 1)
                    off = torch.cumsum(cnt, dim=0, dtype=torch.int32)
                    y = _grouped_linear(x, w_gu, off, is_transposed=e.is_transposed)
                    y = e._apply_gate(y)
                    y = _grouped_linear(y, w_d, off, is_transposed=e.is_transposed)
                    y = _unsort(y, perm)
                    return _weighted_sum(y.view(n, k, hd), sw.view(n, k)).to(hidden_states.dtype)
                return fwd

            e.forward = make_fwd()

    # ルータ再較正（router_layer_ids の mlp.gate.weight を FP32 で微調整）
    router_params = []
    router_inits = []
    router_lids = []
    if router_layer_ids:
        for li in router_layer_ids:
            gw = layers[li].mlp.gate.weight
            init_copy = gw.detach().clone().float()
            gw.data = gw.data.float()
            gw.requires_grad_(True)
            router_params.append(gw)
            router_inits.append(init_copy)
            router_lids.append(li)
            # ルータの F.linear が入力 BF16 × FP32 重みで型不一致にならないようラップ
            gate_mod = layers[li].mlp.gate

            def make_fp32_gate_fwd(gm):
                def fwd(hidden_states):
                    hs = hidden_states.reshape(-1, gm.hidden_dim)
                    router_logits = F.linear(hs.float(), gm.weight)
                    router_probs = F.softmax(router_logits, dtype=torch.float, dim=-1)
                    router_top_value, router_indices = torch.topk(router_probs, gm.top_k, dim=-1)
                    if gm.norm_topk_prob:
                        router_top_value = router_top_value / router_top_value.sum(dim=-1, keepdim=True).clamp_min(1e-12)
                    return router_logits, router_top_value.to(hidden_states.dtype), router_indices

                return fwd

            gate_mod.forward = make_fp32_gate_fwd(gate_mod)

    # lm_head 低ランク差分 + 文字種共有文脈ゲート
    head = model.lm_head.weight  # V x H
    V, H = head.shape
    hA = nn.Parameter(torch.randn(a.head_rank, H, device="cuda", dtype=torch.float32) / math.sqrt(H))
    hB = nn.Parameter(torch.zeros(V, a.head_rank, device="cuda", dtype=torch.float32))

    cd = json.loads(Path(a.classes).read_text(encoding="utf-8"))
    names = cd["names"]
    cls_list = list(cd["cls"])
    exempt_tok_ids = set()
    latin_ext_ids = set()
    for tid in range(min(V, len(cls_list))):
        cname = names[cls_list[tid]]
        try:
            s = token_bytes(tid).decode("utf-8")
        except Exception:
            continue
        if cname in ("latin_lower", "latin_cap"):
            if LATEX_CMD_TOKEN.match(s) or s.strip().lower() in SAFE_UNIT_TOKENS:
                exempt_tok_ids.add(tid)
        elif cname == "sym" and any(is_latin_ext(ord(ch)) for ch in s):
            latin_ext_ids.add(tid)

    gate_map = {names.index(cn): gi + 1 for gi, cn in enumerate(GATE_CLASSES) if cn in names}
    ext_gate_col = GATE_CLASSES.index("latin_ext") + 1
    g_idx_cpu = []
    for tid in range(V):
        if tid in exempt_tok_ids:
            g_idx_cpu.append(0)
        elif tid in latin_ext_ids:
            g_idx_cpu.append(ext_gate_col)
        else:
            g_idx_cpu.append(gate_map.get(cls_list[tid], 0))
    g_idx = torch.tensor(g_idx_cpu, dtype=torch.long, device="cuda")
    gate_raw = nn.Parameter(torch.zeros(len(GATE_CLASSES), H, device="cuda", dtype=torch.float32))

    mixer = lm.hyper_connection_mixer
    if a.train_mixer:
        mixer.float()
        for p in mixer.parameters():
            p.requires_grad_(True)

    # MTP 自己蒸留用ヘッド
    mtp = None
    mtp_loras: dict[str, QATLoRA] = {}
    mtp_params = []
    if a.train_mtp:
        mtp = Qwen4MTPHead.from_model_dir(a.slim_model, lm.config, device="cuda", dtype=torch.bfloat16)
        mtp.eval()
        for p in mtp.parameters():
            p.requires_grad_(False)
        attach_loras(mtp.layers[0], "mtp.layers.0", targets, a.rank, a.qat_bits, mtp_loras)
        # fc_embedding, fc_hidden, pre_fc_norms, hyper_connection_mixer, mtp router gate も微調整
        for sub_name in ["pre_fc_norm_embedding", "pre_fc_norm_hidden", "fc_embedding", "fc_hidden", "hyper_connection_mixer"]:
            sub_m = getattr(mtp, sub_name)
            sub_m.float()
            for p in sub_m.parameters():
                p.requires_grad_(True)
                mtp_params.append(p)
        # fc_embedding / fc_hidden が BF16 入力を受け取れるよう変換
        orig_fce, orig_fch = mtp.fc_embedding.forward, mtp.fc_hidden.forward
        mtp.fc_embedding.forward = lambda x: orig_fce(x.float()).to(torch.bfloat16)
        mtp.fc_hidden.forward = lambda x: orig_fch(x.float()).to(torch.bfloat16)
        mtp.hyper_connection_mixer.forward = (
            lambda x, _f=mtp.hyper_connection_mixer.forward: _f(x.float()).to(torch.bfloat16)
        )
        if a.train_routers:
            mtp_gw = mtp.layers[0].mlp.gate.weight
            mtp_gw.data = mtp_gw.data.float()
            mtp_gw.requires_grad_(True)
            mtp_params.append(mtp_gw)
            mtp_gm = mtp.layers[0].mlp.gate

            def mtp_gate_fwd(hidden_states):
                hs = hidden_states.reshape(-1, mtp_gm.hidden_dim)
                rl = F.linear(hs.float(), mtp_gm.weight)
                rp = F.softmax(rl, dtype=torch.float, dim=-1)
                tv, ti = torch.topk(rp, mtp_gm.top_k, dim=-1)
                if mtp_gm.norm_topk_prob:
                    tv = tv / tv.sum(dim=-1, keepdim=True).clamp_min(1e-12)
                return rl, tv.to(hidden_states.dtype), ti

            mtp_gm.forward = mtp_gate_fwd
        mtp_params.extend([p for lo in mtp_loras.values() for p in (lo.A, lo.B)])

    lora_params = [p for lo in loras.values() for p in (lo.A, lo.B)]
    if not a.freeze_head:
        lora_params += [hA, hB]
    lora_params += [P[k] for P in elora.values() for k in ("A_gu", "B_gu", "A_d", "B_d")]
    param_groups = [
        {"params": lora_params, "lr": a.lr, "base_lr": a.lr, "weight_decay": 0.0},
    ]
    if not a.freeze_head:
        param_groups.append({"params": [gate_raw], "lr": a.lr, "base_lr": a.lr, "weight_decay": 1e-2})
    if router_params:
        param_groups.append({"params": router_params, "lr": a.lr * 0.25, "base_lr": a.lr * 0.25, "weight_decay": 0.0})
    if a.train_mixer:
        param_groups.append(
            {"params": list(mixer.parameters()), "lr": a.lr * 0.2, "base_lr": a.lr * 0.2, "weight_decay": 0.0}
        )
    if mtp_params:
        param_groups.append({"params": mtp_params, "lr": a.lr, "base_lr": a.lr, "weight_decay": 0.0})

    all_params = [p for g in param_groups for p in g["params"]]
    print(
        f"Trunk LoRAs={len(loras)} (L0={L0}), expert LoRA layers={len(elora)}, routers={len(router_params)}, MTP LoRAs={len(mtp_loras)}, "
        f"trainable_params={sum(p.numel() for p in all_params):,}",
        flush=True,
    )
    opt = torch.optim.AdamW(param_groups)

    # 教材は複数の記録先（会話の記録 cache_teacher.py・知識の文章の記録 cache_teacher_text.py）をカンマ区切りで束ねられる
    cache_dirs = [Path(x) for x in a.teacher_cache.split(",") if x.strip()]
    shard_files = []
    total_seqs = 0
    for d in cache_dirs:
        d_shards = sorted(d.glob("teacher_shard_*.pt"))
        if a.max_shards_per_dir > 0 and len(d_shards) > a.max_shards_per_dir:
            d_shards = list(d_shards)
            rng.shuffle(d_shards)
            d_shards = sorted(d_shards[: a.max_shards_per_dir])
            total_seqs += sum(len(torch.load(sp, map_location="cpu")) for sp in d_shards)
        else:
            total_seqs += json.loads((d / "meta.json").read_text(encoding="utf-8"))["kept_seqs"]
        shard_files.extend(d_shards)
    total_steps = max(1, math.ceil(total_seqs * a.epochs / a.accum))
    warmup_steps = max(5, int(total_steps * 0.05))

    def update_lr(cur_step):
        if cur_step < warmup_steps:
            mult = (cur_step + 1) / warmup_steps
        else:
            prog = min(1.0, (cur_step - warmup_steps) / max(1, total_steps - warmup_steps))
            cosine = 0.5 * (1.0 + math.cos(math.pi * prog))
            min_ratio = a.min_lr / a.lr
            mult = min_ratio + (1.0 - min_ratio) * cosine
        for g in opt.param_groups:
            g["lr"] = g["base_lr"] * mult

    def set_qat(flag: bool):
        for lo in loras.values():
            lo.qat_on = flag
        for lo in mtp_loras.values():
            lo.qat_on = flag
        for P in elora.values():
            P["qat"] = flag

    log = open(out / "train.log", "a", encoding="utf-8")
    step = 0
    update_lr(0)
    t0 = time.time()

    for ep in range(a.epochs):
        ep_shards = list(shard_files)
        rng.shuffle(ep_shards)
        run = {"kl": 0.0, "kl_ev": 0.0, "kl_mtp": 0.0, "n": 0, "n_ev": 0, "n_mtp": 0}
        pending = 0
        seq_seen = 0

        for sh_p in ep_shards:
            items = torch.load(sh_p, map_location="cpu")
            rng.shuffle(items)
            for item in items:
                seq_seen += 1
                inp = item["ids"].long().unsqueeze(0).to("cuda")  # [1, T]
                P = int(item["P"])
                T = inp.size(1)
                L = T - P
                if L < 2:
                    continue
                pos = torch.arange(P - 1, T - 1, device="cuda")
                w = item["w"].float().to("cuda")
                w_total = w.sum()
                if w_total.item() <= 0:
                    continue
                seq_mult = float(item["seq_mult"])
                top_idx = item["top_idx"].to("cuda")  # [L, K]
                top_probs = item["top_probs"].to("cuda")  # [L, K]

                qat_now = rng.random() < a.qat_prob
                set_qat(qat_now)

                # 前処理（embed_tokens, rotary_emb, masks）を Qwen4MoeTextModel と同じ式で作る
                with torch.no_grad():
                    inputs_embeds = lm.embed_tokens(inp)
                    ple_ids = inp if lm.config.ple_layer_ids else None
                    pos_ids = torch.arange(T, device="cuda").view(1, 1, -1).expand(3, 1, -1)
                    position_embeddings = lm.rotary_emb(inputs_embeds, pos_ids)
                    comp_mask = create_compression_mask(
                        config=lm.config, inputs_embeds=inputs_embeds, attention_mask=None, cache=None
                    )
                    h = inputs_embeds.repeat(1, 1, lm.config.hc_count)
                    for li in range(0, L0):
                        h = layers[li](
                            h,
                            position_embeddings=position_embeddings,
                            attention_mask=comp_mask,
                            conv_mask=None,
                            cache=None,
                            ple_input_ids=ple_ids,
                        )

                h = h.detach().requires_grad_(True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    for li in range(L0, len(layers)):

                        def run_layer(inp_h, layer=layers[li]):
                            return layer(
                                inp_h,
                                position_embeddings=position_embeddings,
                                attention_mask=comp_mask,
                                conv_mask=None,
                                cache=None,
                                ple_input_ids=ple_ids,
                            )

                        h = checkpoint(run_layer, h, use_reentrant=False)
                    trunk_multi_detached = h.detach()
                    hm = mixer(h.float() if a.train_mixer else h)[0, pos]
                    if qat_now:
                        # 凍結バックボーン全体の 4bit 量子化微小揺らぎ（RMS ~1.2%）への出口耐性も付与
                        hm = hm + (torch.randn_like(hm) * (hm.detach().norm(dim=-1, keepdim=True) / math.sqrt(H) * 0.012))

                hd = hm.detach().requires_grad_(True)
                loss_tot = torch.zeros((), device="cuda")
                ev_kl = torch.zeros((), device="cuda")
                use_head_delta = (not a.freeze_head) and not (a.chat_only_head and P <= 1)
                hA_eff = hA if use_head_delta else hA.detach()
                hB_eff = hB if use_head_delta else hB.detach()
                gr_eff = gate_raw if use_head_delta else gate_raw.detach()
                for c0 in range(0, len(pos), a.chunk):
                    sl = slice(c0, c0 + a.chunk)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        if a.freeze_head:
                            lg = (hd[sl].to(head.dtype) @ head.T).float()
                        else:
                            lg = (hd[sl].to(head.dtype) @ head.T).float() + ((hd[sl].float() @ hA_eff.T) @ hB_eff.T)
                    if not a.freeze_head:
                        gate_scores = F.pad(hd[sl].float() @ gr_eff.T, (1, 0))
                        lg = lg + gate_scores[:, g_idx]
                    kl = sparse_kl_loss(lg, top_idx[sl], top_probs[sl])
                    loss = seq_mult * (kl * w[sl]).sum() / w_total / a.accum
                    loss.backward()
                    loss_tot += (kl.detach() * (w[sl] > 0)).sum()
                    ev_kl += (kl.detach() * (w[sl] > 1)).sum()

                hm_grad = hd.grad.to(hm.dtype)
                if router_params and a.router_l2 > 0:
                    r_reg = sum((g - g0).pow(2).mean() for g, g0 in zip(router_params, router_inits))
                    trunk_scalar = (hm * hm_grad).sum() + (a.router_l2 * r_reg / a.accum)
                    trunk_scalar.backward()
                else:
                    hm.backward(hm_grad)

                # MTP 自己蒸留（trunk_multi_detached から 1 ステップ先のクリーン教師分布を予測）
                if mtp is not None and L >= 3:
                    w_mtp = w[1:]
                    w_mtp_tot = w_mtp.sum()
                    if w_mtp_tot.item() > 0:
                        with torch.no_grad():
                            e_next = inputs_embeds[:, 1:, :]
                            pos_mtp = (position_embeddings[0][..., 1:, :], position_embeddings[1][..., 1:, :])
                            mask_mtp = create_compression_mask(
                                config=lm.config, inputs_embeds=e_next, attention_mask=None, cache=None
                            )
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            mtp_all = mtp(trunk_multi_detached[:, :-1, :], e_next, pos_mtp, attention_mask=mask_mtp)
                        mtp_ans = mtp_all[0, P - 1 : T - 2]  # 長さ L - 1, top_idx[1:] に対応
                        mtp_hd = mtp_ans.detach().requires_grad_(True)
                        mtp_kl_sum = torch.zeros((), device="cuda")
                        hA_det, hB_det, gr_det = hA.detach(), hB.detach(), gate_raw.detach()
                        for c0 in range(0, mtp_hd.size(0), a.chunk):
                            sl = slice(c0, c0 + a.chunk)
                            sl_t = slice(c0 + 1, c0 + 1 + mtp_hd[sl].size(0))
                            with torch.autocast("cuda", dtype=torch.bfloat16):
                                if a.freeze_head:
                                    mlg = (mtp_hd[sl].to(head.dtype) @ head.T).float()
                                else:
                                    mlg = (mtp_hd[sl].to(head.dtype) @ head.T).float() + (
                                        (mtp_hd[sl].float() @ hA_det.T) @ hB_det.T
                                    )
                            if not a.freeze_head:
                                mg_scores = F.pad(mtp_hd[sl].float() @ gr_det.T, (1, 0))
                                mlg = mlg + mg_scores[:, g_idx]
                            mkl = sparse_kl_loss(mlg, top_idx[sl_t], top_probs[sl_t])
                            mloss = a.mtp_loss_weight * seq_mult * (mkl * w_mtp[sl]).sum() / w_mtp_tot / a.accum
                            mloss.backward()
                            mtp_kl_sum += (mkl.detach() * (w_mtp[sl] > 0)).sum()
                        mtp_ans.backward(mtp_hd.grad.to(mtp_ans.dtype))
                        run["kl_mtp"] += mtp_kl_sum.item()
                        run["n_mtp"] += int((w_mtp > 0).sum())
                        del mtp_all, mtp_ans, mtp_hd

                run["kl"] += loss_tot.item()
                run["n"] += int((w > 0).sum())
                run["kl_ev"] += ev_kl.item()
                run["n_ev"] += int((w > 1).sum())
                del hd, hm, h, trunk_multi_detached
                pending += 1

                if pending == a.accum:
                    torch.nn.utils.clip_grad_norm_(all_params, 1.0)
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                    pending = 0
                    step += 1
                    update_lr(step)
                    if step == 1 or step % 20 == 0:
                        cur_lr = opt.param_groups[0]["lr"]
                        msg = (
                            f"ep {ep} step {step}/{total_steps} seq {seq_seen}/{total_seqs} lr {cur_lr:.2e} "
                            f"kl/tok {run['kl'] / max(1, run['n']):.4f} "
                            f"kl/ev {run['kl_ev'] / max(1, run['n_ev']):.3f} "
                            f"kl/mtp {run['kl_mtp'] / max(1, run['n_mtp']):.4f} "
                            f"{time.time() - t0:.0f}s"
                        )
                        print(msg, flush=True)
                        log.write(msg + "\n")
                        log.flush()
                        run = {"kl": 0.0, "kl_ev": 0.0, "kl_mtp": 0.0, "n": 0, "n_ev": 0, "n_mtp": 0}

        if pending:
            for p in all_params:
                if p.grad is not None:
                    p.grad.mul_(a.accum / pending)
            torch.nn.utils.clip_grad_norm_(all_params, 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            update_lr(step)

        set_qat(False)
        save_adapter(out, loras, router_lids, router_params, None if a.freeze_head else hA, None if a.freeze_head else hB, gate_raw, g_idx, mixer if a.train_mixer else None, mtp, mtp_loras, ep=ep, elora=elora, train_routers=a.train_routers)

    print("Training completed!", flush=True)


def save_adapter(out: Path, loras, router_lids, router_params, hA, hB, gate_raw, g_idx, mixer, mtp, mtp_loras, ep=None, elora=None, train_routers=True):
    sd = {}
    for li, P in (elora or {}).items():
        stem = f"model.language_model.layers.{li}.mlp.experts"
        sd[f"{stem}.gate_up_proj.elora_A"] = P["A_gu"].detach().to(torch.bfloat16).cpu()
        sd[f"{stem}.gate_up_proj.elora_B"] = P["B_gu"].detach().to(torch.bfloat16).cpu()
        sd[f"{stem}.down_proj.elora_A"] = P["A_d"].detach().to(torch.bfloat16).cpu()
        sd[f"{stem}.down_proj.elora_B"] = P["B_d"].detach().to(torch.bfloat16).cpu()
    for k, lo in loras.items():
        sd[k + ".lora_A"] = lo.A.detach().cpu()
        sd[k + ".lora_B"] = lo.B.detach().cpu()
        sd[k + ".scale"] = torch.tensor(lo.scale)
    for li, gw in zip(router_lids, router_params):
        sd[f"replace::model.language_model.layers.{li}.mlp.gate.weight"] = gw.detach().to(torch.bfloat16).cpu()
    if hA is not None and hB is not None:
        sd["lm_head.lora_A"] = hA.detach().cpu()
        sd["lm_head.lora_B"] = hB.detach().cpu()
        sd["lm_head.scale"] = torch.tensor(1.0)
        sd["lm_head.class_gate_G"] = F.pad(gate_raw.detach().cpu(), (0, 0, 1, 0))
        sd["lm_head.class_gate_idx"] = g_idx.detach().cpu()
    if mixer is not None:
        for k, v in mixer.state_dict().items():
            sd[f"replace::model.language_model.hyper_connection_mixer.{k}"] = v.detach().to(torch.bfloat16).cpu()
    if mtp is not None:
        for k, lo in mtp_loras.items():
            sd[k + ".lora_A"] = lo.A.detach().cpu()
            sd[k + ".lora_B"] = lo.B.detach().cpu()
            sd[k + ".scale"] = torch.tensor(lo.scale)
        for sub_name in ["pre_fc_norm_embedding", "pre_fc_norm_hidden", "fc_embedding", "fc_hidden", "hyper_connection_mixer"]:
            for k, v in getattr(mtp, sub_name).state_dict().items():
                sd[f"replace::mtp.{sub_name}.{k}"] = v.detach().to(torch.bfloat16).cpu()
        if train_routers:
            sd["replace::mtp.layers.0.mlp.gate.weight"] = mtp.layers[0].mlp.gate.weight.detach().to(torch.bfloat16).cpu()

    torch.save(sd, out / "adapter_compact.pt")
    if ep is not None:
        torch.save(sd, out / f"adapter_compact_ep{ep}.pt")


if __name__ == "__main__":
    main()
