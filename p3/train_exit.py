"""出口蒸留（P3）の学習。素の Qwen4 を先生にし、生徒（後段層の注意 LoRA＋lm_head の低ランク差分＋文字種共有文脈ゲート）を合わせる。

改良点（r2 / r3）:
1. 非混入位置（通常の和文トークン）ではシステムプロンプトを注入せず、素のモデルの分布から外国語トークンの確率質量だけを
   和文側へ再配分する。これにより文体・回答長・事実知識のドリフトを防ぎ、pfgen-bench の品質を保つ。
2. 混入開始位置（events）でのみ日本語指示文脈のロジットを混合し、混入トークンを除いた自然な日本語候補を教師にする。
3. 複数トークンの混入区間の内部（span_interior）は損失重みを 0 にし、外国語フレーズの継続を学習させない。
4. lm_head に文字種共有の線形文脈ゲート（9 区分×隠れ次元、推論時は lm_head.weight へ完全統合）を持たせ、
   未出の簡体字・繁体字・ハングル・キリル文字・アクセント付きラテン文字にも文脈条件付きの抑制を汎化させる。
5. カタカナ・ひらがな・漢字の直後に空白なしで連結する英小文字（インtranet・カップola 型）に追加の教師罰を与え、
   製品名（hulu 等）や数式・単位記号は保護したままサブワード混入を抑える。
6. 思考あり（thinking=True）の系列では <think>思考末尾</think> を文脈に入れ、</think> 直後からの最終回答だけを監督する。
7. --init-adapter により前周の学習済み差分を初期値にした2周目自己蒸留（on-policy 蒸留）に対応する。
"""
import argparse
import copy
import json
import math
import random
import re
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers import AutoTokenizer, Qwen4MoeForConditionalGeneration

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "p1"))
from prep_items import bytes_table  # noqa: E402
from token_classes import is_han  # noqa: E402

HARD = ["hangul", "zh_simp", "zh_trad", "han_other", "script_other", "part_hangul"]
GATE_CLASSES = [
    "hangul", "zh_simp", "zh_trad", "han_other", "script_other", "part_hangul",
    "latin_lower", "latin_cap", "latin_ext",
]
EXEMPT = re.compile(
    r"```.*?(```|$)|`[^`\n]+`|https?://\S+|\$\$[\s\S]*?\$\$|\\\[[\s\S]*?\\\]|\\\(.*?\\\)|\$[^$\n]+\$|\\[A-Za-z]+(?:\{[^{}\n]*\})*|\]\([^)\n]+\)",
    re.S,
)
LATEX_CMD_TOKEN = re.compile(r"^\s*\\[A-Za-z]+\s*$")
NOSPACE_LOWER_TOKEN = re.compile(r"^[a-z]{2,}$")
SAFE_UNIT_TOKENS = {
    "km", "cm", "mm", "kg", "mg", "ml", "ms", "ns", "hz", "khz", "mhz", "ghz",
    "kb", "mb", "gb", "tb", "px", "pt", "db", "ph", "vs", "ii", "iii", "iv",
}
TEACHER_INSTRUCTION = (
    "回答の地の文は自然な日本語で書いてください。不要な中国語・英語・韓国語・フランス語等は混ぜず、"
    "求められた外国語、固有名詞、引用、コード、数式はそのまま書いてください。"
)


def is_latin_ext(cp: int) -> bool:
    return 0x00C0 <= cp <= 0x024F and cp not in (0x00D7, 0x00F7)


def is_ja_word_char(ch: str) -> bool:
    cp = ord(ch)
    return 0x3040 <= cp <= 0x30FF or 0x31F0 <= cp <= 0x31FF or is_han(cp)


class LoRA(nn.Module):
    def __init__(self, base: nn.Linear, r: int, alpha: float):
        super().__init__()
        self.base = base
        self.A = nn.Parameter(
            torch.randn(r, base.in_features, device=base.weight.device, dtype=torch.float32)
            / math.sqrt(base.in_features)
        )
        self.B = nn.Parameter(torch.zeros(base.out_features, r, device=base.weight.device, dtype=torch.float32))
        self.scale = alpha / r
        self.on = True

    def forward(self, x):
        y = self.base(x)
        if self.on:
            y = y + ((x.float() @ self.A.T) @ self.B.T * self.scale).to(y.dtype)
        return y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tok", required=True)
    ap.add_argument("--events", required=True)
    ap.add_argument("--classes", required=True)
    ap.add_argument("--zh-penalties", default="")
    ap.add_argument("--init-adapter", default="")
    ap.add_argument("--layers", default="34,35,36,37,38,39")
    ap.add_argument("--targets", default="q_proj,k_proj,v_proj,o_proj,in_proj_z,out_proj")
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--head-rank", type=int, default=128)
    ap.add_argument("--no-class-gate", action="store_true")
    ap.add_argument("--train-mixer", action="store_true")
    ap.add_argument("--lr", type=float, default=8e-5)
    ap.add_argument("--min-lr", type=float, default=1e-5)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--w-event", type=float, default=35.0)
    ap.add_argument("--w-anchor", type=float, default=1.6)
    ap.add_argument("--w-oversuppress", type=float, default=2.8)
    ap.add_argument("--inst-blend", type=float, default=0.5)
    ap.add_argument("--lam-lower", type=float, default=3.8)
    ap.add_argument("--lam-subword", type=float, default=5.5)
    ap.add_argument("--lam-cap", type=float, default=1.8)
    ap.add_argument("--lam-zh-scale", type=float, default=0.75)
    ap.add_argument("--max-len", type=int, default=4096)
    ap.add_argument("--chunk", type=int, default=128)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(a), indent=1, ensure_ascii=False))
    torch.manual_seed(0)
    rng = random.Random(0)

    tok = AutoTokenizer.from_pretrained(a.tok)
    token_bytes = bytes_table(tok)
    model = Qwen4MoeForConditionalGeneration.from_pretrained(a.model, dtype=torch.bfloat16, device_map="cuda")
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    if hasattr(model.model, "visual") and model.model.visual is not None:
        model.model.visual.to("cpu")
        torch.cuda.empty_cache()
    lm = model.model.language_model
    layers = lm.layers
    train_layers = [int(x) for x in a.layers.split(",")]
    L0 = min(train_layers)
    targets = a.targets.split(",")
    loras = {}
    for li in train_layers:
        for name, mod in list(layers[li].named_modules()):
            if "indexer." in name or "experts." in name:
                continue
            if isinstance(mod, nn.Linear) and any(name == t or name.endswith("." + t) for t in targets):
                parent = layers[li].get_submodule(name.rsplit(".", 1)[0]) if "." in name else layers[li]
                lo = LoRA(mod, a.rank, a.rank)
                setattr(parent, name.rsplit(".", 1)[-1], lo)
                loras[f"model.language_model.layers.{li}.{name}"] = lo

    head = model.lm_head.weight  # V x H
    V, H = head.shape
    hA = nn.Parameter(torch.randn(a.head_rank, H, device="cuda") / math.sqrt(H))
    hB = nn.Parameter(torch.zeros(V, a.head_rank, device="cuda"))

    cd = json.loads(Path(a.classes).read_text(encoding="utf-8"))
    names = cd["names"]
    cls_list = list(cd["cls"])

    exempt_tok_ids = set()
    latin_ext_ids = set()
    nospace_latin_ids = []
    for tid in range(min(V, len(cls_list))):
        cname = names[cls_list[tid]]
        try:
            s = token_bytes(tid).decode("utf-8")
        except Exception:
            continue
        if cname in ("latin_lower", "latin_cap"):
            if LATEX_CMD_TOKEN.match(s) or s.strip().lower() in SAFE_UNIT_TOKENS:
                exempt_tok_ids.add(tid)
            elif cname == "latin_lower" and NOSPACE_LOWER_TOKEN.match(s):
                nospace_latin_ids.append(tid)
        elif cname == "sym" and any(is_latin_ext(ord(ch)) for ch in s):
            latin_ext_ids.add(tid)

    cls = torch.tensor(cls_list, device="cuda")
    pen = torch.zeros(V, device="cuda")
    pen[torch.isin(cls, torch.tensor([names.index(n) for n in HARD], device="cuda"))] = float("inf")
    pen[cls == names.index("latin_lower")] = a.lam_lower
    pen[cls == names.index("latin_cap")] = a.lam_cap
    if latin_ext_ids:
        pen[torch.tensor(sorted(latin_ext_ids), device="cuda")] = a.lam_lower
    if exempt_tok_ids:
        pen[torch.tensor(sorted(exempt_tok_ids), device="cuda")] = 0.0
    nospace_latin_t = torch.tensor(nospace_latin_ids, dtype=torch.long, device="cuda")

    if a.zh_penalties and Path(a.zh_penalties).exists():
        zd = json.loads(Path(a.zh_penalties).read_text(encoding="utf-8"))
        for k_str, val in zd.get("penalties", {}).items():
            tid = int(k_str)
            if 0 <= tid < V and pen[tid] == 0:
                pen[tid] = min(3.5, float(val) * a.lam_zh_scale)

    use_class_gate = not a.no_class_gate
    gate_raw = None
    g_idx = None
    if use_class_gate:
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

    # 前周の学習済み差分からのウォームスタート
    if a.init_adapter and Path(a.init_adapter).exists():
        init_sd = torch.load(a.init_adapter, map_location="cuda")
        loaded_l = 0
        with torch.no_grad():
            for k, lo in loras.items():
                if k + ".lora_A" in init_sd and lo.A.shape == init_sd[k + ".lora_A"].shape:
                    lo.A.copy_(init_sd[k + ".lora_A"].float())
                    lo.B.copy_(init_sd[k + ".lora_B"].float())
                    loaded_l += 1
            if "lm_head.lora_A" in init_sd and hA.shape == init_sd["lm_head.lora_A"].shape:
                hA.copy_(init_sd["lm_head.lora_A"].float())
                hB.copy_(init_sd["lm_head.lora_B"].float())
            if use_class_gate and "lm_head.class_gate_G" in init_sd:
                old_g = init_sd["lm_head.class_gate_G"].float()  # (old_K + 1) x H, row 0 = zero
                n_copy = min(gate_raw.size(0), old_g.size(0) - 1)
                gate_raw[:n_copy].copy_(old_g[1 : 1 + n_copy])
        print(f"Warm-started from {a.init_adapter}: loaded {loaded_l}/{len(loras)} LoRAs + lm_head + gate", flush=True)

    lora_params = [p for lo in loras.values() for p in (lo.A, lo.B)] + [hA, hB]
    param_groups = [{"params": lora_params, "lr": a.lr, "weight_decay": 0.0}]
    if use_class_gate:
        param_groups.append({"params": [gate_raw], "lr": a.lr, "weight_decay": 1e-2})

    mixer = lm.hyper_connection_mixer
    teacher_mixer = copy.deepcopy(mixer) if a.train_mixer else mixer
    if a.train_mixer:
        mixer.float()
        for p in mixer.parameters():
            p.requires_grad_(True)
        param_groups.append({"params": list(mixer.parameters()), "lr": a.lr * 0.1, "weight_decay": 0.0})

    all_params = [p for g in param_groups for p in g["params"]]
    print(
        f"LoRA modules={len(loras)} class_gate={use_class_gate} latin_ext={len(latin_ext_ids)} "
        f"nospace_latin={len(nospace_latin_ids)} exempt_latin={len(exempt_tok_ids)} "
        f"trainable_params={sum(p.numel() for p in all_params)}",
        flush=True,
    )
    opt = torch.optim.AdamW(param_groups)

    def set_on(v):
        for lo in loras.values():
            lo.on = v

    grab = {}

    def pre_hook(mod, args, kwargs):
        if grab.get("on"):
            grab["h"] = args[0].detach() if args else kwargs["hidden_states"].detach()
            grab["kw"] = {k: v for k, v in kwargs.items() if k != "hidden_states"}

    layers[L0].register_forward_pre_hook(pre_hook, with_kwargs=True)

    def prefix(messages, thinking=False, reasoning_tail=""):
        if thinking:
            s = (
                tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=True)
                + reasoning_tail
                + "</think>"
            )
        else:
            s = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        return tok.encode(s, add_special_tokens=False)

    @torch.no_grad()
    def teacher_pass(ids, keep):
        lm.hyper_connection_mixer = teacher_mixer
        try:
            return model(input_ids=torch.tensor([ids], device="cuda"), use_cache=False, logits_to_keep=keep)
        finally:
            lm.hyper_connection_mixer = mixer

    rows = [json.loads(l) for l in open(a.events, encoding="utf-8")]
    total_steps = max(1, math.ceil(len(rows) * a.epochs / a.accum))
    warmup_steps = max(5, int(total_steps * 0.05))

    def update_lr(cur_step):
        if cur_step < warmup_steps:
            mult = (cur_step + 1) / warmup_steps
        else:
            prog = min(1.0, (cur_step - warmup_steps) / max(1, total_steps - warmup_steps))
            cosine = 0.5 * (1.0 + math.cos(math.pi * prog))
            min_ratio = a.min_lr / a.lr
            mult = min_ratio + (1.0 - min_ratio) * cosine
        for gi, g in enumerate(opt.param_groups):
            base_lr = a.lr * 0.1 if (a.train_mixer and gi == len(opt.param_groups) - 1) else a.lr
            g["lr"] = base_lr * mult

    log = open(out / "train.log", "a", encoding="utf-8")
    step = 0
    update_lr(0)
    t0 = time.time()
    for ep in range(a.epochs):
        rng.shuffle(rows)
        run = {"kl": 0.0, "kl_ev": 0.0, "n": 0, "n_ev": 0}
        pending = 0
        for ri, r in enumerate(rows):
            is_think = bool(r.get("thinking"))
            r_tail = r.get("reasoning_tail") or ""
            pre = prefix(r["messages"], thinking=is_think, reasoning_tail=r_tail)
            if len(pre) + 2 > a.max_len:
                continue
            ans = r["answer_ids"][: a.max_len - len(pre)]
            if len(ans) < 2:
                continue
            ids = pre + ans
            P = len(pre)
            T = len(ids)
            pos = torch.arange(P - 1, T - 1, device="cuda")

            set_on(False)
            grab["on"] = True
            anchor = bool(r.get("anchor"))
            base_out = teacher_pass(ids, T - P + 1)
            grab["on"] = False
            tl = base_out.logits[0, :-1].float()
            del base_out
            set_on(True)

            w = torch.ones(len(pos), device="cuda")
            seq_mult = 1.0
            if anchor:
                ex = r.get("expect", "")
                seq_mult = a.w_oversuppress if ex.startswith("target_") else a.w_anchor
            else:
                parts = [token_bytes(i) for i in ans]
                text = b"".join(parts).decode("utf-8", errors="ignore")
                spans = [
                    (len(text[: m.start()].encode("utf-8")), len(text[: m.end()].encode("utf-8")))
                    for m in EXEMPT.finditer(text)
                ]
                mask = []
                after_ja_word = []
                offset = 0
                running_bytes = bytearray()
                last_char = ""
                for part in parts:
                    end = offset + len(part)
                    ex_here = any(x < end and offset < y for x, y in spans)
                    mask.append(ex_here)
                    after_ja_word.append((not ex_here) and bool(last_char) and is_ja_word_char(last_char))
                    running_bytes.extend(part)
                    dec_prefix = running_bytes.decode("utf-8", errors="ignore")
                    if dec_prefix:
                        last_char = dec_prefix[-1]
                    offset = end
                exempt_pos = torch.tensor(mask, dtype=torch.bool, device="cuda")

                event_positions = [e[0] for e in r.get("events", []) if e[0] < len(ans) and not mask[e[0]]]
                interior_positions = [k for k in r.get("span_interior", []) if k < len(ans) and not mask[k]]

                if event_positions and a.inst_blend > 0:
                    messages = list(r["messages"])
                    if messages and messages[0]["role"] == "system":
                        messages[0] = {**messages[0], "content": messages[0]["content"] + "\n" + TEACHER_INSTRUCTION}
                    else:
                        messages.insert(0, {"role": "system", "content": TEACHER_INSTRUCTION})
                    inst_pre = prefix(messages, thinking=is_think, reasoning_tail=r_tail)
                    if len(inst_pre) + len(ans) <= a.max_len + 128:
                        inst_tl = teacher_pass(inst_pre + ans, len(ans) + 1).logits[0, :-1].float()
                        ev_t = torch.tensor(event_positions, device="cuda")
                        tl[ev_t] = (1.0 - a.inst_blend) * tl[ev_t] + a.inst_blend * inst_tl[ev_t]
                        del inst_tl

                ptxt = "\n".join(m["content"] for m in r["messages"] if isinstance(m.get("content"), str))
                allow = set(tok.encode(ptxt, add_special_tokens=False))
                for wd in set(re.findall(r"[A-Za-z][A-Za-z0-9]+", ptxt)):
                    allow.update(tok.encode(" " + wd, add_special_tokens=False))
                    allow.update(tok.encode(wd, add_special_tokens=False))
                    allow.update(tok.encode(" " + wd.lower(), add_special_tokens=False))
                    allow.update(tok.encode(wd.lower(), add_special_tokens=False))
                allow_t = torch.tensor(sorted(x for x in allow if 0 <= x < V), device="cuda") if allow else None
                pv = pen.clone()
                if allow_t is not None and allow_t.numel() > 0:
                    pv[allow_t] = 0.0
                tl = torch.where(exempt_pos[:, None], tl, tl - pv[None, :])

                # カタカナ・ひらがな・漢字の直後では空白なし英小文字トークンをさらに強く抑える
                sub_rows = [idx for idx, flag in enumerate(after_ja_word) if flag]
                if sub_rows and nospace_latin_t.numel() > 0 and a.lam_subword > 0:
                    sub_pen = torch.zeros(V, device="cuda")
                    sub_pen[nospace_latin_t] = a.lam_subword
                    if allow_t is not None and allow_t.numel() > 0:
                        sub_pen[allow_t] = 0.0
                    sub_row_t = torch.tensor(sub_rows, dtype=torch.long, device="cuda")
                    tl[sub_row_t] = tl[sub_row_t] - sub_pen[None, :]

                if interior_positions:
                    w[torch.tensor(interior_positions, device="cuda")] = 0.0
                if event_positions:
                    event_pos = torch.tensor(event_positions, device="cuda")
                    event_ids = torch.tensor([ans[k] for k in event_positions], device="cuda")
                    tl[event_pos, event_ids] = -float("inf")
                    w[event_pos] = a.w_event

            w_total = w.sum()
            if w_total.item() <= 0:
                del tl
                continue
            for r0 in range(0, tl.size(0), 512):
                tl[r0 : r0 + 512] = F.softmax(tl[r0 : r0 + 512], dim=-1)
            tp = tl
            del tl

            h = grab["h"].requires_grad_(True)
            kw = grab["kw"]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                for li in range(L0, len(layers)):
                    def run_layer(inp, layer=layers[li]):
                        out_l = layer(inp, **kw)
                        return out_l[0] if isinstance(out_l, tuple) else out_l
                    h = checkpoint(run_layer, h, use_reentrant=False)
                hm = mixer(h)[0, pos]
            hd = hm.detach().requires_grad_(True)
            loss_tot = torch.zeros((), device="cuda")
            ev_kl = torch.zeros((), device="cuda")
            for c0 in range(0, len(pos), a.chunk):
                sl = slice(c0, c0 + a.chunk)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    lg = (hd[sl] @ head.T).float() + ((hd[sl] @ hA.T) @ hB.T).float()
                if use_class_gate:
                    gate_scores = F.pad(hd[sl].float() @ gate_raw.T, (1, 0))
                    lg = lg + gate_scores[:, g_idx]
                slogp = F.log_softmax(lg, dim=-1)
                kl = (tp[sl] * (tp[sl].clamp_min(1e-30).log() - slogp)).sum(-1)
                loss = seq_mult * (kl * w[sl]).sum() / w_total / a.accum
                loss.backward()
                loss_tot += (kl.detach() * (w[sl] > 0)).sum()
                ev_kl += (kl.detach() * (w[sl] > 1)).sum()
            hm.backward(hd.grad.to(hm.dtype))
            run["kl"] += loss_tot.item()
            run["n"] += int((w > 0).sum())
            run["kl_ev"] += ev_kl.item()
            run["n_ev"] += int((w > 1).sum())
            del tp, hd, hm, h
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
                        f"ep {ep} step {step}/{total_steps} seq {ri + 1}/{len(rows)} lr {cur_lr:.2e} "
                        f"kl/tok {run['kl'] / max(1, run['n']):.4f} kl/event {run['kl_ev'] / max(1, run['n_ev']):.3f} "
                        f"{time.time() - t0:.0f}s"
                    )
                    print(msg, flush=True)
                    log.write(msg + "\n")
                    log.flush()
                    run = {"kl": 0.0, "kl_ev": 0.0, "n": 0, "n_ev": 0}
        if pending:
            for p in all_params:
                if p.grad is not None:
                    p.grad.mul_(a.accum / pending)
            torch.nn.utils.clip_grad_norm_(all_params, 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            update_lr(step)
        save(out, loras, hA, hB, gate_raw, g_idx, mixer if a.train_mixer else None, ep=ep)
    print("done", flush=True)


def save(out, loras, hA, hB, gate_raw, g_idx, mixer, ep=None):
    sd = {}
    for k, lo in loras.items():
        sd[k + ".lora_A"] = lo.A.detach().cpu()
        sd[k + ".lora_B"] = lo.B.detach().cpu()
        sd[k + ".scale"] = torch.tensor(lo.scale)
    sd["lm_head.lora_A"] = hA.detach().cpu()
    sd["lm_head.lora_B"] = hB.detach().cpu()
    if gate_raw is not None and g_idx is not None:
        sd["lm_head.class_gate_G"] = F.pad(gate_raw.detach().cpu(), (0, 0, 1, 0))
        sd["lm_head.class_gate_idx"] = g_idx.detach().cpu()
    if mixer is not None:
        for k, v in mixer.state_dict().items():
            sd["model.language_model.hyper_connection_mixer." + k] = v.detach().cpu()
    torch.save(sd, out / "adapter.pt")
    if ep is not None:
        torch.save(sd, out / f"adapter_ep{ep}.pt")


if __name__ == "__main__":
    main()
