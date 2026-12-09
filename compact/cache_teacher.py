"""フルサイズ第2版（qwen4-ja-clean-r2, pfgen-bench 0.7613）を教師として走らせ、
各トークン位置のクリーン日本語 Top-K 確率分布（ID と確率）および損失重みを NVMe SSD 上へ高速キャッシュする。

これにより生徒（構造軽量化モデル）の学習時に 114GB の教師を VRAM から完全に解放し、
単一 H200 上で初期層（PLE 代替 LoRA）＋全 40 層ルータ再較正＋出口層（4bit 量子化耐性蒸留）＋MTP 自己蒸留を
余裕のあるメモリ（約 45GB / 144GB）で一括学習できる。
"""
import argparse
import json
import random
import re
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, Qwen4MoeForConditionalGeneration

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "p1"))
from prep_items import bytes_table  # noqa: E402
from token_classes import is_han  # noqa: E402

HARD = ["hangul", "zh_simp", "zh_trad", "han_other", "script_other", "part_hangul"]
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


def prefix_ids(tok, messages, thinking=False, reasoning_tail=""):
    if thinking:
        s = (
            tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=True)
            + reasoning_tail
            + "</think>"
        )
    else:
        s = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    return tok.encode(s, add_special_tokens=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", default="/home/ubuntu/models/qwen4-ja-clean-r2")
    ap.add_argument("--tok", default="/home/ubuntu/work/qj/tokc")
    ap.add_argument("--events-onpolicy", default="/home/ubuntu/work/qj/p3/events_onpolicy_r2.jsonl")
    ap.add_argument("--events-r3", default="/home/ubuntu/work/qj/p3/events_r3.jsonl")
    ap.add_argument("--classes", default="/home/ubuntu/work/qj/p1/token_class.json")
    ap.add_argument("--zh-penalties", default="/home/ubuntu/work/qj/p3/zh_penalties.json")
    ap.add_argument("--max-seqs", type=int, default=2600)
    ap.add_argument("--max-len", type=int, default=3072)
    ap.add_argument("--topk", type=int, default=128)
    ap.add_argument("--w-event", type=float, default=28.0)
    ap.add_argument("--w-anchor", type=float, default=1.6)
    ap.add_argument("--w-oversuppress", type=float, default=2.6)
    ap.add_argument("--inst-blend", type=float, default=0.45)
    ap.add_argument("--lam-subword", type=float, default=3.0)
    ap.add_argument("--lam-zh-scale", type=float, default=0.5)
    ap.add_argument("--shard-size", type=int, default=200)
    ap.add_argument("--out", default="/home/ubuntu/work/compact_teacher_cache")
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(123)
    torch.manual_seed(123)

    tok = AutoTokenizer.from_pretrained(a.tok)
    token_bytes = bytes_table(tok)

    # データ選定:
    # 1) 第2版自身のクリーンな on-policy 出力（文体・語彙・回答長をそのまま継承するため全件優先）
    # 2) 多言語・翻訳・コード・数学アンカー全件（外国語能力・コード・翻訳 27/27 を維持）
    # 3) 思考あり系列（</think> 遷移後の日本語安定化）
    # 4) 混入イベントを含む系列（混入開始位置での抑制境界を維持）
    onpol = [json.loads(l) for l in open(a.events_onpolicy, encoding="utf-8")]
    r3 = [json.loads(l) for l in open(a.events_r3, encoding="utf-8")]

    anchors = [r for r in r3 if r.get("anchor")]
    thinks = [r for r in r3 if r.get("thinking")]
    onpol_ja = [r for r in onpol if not r.get("anchor")]
    base_ev_ja = [r for r in r3 if not r.get("anchor") and not r.get("thinking") and r.get("events")]

    rng.shuffle(anchors)
    rng.shuffle(thinks)
    rng.shuffle(onpol_ja)
    rng.shuffle(base_ev_ja)

    selected = (
        onpol_ja[:1350]
        + anchors[:550]
        + thinks[:350]
        + base_ev_ja[: max(0, a.max_seqs - 2250)]
    )
    rng.shuffle(selected)
    print(
        f"Selected {len(selected)} training sequences "
        f"(onpol_ja={min(1350,len(onpol_ja))}, anchors={min(550,len(anchors))}, "
        f"thinks={min(350,len(thinks))}, base_ev_ja={max(0, len(selected)-min(1350,len(onpol_ja))-min(550,len(anchors))-min(350,len(thinks)))})",
        flush=True,
    )

    print(f"Loading teacher {a.teacher} (grouped_mm)...", flush=True)
    model = Qwen4MoeForConditionalGeneration.from_pretrained(
        a.teacher, dtype=torch.bfloat16, device_map="cuda", experts_implementation="grouped_mm"
    )
    model.eval()
    if hasattr(model.model, "visual") and model.model.visual is not None:
        model.model.visual.to("cpu")
        torch.cuda.empty_cache()

    V = model.lm_head.weight.size(0)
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

    # 教師 qwen4-ja-clean-r2 は既にクリーン分布を持つため、通常の英単語には過剰な追加ペナルティを掛けず、
    # 混入文字種（HARD）の遮断と和文直後の空白なしサブワード連結・中国語専用語のみを穏やかに再配分する
    cls = torch.tensor(cls_list, device="cuda")
    pen = torch.zeros(V, device="cuda")
    pen[torch.isin(cls, torch.tensor([names.index(n) for n in HARD], device="cuda"))] = float("inf")
    if latin_ext_ids:
        pen[torch.tensor(sorted(latin_ext_ids), device="cuda")] = 2.0
    if exempt_tok_ids:
        pen[torch.tensor(sorted(exempt_tok_ids), device="cuda")] = 0.0
    nospace_latin_t = torch.tensor(nospace_latin_ids, dtype=torch.long, device="cuda")

    if a.zh_penalties and Path(a.zh_penalties).exists():
        zd = json.loads(Path(a.zh_penalties).read_text(encoding="utf-8"))
        for k_str, val in zd.get("penalties", {}).items():
            tid = int(k_str)
            if 0 <= tid < V and pen[tid] == 0:
                pen[tid] = min(2.5, float(val) * a.lam_zh_scale)

    buf = []
    shard_idx = 0
    kept_seqs = 0
    total_toks = 0
    t0 = time.time()

    def flush_buf():
        nonlocal buf, shard_idx
        if not buf:
            return
        shard_idx += 1
        p = out / f"teacher_shard_{shard_idx:04d}.pt"
        torch.save(buf, p)
        buf = []

    with torch.no_grad():
        for ri, r in enumerate(selected):
            is_think = bool(r.get("thinking"))
            r_tail = r.get("reasoning_tail") or ""
            pre = prefix_ids(tok, r["messages"], thinking=is_think, reasoning_tail=r_tail)
            if len(pre) + 3 > a.max_len:
                continue
            ans = r["answer_ids"][: a.max_len - len(pre)]
            if len(ans) < 3:
                continue
            ids = pre + ans
            P = len(pre)
            T = len(ids)
            L = T - P

            tl = model(input_ids=torch.tensor([ids], device="cuda"), use_cache=False, logits_to_keep=L + 1).logits[
                0, :-1
            ].float()

            w = torch.ones(L, dtype=torch.float32, device="cuda")
            seq_mult = 1.0
            anchor = bool(r.get("anchor"))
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
                    inst_pre = prefix_ids(tok, messages, thinking=is_think, reasoning_tail=r_tail)
                    if len(inst_pre) + len(ans) <= a.max_len + 128:
                        inst_tl = model(
                            input_ids=torch.tensor([inst_pre + ans], device="cuda"),
                            use_cache=False,
                            logits_to_keep=len(ans) + 1,
                        ).logits[0, :-1].float()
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

            if w.sum().item() <= 0:
                del tl
                continue

            top_vals, top_idx = torch.topk(tl, a.topk, dim=-1)
            top_probs = F.softmax(top_vals, dim=-1).to(torch.bfloat16)

            buf.append(
                {
                    "ids": torch.tensor(ids, dtype=torch.int32),
                    "P": P,
                    "seq_mult": float(seq_mult),
                    "w": w.to(torch.bfloat16).cpu(),
                    "top_idx": top_idx.to(torch.int32).cpu(),
                    "top_probs": top_probs.cpu(),
                }
            )
            kept_seqs += 1
            total_toks += L
            del tl, top_vals, top_idx, top_probs

            if len(buf) >= a.shard_size:
                flush_buf()

            if (ri + 1) % 100 == 0 or ri + 1 == len(selected):
                print(
                    f"  cached {kept_seqs} seqs ({ri + 1}/{len(selected)}), "
                    f"tokens={total_toks}, shards={shard_idx}, {time.time() - t0:.1f}s",
                    flush=True,
                )

    flush_buf()
    meta = {
        "teacher": a.teacher,
        "kept_seqs": kept_seqs,
        "total_tokens": total_toks,
        "num_shards": shard_idx,
        "topk": a.topk,
        "elapsed_s": round(time.time() - t0, 1),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("Teacher caching finished:", meta, flush=True)


if __name__ == "__main__":
    main()
