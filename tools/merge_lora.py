"""LoRA を元の重みへ足し込み、vLLM でそのまま読める完全な重みのフォルダを作る。

LPFchan（lm_head だけの LoRA）と HanaLLM（注意層の QLoRA）を、元のモデルと同じ精度（BF16）で比べるために使う。
vLLM の LoRA 読み込みは lm_head と Qwen4 の線形注意の層に対応していない場合があるため、先に足し込む。

- 足し込む量は W += (lora_alpha / r) * B @ A（rsLoRA なら alpha / sqrt(r)）。
- 変わらないシャードはハードリンクにし、ディスクを増やさない。
- アダプタの鍵（base_model.model.<名前>.lora_A.weight）は、元の重みの鍵 <名前>.weight に完全一致で、
  無ければ後ろからの一致で対応させる。対応しない鍵が 1 つでもあれば止める。

使い方: python merge_lora.py <元のフォルダ> <アダプタのフォルダ> <出力フォルダ>
"""
import json
import os
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file


def main():
    base, adapter, out = map(Path, sys.argv[1:4])
    cfg = json.loads((adapter / "adapter_config.json").read_text())
    default_alpha = cfg["lora_alpha"]
    alpha_pat = cfg.get("alpha_pattern") or {}
    rank_pat = cfg.get("rank_pattern") or {}
    use_rslora = bool(cfg.get("use_rslora"))
    lora = load_file(str(adapter / "adapter_model.safetensors"))
    index = json.loads((base / "model.safetensors.index.json").read_text())
    wmap = index["weight_map"]

    def scale_for(mod_name: str, actual_r: int) -> float:
        al = default_alpha
        rk = actual_r
        for pat, val in alpha_pat.items():
            if mod_name == pat or mod_name.endswith("." + pat):
                al = val
                break
        for pat, val in rank_pat.items():
            if mod_name == pat or mod_name.endswith("." + pat):
                rk = val
                break
        return al / (rk ** 0.5 if use_rslora else rk)

    pairs = defaultdict(dict)
    for k, v in lora.items():
        name = k.removeprefix("base_model.model.")
        for part in ("lora_A", "lora_B"):
            tag = f".{part}."
            if tag in name:
                mod = name.split(tag)[0]
                pairs[mod][part] = v
    targets = {}
    for mod in pairs:
        key = mod + ".weight"
        # テキストだけのクラスで学習したアダプタは model.layers.N、元の重みは model.language_model.layers.N で持つ
        alt = key.replace("model.layers.", "model.language_model.layers.", 1)
        if key not in wmap and alt in wmap:
            key = alt
        if key not in wmap:
            cands = [w for w in wmap if w.endswith("." + key) or w == key]
            if len(cands) != 1:
                sys.exit(f"対応する重みが一意に決まらない: {mod} -> {cands[:5]}")
            key = cands[0]
        targets[key] = mod
    print(f"足し込む行列 {len(targets)} 個")

    by_shard = defaultdict(list)
    for key in targets:
        by_shard[wmap[key]].append(key)

    out.mkdir(parents=True, exist_ok=True)
    for f in base.iterdir():
        if f.is_dir() or f.name in by_shard:
            continue
        dst = out / f.name
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        if f.name.endswith(".safetensors"):
            os.symlink(os.path.relpath(f.resolve(), out.resolve()), dst)
        else:
            shutil.copy2(f, dst)
    for shard, keys in by_shard.items():
        t = load_file(str(base / shard))
        for key in keys:
            mod_name = targets[key]
            ab = pairs[mod_name]
            a = ab["lora_A"].to(torch.float32)
            b = ab["lora_B"].to(torch.float32)
            sc = scale_for(mod_name, int(a.shape[0]))
            w = t[key]
            delta = (b @ a) * sc
            if delta.shape != w.shape:
                sys.exit(f"形が合わない: {key} {tuple(w.shape)} と {tuple(delta.shape)}")
            t[key] = (w.to(torch.float32) + delta).to(w.dtype)
        save_file(t, str(out / shard), metadata={"format": "pt"})
        print(f"{shard}: {len(keys)} 個を更新")
    (out / "MERGED_FROM.json").write_text(json.dumps({"base": str(base), "adapter": str(adapter), "targets": sorted(targets)}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
