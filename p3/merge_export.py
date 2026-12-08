"""学習した差分（train_exit.py の adapter.pt）を素の重みに足し、vLLM でそのまま読める重みのフォルダを作る。
変わらない shard は素のフォルダへのリンクにし、変わる重みを含む shard だけ書き直す。

使い方: python p3/merge_export.py <素のモデルのフォルダ> <adapter.pt> <出力フォルダ>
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
    base, adp, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    out.mkdir(parents=True, exist_ok=True)
    sd = torch.load(adp, map_location="cpu")
    idx = json.loads((base / "model.safetensors.index.json").read_text())
    wm = idx["weight_map"]
    delta = {}
    for k in sd:
        if k.endswith(".lora_A"):
            stem = k[: -len(".lora_A")]
            A, B = sd[k].float(), sd[stem + ".lora_B"].float()
            sc = float(sd.get(stem + ".scale", torch.tensor(1.0)))
            name = stem.replace(".base", "") + ".weight"
            delta[name] = delta.get(name, 0) + (B @ A) * sc
        elif k == "lm_head.class_gate_G":
            G = sd["lm_head.class_gate_G"].float()  # (K+1) x H, row 0 = zero
            g_idx = sd["lm_head.class_gate_idx"].long()  # V
            delta["lm_head.weight"] = delta.get("lm_head.weight", 0) + G[g_idx]
        elif ".hyper_connection_mixer." in k:
            delta[k] = ("replace", sd[k])
    by_shard = defaultdict(list)
    for name in delta:
        if name not in wm:
            raise SystemExit(f"重みが見つからない: {name}")
        by_shard[wm[name]].append(name)
    for f in os.listdir(base):
        src = base / f
        dst = out / f
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        if f in by_shard:
            t = load_file(src)
            for name in by_shard[f]:
                d = delta[name]
                if isinstance(d, tuple):
                    t[name] = d[1].to(t[name].dtype)
                else:
                    t[name] = (t[name].float() + d).to(t[name].dtype)
            save_file(t, dst, metadata={"format": "pt"})
            print("rewrote", f, by_shard[f])
        elif src.is_file():
            if f.endswith(".safetensors"):
                os.symlink(os.path.relpath(src.resolve(), out.resolve()), dst)  # 相対リンク（コンテナの中でも辿れる）
            else:
                shutil.copy2(src, dst)
        elif src.is_dir():
            shutil.copytree(src, dst, dirs_exist_ok=True)


if __name__ == "__main__":
    main()
