"""train_compact.py で学習した差分（adapter_compact.pt）を構造軽量化モデルの重みへ完全統合し、
vLLM・transformers・llama.cpp (convert_hf_to_gguf.py) でそのまま読めるスタンドアロンモデルを書き出す。

アップロード用にシンボリックリンクではなく実ファイルとして出力する（--copy-unchanged 既定有効）。
"""
import argparse
import json
import os
import shutil
from collections import defaultdict
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slim-base", required=True)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--symlink-unchanged", action="store_true", default=False)
    a = ap.parse_args()

    base = Path(a.slim_base)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    sd = torch.load(a.adapter, map_location="cpu")
    idx = json.loads((base / "model.safetensors.index.json").read_text(encoding="utf-8"))
    wm = idx["weight_map"]

    adds = {}
    replaces = {}
    # 専門家ごとの補正（train_compact.py --expert-lora-rank）は全層を一度に展開すると数十 GB になるため、
    # 該当する重みを書き出す時点で 1 つずつ B @ A を計算する
    lazy_adds = {}
    for k, val in sd.items():
        if k.endswith(".elora_A"):
            stem = k[: -len(".elora_A")]
            lazy_adds[stem] = (val, sd[stem + ".elora_B"])
            continue
        if k.endswith(".elora_B"):
            continue
        if k.startswith("replace::"):
            tname = k[len("replace::") :]
            replaces[tname] = val
        elif k.endswith(".lora_A"):
            stem = k[: -len(".lora_A")]
            A = val.float()
            B = sd[stem + ".lora_B"].float()
            sc = float(sd.get(stem + ".scale", torch.tensor(1.0)))
            tname = stem.replace(".base", "") + ".weight"
            adds[tname] = adds.get(tname, 0) + (B @ A) * sc
        elif k == "lm_head.class_gate_G":
            G = val.float()
            g_idx = sd["lm_head.class_gate_idx"].long()
            adds["lm_head.weight"] = adds.get("lm_head.weight", 0) + G[g_idx]

    touched_names = set(adds.keys()) | set(replaces.keys()) | set(lazy_adds.keys())
    by_shard = defaultdict(list)
    for name in sorted(touched_names):
        if name not in wm:
            raise SystemExit(f"Target weight not found in slim checkpoint index: {name}")
        by_shard[wm[name]].append(name)

    for fn in sorted(os.listdir(base)):
        src = base / fn
        dst = out / fn
        if dst.exists() or dst.is_symlink():
            if dst.is_dir() and not dst.is_symlink():
                shutil.rmtree(dst)
            else:
                dst.unlink()
        if fn in by_shard:
            tensors = load_file(str(src))
            for name in by_shard[fn]:
                orig_dt = tensors[name].dtype
                w = replaces[name].float() if name in replaces else tensors[name].float()
                if name in adds:
                    w = w + adds[name]
                if name in lazy_adds:
                    A, B = lazy_adds[name]
                    w = w + torch.bmm(B.float(), A.float())
                tensors[name] = w.to(orig_dt).contiguous()
            save_file(tensors, str(dst), metadata={"format": "pt"})
            print(f"merged shard {fn}: {len(by_shard[fn])} tensors updated", flush=True)
        elif src.is_file():
            if fn.endswith(".safetensors") and a.symlink_unchanged:
                os.symlink(os.path.relpath(src.resolve(), out.resolve()), dst)
            else:
                shutil.copy2(src, dst)
        elif src.is_dir():
            shutil.copytree(src, dst, dirs_exist_ok=True)

    print(f"Exported merged standalone compact model to {out}", flush=True)


if __name__ == "__main__":
    main()
