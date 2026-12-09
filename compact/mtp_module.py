"""Qwen4 の 1 層 Multi-Token Prediction (MTP) ヘッドを PyTorch (transformers) 上で再現・学習するモジュール。

vLLM (vllm/models/qwen4_exp/nvidia/mtp.py) および llama.cpp (conversion/qwen4exp.py) の実装と完全一致する。
- 本体最終層直後（hyper_connection_mixer 直前）の 4 ストリーム隠れ状態 h_multi [B, T, 4*H] と、
  次トークン埋め込み e_next [B, T, H] を受け取り、さらに 1 トークン先の隠れ状態 [B, T, H] を出力する。
"""
import copy
import json
from pathlib import Path

import torch
import torch.nn as nn
from safetensors import safe_open
from transformers.models.qwen4_moe import modeling_qwen4_moe as m


class Qwen4MTPHead(nn.Module):
    def __init__(self, text_config):
        super().__init__()
        mtp_cfg = copy.deepcopy(text_config)
        mtp_cfg.ple_layer_ids = []
        mtp_cfg.num_hidden_layers = 1
        mtp_cfg.layer_types = ["full_attention"]
        mtp_cfg._experts_implementation = "grouped_mm"

        H = mtp_cfg.hidden_size
        hc = mtp_cfg.hc_count
        self.hidden_size = H
        self.hc_count = hc

        self.pre_fc_norm_embedding = m.Qwen4MoeTextRMSNorm(H, eps=mtp_cfg.rms_norm_eps)
        self.pre_fc_norm_hidden = m.Qwen4MoeTextRMSNorm(hc * H, group_size=H, eps=mtp_cfg.rms_norm_eps)
        self.fc_embedding = nn.Linear(H, H, bias=False)
        self.fc_hidden = nn.Linear(H, H, bias=False)
        self.layers = nn.ModuleList([m.Qwen4MoeTextDecoderLayer(mtp_cfg, layer_idx=0)])
        self.hyper_connection_mixer = m.Qwen4MoeTextGatedResidual(mtp_cfg, use_combine=False)

    @classmethod
    def from_model_dir(cls, model_dir: str | Path, text_config, device="cuda", dtype=torch.bfloat16):
        model_dir = Path(model_dir)
        mtp = cls(text_config).to(dtype=dtype)
        idx = json.loads((model_dir / "model.safetensors.index.json").read_text())
        wm = idx["weight_map"]
        mtp_keys = [k for k in wm if k.startswith("mtp.")]
        shards = sorted({wm[k] for k in mtp_keys})
        sd = {}
        for sh in shards:
            with safe_open(str(model_dir / sh), framework="pt", device="cpu") as f:
                for k in f.keys():
                    if k.startswith("mtp."):
                        sd[k[len("mtp.") :]] = f.get_tensor(k)
        missing, unexpected = mtp.load_state_dict(sd, strict=True)
        if missing or unexpected:
            raise RuntimeError(f"MTP load mismatch: missing={missing}, unexpected={unexpected}")
        return mtp.to(device=device, dtype=dtype)

    def forward(
        self,
        trunk_multi_hidden: torch.Tensor,
        next_token_embeds: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        trunk_multi_hidden: [B, L, hc_count * H] (位置 0..L-1 の本体最終層マルチストリーム出力)
        next_token_embeds:  [B, L, H]            (位置 1..L の正解/次トークン埋め込み)
        戻り値:             [B, L, H]            (位置 2..L+1 を予測する lm_head 入力ベクトル)
        """
        B, L, _ = next_token_embeds.shape
        e_norm = self.pre_fc_norm_embedding(next_token_embeds)
        h_norm = self.pre_fc_norm_hidden(trunk_multi_hidden)
        e_fc = self.fc_embedding(e_norm)  # [B, L, H]
        h_fc = self.fc_hidden(h_norm.view(B, L, self.hc_count, self.hidden_size)).flatten(-2)  # [B, L, 4*H]
        x = h_fc + e_fc.repeat(1, 1, self.hc_count)
        x = self.layers[0](
            x,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            conv_mask=None,
            cache=None,
            ple_input_ids=None,
        )
        return self.hyper_connection_mixer(x)
