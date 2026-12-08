"""vLLM Model Runner V2 用の軽量日本語文字種・サブワード連結ガード（設計 5.C）。

特徴:
- インポート時に torch / CUDA を読み込まない（vLLM フロントエンド検証プロセス互換）。
- プロンプトの言語と指示から、日本語で回答する課題かどうか・求められた外国語（中国語・韓国語・ロシア語等）が
  あるかをリクエスト単位で自動判定し、他言語課題・翻訳課題での過剰抑制をゼロに保つ。
- プロンプトに出現したトークンおよびプロンプト内の文字で構成される外国語トークンをリクエストごとに免除する。
- 思考区間（<think>...</think>）は縛らず、</think> 出力後の最終回答のみソフトな減算罰（-λ）を適用する。
- カタカナ・ひらがな・漢字の直後トークンでのみ空白なし英小文字（インtranet・カップola 型）を抑え、
  単独の製品名（hulu・au PAY）や技術用語・数式には影響を与えない。
- リクエスト単位で extra_body={"vllm_xargs": {"ja_guard": false}} により無効化できる。
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import TYPE_CHECKING

from vllm.v1.worker.gpu.sample.logits_processor.interface import (
    LogitsContext,
    LogitsProcessor,
    LogitsProcRequestState,
)

if TYPE_CHECKING:
    import torch
    from vllm.config import VllmConfig
    from vllm.sampling_params import SamplingParams

KANA_RE = re.compile(r"[\u3040-\u309f\u30a0-\u30ff]")
ASK_JA_RE = re.compile(r"日本語|和訳|Write in Japanese|in Japanese|Japanese", re.I)
SOLE_LATIN_OUT_RE = re.compile(
    r"(英語|フランス語|スペイン語|ドイツ語)(に|へ)(翻訳|訳し|書き換え)"
    r"|英訳して|和文英訳|Translate (into|to) (English|French|Spanish|German)",
    re.I,
)
WANT_ZH_RE = re.compile(r"中国語|中文|簡体字|繁体字|漢詩|漢文|ピンイン|pinyin|Chinese", re.I)
WANT_KO_RE = re.compile(r"韓国語|朝鮮語|ハングル|Korean", re.I)
WANT_OTHER_RE = re.compile(
    r"ロシア|キリル|IPA|国際音声記号|音声記号|母音|アラビア|タイ語|ヒンディー|ヘブライ|ギリシャ|Cyrillic|Russian|phonetic",
    re.I,
)
MAX_EXEMPT_SLOTS = 1024


class JaScriptGuard(LogitsProcessor):
    @classmethod
    def validate_params(cls, sampling_params: SamplingParams) -> None:
        extra = getattr(sampling_params, "extra_args", None) or {}
        if "ja_guard" in extra and not isinstance(extra["ja_guard"], bool):
            raise ValueError("ja_guard must be a boolean")
        if "ja_guard_lam" in extra and not isinstance(extra["ja_guard_lam"], (int, float)):
            raise ValueError("ja_guard_lam must be numeric")

    def __init__(self, vllm_config: VllmConfig, req_states: LogitsProcRequestState):
        import torch

        self.torch = torch
        self.req_states = req_states
        self.device = req_states.device
        self.V = req_states.vocab_size
        self.max_reqs = req_states.max_num_reqs

        meta_path = Path(os.environ.get("JA_GUARD_META", "/guard/guard_meta.json"))
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        self.think_end_id = int(meta["think_end_id"])
        self.tok_strings: list[str] = meta["tok_strings"]
        self.zh_bad_ids = [i for i in meta["zh_bad_ids"] if i < self.V]
        self.ko_bad_ids = [i for i in meta["ko_bad_ids"] if i < self.V]
        self.other_bad_ids = [i for i in meta["other_bad_ids"] if i < self.V]

        # [4, V] クラス行列: 0=zh, 1=ko, 2=other, 3=nospace_latin_subword
        class_mat = torch.zeros((4, self.V), dtype=torch.float32, device=self.device)
        if self.zh_bad_ids:
            class_mat[0, torch.tensor(self.zh_bad_ids, dtype=torch.long, device=self.device)] = 1.0
        if self.ko_bad_ids:
            class_mat[1, torch.tensor(self.ko_bad_ids, dtype=torch.long, device=self.device)] = 1.0
        if self.other_bad_ids:
            class_mat[2, torch.tensor(self.other_bad_ids, dtype=torch.long, device=self.device)] = 1.0
        ns_ids = [i for i in meta["nospace_latin_ids"] if i < self.V]
        if ns_ids:
            class_mat[3, torch.tensor(ns_ids, dtype=torch.long, device=self.device)] = 1.0
        self.class_mat = class_mat

        ends_ja = torch.zeros(self.V, dtype=torch.float32, device=self.device)
        ej_ids = [i for i in meta["ends_ja_ids"] if i < self.V]
        if ej_ids:
            ends_ja[torch.tensor(ej_ids, dtype=torch.long, device=self.device)] = 1.0
        self.ends_ja = ends_ja

        # 外国語トークン文字逆引き（プロンプト内の引用文字で構成されるトークンを高速に免除するため）
        self.foreign_tok_chars: list[tuple[int, str]] = []
        for tid in self.zh_bad_ids + self.ko_bad_ids + self.other_bad_ids:
            s = self.tok_strings[tid]
            if s:
                self.foreign_tok_chars.append((tid, s))

        self.slot_active = torch.zeros(self.max_reqs, dtype=torch.bool, device=self.device)
        self.slot_past_think = torch.zeros(self.max_reqs, dtype=torch.bool, device=self.device)
        self.slot_lams = torch.zeros((self.max_reqs, 4), dtype=torch.float32, device=self.device)
        self.slot_exempt = torch.zeros((self.max_reqs, MAX_EXEMPT_SLOTS), dtype=torch.long, device=self.device)
        self.slot_has_exempt = torch.zeros(self.max_reqs, dtype=torch.bool, device=self.device)
        self.slot_prompt_len: dict[int, int] = {}
        self.pending_slots: dict[int, float] = {}
        self.watching_think: set[int] = set()

    def add_request(self, req_idx: int, sampling_params: SamplingParams) -> bool:
        extra = getattr(sampling_params, "extra_args", None) or {}
        self.watching_think.discard(req_idx)
        if extra.get("ja_guard") is False:
            self.pending_slots.pop(req_idx, None)
            self.slot_active[req_idx] = False
            self.slot_past_think[req_idx] = False
            self.slot_lams[req_idx].zero_()
            self.slot_has_exempt[req_idx] = False
            return False
        lam = float(extra.get("ja_guard_lam", 9.0))
        self.pending_slots[req_idx] = lam
        return True

    def apply_staged_writes(self) -> None:
        if not self.pending_slots:
            return
        torch = self.torch
        pending = list(self.pending_slots.items())
        self.pending_slots.clear()

        for req_idx, lam_hard in pending:
            plen = int(self.req_states.prompt_len.np[req_idx])
            self.slot_prompt_len[req_idx] = plen
            if plen <= 0:
                self.slot_active[req_idx] = False
                continue
            p_ids = self.req_states.all_token_ids.gpu[req_idx, :plen].tolist()
            raw_text = "".join(self.tok_strings[i] for i in p_ids if 0 <= i < self.V)
            # Qwen4 の自動システムヘッダ（system\nReasoning effort is set to ...）を除いて本文を見る
            user_body = re.sub(r"^(?:system\s*)?Reasoning effort is set to [a-z]+\.\s*(?:user\s*)?", "", raw_text)

            is_ja = bool(KANA_RE.search(user_body) or ASK_JA_RE.search(user_body))
            if not is_ja:
                self.slot_active[req_idx] = False
                self.slot_past_think[req_idx] = False
                self.slot_lams[req_idx].zero_()
                continue

            sole_latin = bool(SOLE_LATIN_OUT_RE.search(user_body))
            lam_zh = 0.0 if WANT_ZH_RE.search(user_body) else lam_hard
            lam_ko = 0.0 if WANT_KO_RE.search(user_body) else lam_hard
            lam_other = 0.0 if WANT_OTHER_RE.search(user_body) else lam_hard
            lam_sub = 0.0 if sole_latin else min(7.0, lam_hard)

            if lam_zh == 0.0 and lam_ko == 0.0 and lam_other == 0.0 and lam_sub == 0.0:
                self.slot_active[req_idx] = False
                self.slot_past_think[req_idx] = False
                self.slot_lams[req_idx].zero_()
                continue

            self.slot_active[req_idx] = True
            self.slot_lams[req_idx] = torch.tensor(
                [lam_zh, lam_ko, lam_other, lam_sub], dtype=torch.float32, device=self.device
            )

            past_think = self.think_end_id in p_ids[max(0, plen - 5) :]
            self.slot_past_think[req_idx] = past_think
            if not past_think:
                self.watching_think.add(req_idx)

            exempt = {i for i in p_ids if 0 <= i < self.V}
            p_chars = set(user_body)
            for tid, s in self.foreign_tok_chars:
                if all(ch in p_chars for ch in s):
                    exempt.add(tid)
            if exempt:
                ex_list = sorted(exempt)[:MAX_EXEMPT_SLOTS]
                pad_id = ex_list[0]
                if len(ex_list) < MAX_EXEMPT_SLOTS:
                    ex_list.extend([pad_id] * (MAX_EXEMPT_SLOTS - len(ex_list)))
                self.slot_exempt[req_idx] = torch.tensor(ex_list, dtype=torch.long, device=self.device)
                self.slot_has_exempt[req_idx] = True
            else:
                self.slot_has_exempt[req_idx] = False

    def apply(self, logits: torch.Tensor, ctx: LogitsContext) -> torch.Tensor:
        # 思考ありリクエストで </think> が出力済みかを確認する
        if self.watching_think:
            done_watch = []
            for req_idx in list(self.watching_think):
                if not bool(self.slot_active[req_idx].item()):
                    done_watch.append(req_idx)
                    continue
                tlen = int(self.req_states.total_len.gpu[req_idx].item())
                plen = self.slot_prompt_len.get(req_idx, 0)
                if tlen > plen:
                    gen_slice = self.req_states.all_token_ids.gpu[req_idx, plen:tlen]
                    if bool((gen_slice == self.think_end_id).any().item()):
                        self.slot_past_think[req_idx] = True
                        done_watch.append(req_idx)
            for req_idx in done_watch:
                self.watching_think.discard(req_idx)

        slots = ctx.expanded_idx_mapping.long()
        # MTP ドラフトで現在のステップの input_ids 自体が </think> の行も有効化する
        row_ready = self.slot_active[slots] & (self.slot_past_think[slots] | (ctx.input_ids == self.think_end_id))
        if not bool(row_ready.any().item()):
            return logits

        torch = self.torch
        act_rows = torch.nonzero(row_ready, as_tuple=False).squeeze(-1)
        act_slots = slots[act_rows]
        prev_toks = ctx.input_ids[act_rows].clamp(0, self.V - 1)

        lams = self.slot_lams[act_slots].clone()
        lams[:, 3] = lams[:, 3] * self.ends_ja[prev_toks]

        # プロンプト免除トークンの元のロジットを退避して復元する
        has_ex = self.slot_has_exempt[act_slots]
        if bool(has_ex.any().item()):
            ex_idx = self.slot_exempt[act_slots]  # [M, MAX_EXEMPT_SLOTS]
            saved = logits[act_rows.unsqueeze(1), ex_idx]
        else:
            ex_idx = None
            saved = None

        logits[act_rows] = logits[act_rows] - (lams @ self.class_mat)

        if ex_idx is not None and saved is not None:
            logits[act_rows.unsqueeze(1), ex_idx] = torch.where(
                has_ex.unsqueeze(1), saved, logits[act_rows.unsqueeze(1), ex_idx]
            )
        return logits
