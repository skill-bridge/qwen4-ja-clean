"""HuggingFace transformers 用の軽量日本語文字種・サブワード連結ガード（設計 5.C）。

vLLM 版（guard/vllm_ja_guard.py）と同一の判定規則・ソフト減算罰（-λ）を transformers.LogitsProcessor として提供する。
使い方:
  from guard.hf_ja_guard import JaScriptLogitsProcessor
  proc = JaScriptLogitsProcessor("guard/guard_meta.json", prompt_text="質問文")
  model.generate(..., logits_processor=[proc])
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import torch
from transformers import LogitsProcessor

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


class JaScriptLogitsProcessor(LogitsProcessor):
    def __init__(
        self,
        meta_path: str | Path,
        prompt_text: str,
        prompt_ids: list[int] | None = None,
        lam_hard: float = 9.0,
        lam_subword: float = 7.0,
    ):
        meta = json.loads(Path(meta_path).read_text(encoding="utf-8"))
        self.V = int(meta["vocab_size"])
        self.think_end_id = int(meta["think_end_id"])
        tok_strings: list[str] = meta["tok_strings"]

        is_ja = bool(KANA_RE.search(prompt_text) or ASK_JA_RE.search(prompt_text))
        sole_latin = bool(SOLE_LATIN_OUT_RE.search(prompt_text))
        self.active = is_ja
        self.lam_zh = 0.0 if (not is_ja or WANT_ZH_RE.search(prompt_text)) else lam_hard
        self.lam_ko = 0.0 if (not is_ja or WANT_KO_RE.search(prompt_text)) else lam_hard
        self.lam_other = 0.0 if (not is_ja or WANT_OTHER_RE.search(prompt_text)) else lam_hard
        self.lam_sub = 0.0 if (not is_ja or sole_latin) else lam_subword

        exempt = set(prompt_ids or [])
        p_chars = set(prompt_text)
        for tid in meta["zh_bad_ids"] + meta["ko_bad_ids"] + meta["other_bad_ids"]:
            s = tok_strings[tid]
            if s and all(ch in p_chars for ch in s):
                exempt.add(tid)
        self.exempt_ids = sorted(i for i in exempt if 0 <= i < self.V)
        self.zh_ids = [i for i in meta["zh_bad_ids"] if i not in exempt]
        self.ko_ids = [i for i in meta["ko_bad_ids"] if i not in exempt]
        self.other_ids = [i for i in meta["other_bad_ids"] if i not in exempt]
        self.ns_ids = [i for i in meta["nospace_latin_ids"] if i not in exempt]
        self.ends_ja = set(meta["ends_ja_ids"])
        self._base_pen: torch.Tensor | None = None
        self._sub_pen: torch.Tensor | None = None

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        if not self.active and self.lam_zh == 0 and self.lam_ko == 0 and self.lam_other == 0:
            return scores
        V = scores.size(-1)
        if self._base_pen is None or self._base_pen.device != scores.device:
            bp = torch.zeros(V, dtype=scores.dtype, device=scores.device)
            if self.lam_zh > 0 and self.zh_ids:
                bp[self.zh_ids] = self.lam_zh
            if self.lam_ko > 0 and self.ko_ids:
                bp[self.ko_ids] = self.lam_ko
            if self.lam_other > 0 and self.other_ids:
                bp[self.other_ids] = self.lam_other
            self._base_pen = bp
            sp = torch.zeros(V, dtype=scores.dtype, device=scores.device)
            if self.lam_sub > 0 and self.ns_ids:
                sp[self.ns_ids] = self.lam_sub
            self._sub_pen = sp

        for row in range(input_ids.size(0)):
            seq = input_ids[row]
            if not bool((seq == self.think_end_id).any().item()):
                continue
            scores[row] = scores[row] - self._base_pen[:V]
            if int(seq[-1].item()) in self.ends_ja:
                scores[row] = scores[row] - self._sub_pen[:V]
        return scores
