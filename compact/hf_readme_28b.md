---
license: apache-2.0
base_model: Qwen/Qwen4-35B-A3B
language:
  - ja
  - en
pipeline_tag: text-generation
library_name: transformers
tags:
  - qwen4
  - japanese
  - moe
  - language-mixing
  - expert-pruning
---

# Qwen4-28B-A3B-ja-clean（専門家を 256 → 192 に絞った小型版）

**`satost112/Qwen4-28B-A3B-ja-clean`** は、Alibaba Qwen チームが 2026年12月4日に Apache-2.0 ライセンスで公開した **[`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B)**（リビジョン `849378c8db0d4537b7c6731738147378729d8920`）をもとに、日本語の回答に中国語（簡体字）・ハングル・英単語の断片が混ざる言語混入を抑えた **[`satost112/Qwen4-35B-A3B-ja-clean`](https://huggingface.co/satost112/Qwen4-35B-A3B-ja-clean)** の小型版です。各層の MoE 専門家を 256 個から 192 個に減らし、GPU に常駐させる本体を約 276 億パラメータにしました。1 トークンあたりに動かすのは元のモデルと同じ約 30 億パラメータです。

- **4bit・3bit に圧縮した単一ファイル版（llama.cpp / LM Studio / Ollama 向け）**: **[`satost112/Qwen4-28B-A3B-ja-clean-GGUF`](https://huggingface.co/satost112/Qwen4-28B-A3B-ja-clean-GGUF)**
- **学習・評価コード**: **[`skill-bridge/qwen4-ja-clean`（GitHub）](https://github.com/skill-bridge/qwen4-ja-clean)** の `compact/`
- 開発・公開: [スキルブリッジ株式会社](https://skillbridge.co.jp/)。元のモデルと同じ **Apache-2.0 ライセンス**（`LICENSE`・`NOTICE` 同梱）です。

## 35B 版との違い

| | `Qwen4-35B-A3B-ja-clean` | **本モデル（28B）** |
|---|---:|---:|
| 各層の MoE 専門家の数 | 256 | **192** |
| GPU に常駐させる本体 | 約 351 億パラメータ | **約 276 億パラメータ** |
| 1 トークンあたりに動かす部分 | 約 30 億パラメータ | 約 30 億パラメータ |
| 第 1 層の単語連想表（PLE） | あり | あり（無改変で残す） |
| 日本語の総合点 `pfgen-bench` | **0.7613** | 0.7008 |
| 簡体字混入（日本語 300 問・思考なし） | 5/300（1.7%） | **2/300（0.7%）** |

専門家を減らした分、`pfgen-bench` の点は 35B 版と元のモデル（0.7285）より下がります。混入はより少なくなりました。知識を広く問う用途で点を優先する場合は 35B 版を、GPU メモリを抑えて日本語の混入を減らしたい場合は本モデルと GGUF 版を選んでください。

## 作り方

1. **専門家の選び方**: 日本語（重み 75%）と、翻訳・外国語・コード・数学（重み 25%）の文章を流し、全 40 層と MTP 層の専門家ごとに「ルーターの重み × 専門家の出力の大きさ」を測りました。各層で上位 192 個を残し、ルーター重み付きの出力の 96.8% を保っています（どの専門家を残したかは `compact_pruning_manifest.json`）。
2. **単語連想表（PLE）は削らない**: 第 1 層の N-gram 表は、削ると知識問題の答えが崩れることを確かめたため、無改変で残しました。llama.cpp では必要な行だけを読み出すので、GPU メモリをほとんど使いません。
3. **4bit 圧縮を見越した蒸留**: 35B 版（`satost112/Qwen4-35B-A3B-ja-clean`）の出力分布を教師にして、4bit 量子化の誤差を模擬した状態で、第 24〜39 層のルーター、第 32〜39 層の出口付近の射影、`lm_head`、MTP（先読み）層を 1 周（2,596 系列・325 ステップ）学習しました。日本語の混入が始まる位置には、35B 版と同じく指示文脈を混ぜた教師を使っています。

改変したテンソルの一覧と根拠は同梱の `NOTICE` に書いています。

## 同一条件での評価（2026年12月9日測定）

NVIDIA H200 1 基・vLLM（MTP で 3 トークン先読み）・35B 版と同じプロンプト・同じ採点スクリプトで測りました。

- **日本語の総合点**: [`pfgen-bench`](https://github.com/pfnet-research/pfgen-bench)（50 問 × 30 試行、思考なし）
- **言語混入**: 学習に使っていない 360 問のうち、日本語で答える 300 問
  - 思考なし・反復抑止あり: `temperature=0.7`、`top_p=0.8`、`top_k=20`、`presence_penalty=1.5`
  - 思考なし・反復抑止なし: 同上で `presence_penalty=0.0`
  - 思考あり: `temperature=0.8`、`top_p=0.95`、`reasoning_effort=low`
- **外国語で答える課題の保持**: 翻訳・外国語での回答を求めた 27 問

| モデル | `pfgen-bench` | 簡体字混入（思考なし・反復抑止あり） | 簡体字混入（思考なし・反復抑止なし） | 簡体字混入（思考あり） | 和文直後の英小文字連結（反復抑止あり） | 全他言語文字混入（反復抑止あり） | 外国語課題の保持 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **本モデル（28B・重み単体）** | **0.7008** | **2/300（0.7%）** | **1/300（0.3%）** | **0/300（0.0%）** | **2/300（0.7%）** | **3/300（1.0%）** | **27/27** |
| **本モデル＋同梱の推論時ガード** | **0.7035** | **3/300（1.0%）** | **0/300（0.0%）** | **1/300（0.3%）** | **1/300（0.3%）** | **5/300（1.7%）** | **27/27** |
| [`Qwen4-35B-A3B-ja-clean`](https://huggingface.co/satost112/Qwen4-35B-A3B-ja-clean)（35B・重み単体） | 0.7613 | 5/300（1.7%） | 1/300（0.3%） | 7/300（2.3%） | 6/300（2.0%） | 6/300（2.0%） | 27/27 |
| 元の [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) | 0.7285 | 138/300（46.0%） | 113/300（37.7%） | 175/300（58.3%） | 66/300（22.0%） | 141/300（47.0%） | — |

- 回答の途中終了と空欄: 思考なし・反復抑止ありで 0 件。反復抑止なしで途中終了 4 件、思考ありで途中終了 4 件・空欄 3 件（重み単体）。
- 生成速度: 思考なし・反復抑止ありの 360 問を一括で流したとき、毎秒約 3,437 トークン（重み単体）、毎秒約 2,932 トークン（ガード併用）。

## 使い方

元の `Qwen/Qwen4-35B-A3B` と同じ読み込み方で動きます。専門家の数は `config.json` の `num_experts: 192` で指定しているので、推論エンジンへの改造は要りません。

### vLLM

```bash
vllm serve satost112/Qwen4-28B-A3B-ja-clean \
  --trust-remote-code \
  --language-model-only \
  --reasoning-parser qwen4 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3}' \
  --max-model-len 32768
```

### 推論時ガードを併用する場合

`guard/` に 35B 版と同じ軽量ガード（vLLM 用 `vllm_ja_guard.py`、Transformers 用 `hf_ja_guard.py`）を同梱しています。使い方は [GitHub リポジトリの `guard/`](https://github.com/skill-bridge/qwen4-ja-clean/tree/main/guard) を参照してください。

### Transformers

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "satost112/Qwen4-28B-A3B-ja-clean"
tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype="auto", device_map="auto", trust_remote_code=True)

messages = [{"role": "user", "content": "社内文書を検索・要約するローカルLLM導入の要点を3つに整理してください。"}]
text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
inputs = tokenizer([text], return_tensors="pt").to(model.device)
outputs = model.generate(**inputs, max_new_tokens=512, temperature=0.7, top_p=0.8, top_k=20)
print(tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True))
```

BF16 のファイルは合計約 97GB（単語連想表を含む）です。GPU メモリの少ない環境では GGUF 版を使ってください。

## ライセンス・開発元

- **ライセンス**: Apache License 2.0（同梱の `LICENSE`・`NOTICE`）
- **ベースモデル**: Alibaba Qwen チーム [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B)
- **開発・公開**: [スキルブリッジ株式会社](https://skillbridge.co.jp/) — 企業のシステム開発・保守とローカルLLM／生成AI導入を月額65万円（税別）で引き受ける **[Aile AI 開発チーム](https://skillbridge.co.jp/ai-kaihatsu-teigaku/)** を運営しています。
