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

# Qwen4-28B-A3B-ja-clean（専門家を 256 → 192 に絞った 16GB GPU 対応・日本語混入抑制モデル）

**`satost112/Qwen4-28B-A3B-ja-clean`** は、Alibaba Qwen チームが 2026年12月4日に Apache-2.0 ライセンスで公開した **[`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B)**（リビジョン `849378c8db0d4537b7c6731738147378729d8920`）をもとに、日本語の回答に中国語（簡体字）・ハングル・英単語の断片が混ざる言語混入を抑えた **[`satost112/Qwen4-35B-A3B-ja-clean`](https://huggingface.co/satost112/Qwen4-35B-A3B-ja-clean)** の小型版です。各層の MoE 専門家を 256 個から 192 個に減らし、GPU に常駐させる本体を約 276 億パラメータに圧縮しました。1 トークンあたりに動かす活性パラメータは元のモデルと同じ約 30 億です。

7 分野均等正規化による専門家選定と全 40 層・出力結合層の知識回復蒸留により、初版（v1）から記号抽出分の正答率で日本語知識（`JMMLU`）を **+3.0 ポイント**（64.54% → 67.50%、16 トークン上限の素点では +5.0 ポイント）、英語知識（`MMLU`）を **+3.6 ポイント**（70.60% → 74.18%、同素点では +4.9 ポイント）、書式・指示追従（`IFEval`）を **+4.3 ポイント**（75.60% → 79.85%）引き上げました。標準条件（日本語 300 問）の簡体字混入は **0/300（0.0%）**（300 問規模では 35B 版 5/300 と標本誤差の範囲で同水準）です。

- **16GB GPU クラス対応の単一ファイル GGUF 版（`llama.cpp --lazy-mode on` 向け）**: **[`satost112/Qwen4-28B-A3B-ja-clean-GGUF`](https://huggingface.co/satost112/Qwen4-28B-A3B-ja-clean-GGUF)**（データセンター GPU の NVIDIA H200 上・16,384 トークン文脈での実測 GPU メモリ: `IQ3_M` **12.62 GiB［12,925 MiB、画面併用 16GB PC 向け］**、`IQ4_XS` **14.91 GiB［15,269 MiB、画面出力なしの専用 16GB 機でぎりぎり収まる水準］**）
- **学習・評価・量子化コード**: **[`skill-bridge/qwen4-ja-clean`（GitHub）](https://github.com/skill-bridge/qwen4-ja-clean)** の `compact/`
- **開発・公開**: [スキルブリッジ株式会社](https://skillbridge.co.jp/)。元のモデルと同じ **Apache-2.0 ライセンス**（`LICENSE`・`NOTICE` 同梱）です。

## 35B 版との違い

| 項目 | `Qwen4-35B-A3B-ja-clean`（35B） | **本モデル（28B）** |
|---|---:|---:|
| 各層の MoE 専門家の数 | 256 | **192** |
| GPU に常駐させる本体 | 約 351 億パラメータ | **約 276 億パラメータ** |
| 1 トークンあたりに動かす部分 | 約 30 億パラメータ | 約 30 億パラメータ |
| 第 1 層の単語連想表（PLE） | あり | あり（無改変で保持） |
| 4bit GGUF（`IQ4_XS`・16k 文脈）の H200 実測 GPU メモリ | [`18.92 GiB`（24GB GPU 向け）](https://huggingface.co/satost112/Qwen4-35B-A3B-ja-clean-GGUF) | **14.91 GiB（専用 16GB 環境、画面併用機は `IQ3_M` 12.62 GiB）** |
| 日本語の総合点 `pfgen-bench`（vLLM 単発取得） | **0.7613** | 0.7049（`llama.cpp` `IQ4_XS`: 0.6997 ※空回答再試行あり） |
| 簡体字混入（日本語 300 問・思考なし `pp=1.5`） | 5/300（1.7%） | 0/300（0.0%）（`pp=0` は双方 1/300、標本誤差の範囲で同水準） |
| 指示追従 `IFEval`（問題単位厳格一致・541 問） | 79.67%（431/541） | 79.85%（432/541、1 問差で同水準） |
| 英語の知識 `MMLU`（記号抽出分 / 16トークン上限素点） | **75.74%** / 69.63% | 74.18% / 73.15% |
| 日本語の知識 `JMMLU`（記号抽出分 / 16トークン上限素点） | **74.47%** / **72.58%** | 67.50% / 67.40% |

各層 64 個（全体で約 75 億パラメータ分）の専門家を削減したトレードオフとして、日本語の網羅的な知識想起を問う `JMMLU` は 35B 版より約 7.0 ポイント（記号抽出できた設問での比較。16 トークン上限の素点では 5.2 ポイント）下がり、`pfgen-bench` の有用さも低下します。4 択試験（`JMMLU`・`MMLU`）の 16 トークン上限素点では `MMLU` が 28B 版（73.15%）の方が 35B 版（69.63%）より高く見えますが、これは 35B 版が前置き文を出力して先頭 16 トークンに記号が出なかった設問が 1,132 問（28B 版は 195 問）あったためです。記号を抽出できた設問の正答率は 35B 版（75.74%）が 28B 版（74.18%）を上回ります。

一方、言語混入の少なさと指示追従（`IFEval`、541 問中 1 問差）は 35B 版と同水準を維持しています。GGUF 化（`IQ3_M` H200 実測 12.62 GiB、および画面出力なしの専用機向けの `IQ4_XS` 同 14.91 GiB）により、**16GB クラスの単一 GPU で全 41 層を GPU に載せて動作する容量**に収めています。GPU メモリに余裕があり知識量を最優先する場合は 35B 版を、16GB クラスの GPU で日本語混入を抑えたローカル実行を行いたい場合は本モデルおよび GGUF 版を選んでください。

## 作り方と設計判断

1. **7 分野均等正規化の REAP 専門家選定（256 → 192）**:
   日本語の会話文だけに偏って専門家を選ぶと、英語・数学・プログラムと共有されている言語横断の学術・論理系専門家が削られ、`JMMLU` が 62% 台へ落ちることを実測で確認しました。そこで 7 分野（日本語対話・日本語思考・外国語保持・日本語 Wikipedia・英語 Wikipedia・コード・数学）の活性度と出力ノルムの積（REAP）を分野ごとに正規化して均等重みで合算し、学習前の教師との KL 情報量が最小となる各層 192 個を選定しました（残した専門家番号は `compact_pruning_manifest.json` に収録）。
2. **単語連想表（PLE）は無改変で保持**:
   第 1 層の N-gram 辞書は、圧縮・削除すると固有名詞や多語表現の想起が崩れることを検証済みのため、無改変で保持しています。`llama.cpp` では `--lazy-mode on` のオンデマンド読み込みにより GPU メモリを消費しません。
3. **全 40 層・複数流路結合層・MTP の知識回復蒸留**:
   35B 版（`satost112/Qwen4-35B-A3B-ja-clean`）の出力分布を教師とし、日本語対話と 4 分野知識文章（日本語・英語 Wikipedia、コード、数学）の双方を使って、全 40 層の注意機構・共有専門家・ルーター、4 本の並列残差流路を束ねる `hyper_connection_mixer`、`lm_head`、および MTP（先読み）層を 4bit 擬似量子化ノイズ（`--qat-prob 0.5`）付きで再整合しました（2026-12-09 学習の第 2 版 `v2`）。

改変したテンソルの一覧と根拠は同梱の `NOTICE` に記載しています。

## 評価結果（2026年12月9日〜10日測定）

NVIDIA H200 1 基・同一プロンプトで測定した結果です。BF16 各モデルは vLLM（MTP 3 トークン先読み・単発取得）で測定し、`GGUF IQ4_XS` のみ `llama-server`（`pfgen-bench` は空回答時最大 4 回再試行あり）で測定しています。

### 1. 日本語生成スコア（`pfgen-bench`）と言語混入率

- **日本語の総合点**: [`pfgen-bench`](https://github.com/pfnet-research/pfgen-bench)（50 問 × 30 試行、思考なし）
- **言語混入**: 学習から除外した開発セット 360 問のうち、日本語回答を求める 300 問
  - 思考なし・反復抑止あり: `temperature=0.7`、`top_p=0.8`、`top_k=20`、`presence_penalty=1.5`
  - 思考なし・反復抑止なし: 同上で `presence_penalty=0.0`
  - 思考あり: `temperature=0.8`、`top_p=0.95`、`reasoning_effort=low`
- **外国語課題の保持**: 翻訳・指定外国語での出力を求めた 27 問

| モデル | `pfgen-bench` | 簡体字混入（思考なし `pp=1.5`） | 簡体字混入（思考なし `pp=0`） | 簡体字混入（思考あり） | 和文直後の英小文字連結（`pp=1.5`） | 全他言語文字混入（`pp=1.5`） | 外国語課題の保持 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **本モデル（28B・重み単体）** | **0.7049** | **0/300（0.0%）** | **1/300（0.3%）** | **2/300（0.7%）** | **1/300（0.3%）** | **2/300（0.7%）** | **27/27** |
| **本モデル＋同梱の推論時ガード** | **0.7029** | **0/300（0.0%）** | **2/300（0.7%）** | **1/300（0.3%）** | **0/300（0.0%）** | **3/300（1.0%）** | **27/27** |
| **[`GGUF IQ4_XS`](https://huggingface.co/satost112/Qwen4-28B-A3B-ja-clean-GGUF)（4bit・H200 実測 14.9GiB VRAM）** | **0.6997**（※1） | **0/300（0.0%）** | **1/300（0.3%）** | — | **1/300（0.3%）** | **2/300（0.7%）** | **27/27** |
| 旧 28B 初版（参考・会話偏重選定） | 0.7008 | 2/300（0.7%） | 1/300（0.3%） | 0/300（0.0%） | 2/300（0.7%） | 3/300（1.0%） | 27/27 |
| [`Qwen4-35B-A3B-ja-clean`](https://huggingface.co/satost112/Qwen4-35B-A3B-ja-clean)（35B・重み単体） | 0.7613 | 5/300（1.7%） | 1/300（0.3%） | 7/300（2.3%） | 6/300（2.0%） | 6/300（2.0%） | 27/27 |
| 元の [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) | 0.7320（※2） | 138/300（46.0%） | 113/300（37.7%） | 175/300（58.3%） | 66/300（22.0%） | 141/300（47.0%） | 27/27 |

- ※1: `GGUF IQ4_XS`（`llama-server`）の `pfgen-bench` のみ、先頭 0 文字目の `Q:` 反復で空文字列になった際に `stop=["\nQ:"]` で最大 4 回再取得する実行器で測定しています（他の BF16 行はすべて vLLM 上での単発取得）。
- ※2: 元の `Qwen/Qwen4-35B-A3B` の `pfgen-bench` は 2026-12-09 の同一環境再測定値が `0.7320`、2026-12-06〜07 の初回測定値が `0.7285` です（言語混入列は 360 問開発セットでの測定値）。
- 回答の途中終了・空欄・反復: 本モデル（重み単体）は思考なし `pp=1.5` で **0 / 0 / 0 件**、`pp=0` で **1 / 0 / 0 件**。同梱ガード併用時は思考なしの両条件とも **0 / 0 / 0 件**、和文直後の空白なし英小文字連結（`インtranet` 型）も全 3 条件（延べ 900 問）で **0 件** です。

### 2. 知識・算数・コード生成・指示追従の 6 試験（思考なし・温度 0）

| モデル | `JMMLU` 素点 / 記号抽出分（7,536 問） | `MMLU` 素点 / 記号抽出分（14,042 問） | `GSM8K`（英語算数 1,319 問） | `MGSM-ja`（日本語算数 250 問） | `HumanEval`（Python 164 問） | `IFEval`（指示追従 541 問） |
|---|---:|---:|---:|---:|---:|---:|
| **本モデル（28B・192 専門家）** | **67.40%** / **67.50%** | **73.15%** / **74.18%** | **96.21%** | **85.20%** | **90.24%** | **79.85%（432/541）** |
| 旧 28B 初版（参考・会話偏重選定） | 62.41% / 64.54% | 68.23% / 70.60% | 96.82% | 86.80% | 89.63% | 75.60%（409/541） |
| [`Qwen4-35B-A3B-ja-clean`](https://huggingface.co/satost112/Qwen4-35B-A3B-ja-clean)（35B・256 専門家） | 72.58% / 74.47% | 69.63% / 75.74% | 96.59% | 86.80% | 92.07% | 79.67%（431/541） |
| 元の [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B)（35B・256 専門家） | 73.50% / 74.24% | 67.96% / 75.77% | 96.66% | 88.40% | 94.51% | 80.59%（436/541） |

※ `JMMLU`・`MMLU` の「素点」は `max_tokens=16` 上限で先頭 16 トークン以内に単独の `A`〜`D` が出なかった回答（35B 版 `MMLU` で 1,132 問・`JMMLU` で 191 問、28B 本モデル `MMLU` で 195 問・`JMMLU` で 11 問）を不正解とした値、「記号抽出分」は記号を抽出できた設問での正答率です。

## 使い方

元の `Qwen/Qwen4-35B-A3B` と同じ読み込み方で動作します。専門家の数は `config.json` の `num_experts: 192` で定義されているため、推論エンジンへのパッチは不要です。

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

`guard/` に 35B 版と共通の軽量ガード（vLLM 用 `vllm_ja_guard.py`、Transformers 用 `hf_ja_guard.py`）を同梱しています。設定方法は [GitHub リポジトリの `guard/`](https://github.com/skill-bridge/qwen4-ja-clean/tree/main/guard) を参照してください。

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

BF16 のチェックポイントは合計約 97GB（第 1 層の単語連想表を含む）です。16GB〜24GB の単一 GPU で動かす場合は **[`satost112/Qwen4-28B-A3B-ja-clean-GGUF`](https://huggingface.co/satost112/Qwen4-28B-A3B-ja-clean-GGUF)** を使用してください。

## ライセンス・開発元

- **ライセンス**: Apache License 2.0（同梱の `LICENSE`・`NOTICE`）
- **ベースモデル**: Alibaba Qwen チーム [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B)
- **開発・公開**: [スキルブリッジ株式会社](https://skillbridge.co.jp/) — 企業のシステム開発・保守とローカルLLM／生成AI導入を月額65万円（税別）で引き受ける **[Aile AI 開発チーム](https://skillbridge.co.jp/ai-kaihatsu-teigaku/)** を提供しています。
