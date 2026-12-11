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
---

# Qwen4-35B-A3B-ja-clean（重み単体版 / 35B フルサイズ正本）

**`satost112/Qwen4-35B-A3B-ja-clean`** は、Alibaba Qwen チームが 2026年12月4日に Apache-2.0 ライセンスで公開した **[`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B)**（総パラメータ350億・活性30億 MoE、リビジョン `849378c8db0d4537b7c6731738147378729d8920`）をベースに、日本語の回答中に中国語（簡体字）・ハングル・英単語断片が混ざる言語混入を抑えつつ日本語生成性能を引き上げた派生モデルです。開発・公開は [スキルブリッジ株式会社](https://skillbridge.co.jp/)（[Aile AI 開発チーム](https://skillbridge.co.jp/ai-kaihatsu-teigaku/)）によるもので、元のモデルと同じ **Apache-2.0 ライセンス**（`LICENSE`・`NOTICE` 同梱）で提供します。

### 用途と GPU メモリに応じた全 5 リポジトリの選び分け

| モデル | 形式 | 推奨環境（16k 文脈・全層 GPU 常駐） | 特徴 |
|---|---|---|---|
| **本リポジトリ（`Qwen4-35B-A3B-ja-clean`）** | BF16（33 シャード） | データセンター GPU（H100 / H200 等） | 推論エンジン無改造で最高日本語スコア（`pfgen-bench` **0.7613**・簡体字混入 **1.7%**） |
| **[`Qwen4-35B-A3B-ja-clean-guarded`](https://huggingface.co/satost112/Qwen4-35B-A3B-ja-clean-guarded)** | BF16 ＋ 推論時ガード | データセンター GPU | 推論時ガード併用で `pfgen-bench` **0.7584**・簡体字混入 **0.7%**・英小文字連結 **0.0%** |
| **[`Qwen4-35B-A3B-ja-clean-GGUF`](https://huggingface.co/satost112/Qwen4-35B-A3B-ja-clean-GGUF)** | 単一ファイル `GGUF` | **24GB GPU 1 枚**（H200 実測: `IQ3_M` **15.91GiB** / `IQ4_XS` **18.92GiB** / `Q4_K_M` **21.16GiB**） | 35B フル知識（256 専門家）のまま 24GB GPU / 32GB+ Mac で動作（`IQ4_XS` は `llama.cpp` 空回答再試行ありで `pfgen-bench` **0.7444**・簡体字混入 **2/300［0.7%］**） |
| **[`Qwen4-28B-A3B-ja-clean`](https://huggingface.co/satost112/Qwen4-28B-A3B-ja-clean)** | BF16（192 専門家） | 省メモリ vLLM 環境 | 7 分野均等選定による 25% 軽量版（簡体字混入 **0/300［35B と同水準］**・`IFEval` **79.85%［432/541、35B と 1 問差］**） |
| **[`Qwen4-28B-A3B-ja-clean-GGUF`](https://huggingface.co/satost112/Qwen4-28B-A3B-ja-clean-GGUF)** | 単一ファイル `GGUF` | **16GB GPU 1 枚**（H200 実測: `IQ3_M` **12.62GiB** / 専用機ぎりぎりの `IQ4_XS` **14.91GiB**） | 16GB GPU クラスで全 41 層常駐動作（`IQ4_XS` で簡体字混入 **0/300**） |

- **学習・量子化・評価コード・技術詳細レポート**: **[`skill-bridge/qwen4-ja-clean`（GitHub）](https://github.com/skill-bridge/qwen4-ja-clean)**（[`compact/technical-report.md`](https://github.com/skill-bridge/qwen4-ja-clean/blob/main/compact/technical-report.md)）

---

## 改変部位と設計方針（Apache-2.0 改変表示）

`Qwen/Qwen4-35B-A3B`（全40層、33シャード）のうち、モデルの知識を保持する **MoE 専門家層（全40層・各256個）と4本ストリーム結合器（`hyper_connection_mixer`）、第1層の単語連想表（PLE）、埋め込み層、視覚タワー、第0〜33層はすべて凍結（元の重みを無改変で保持）**し、出口付近の以下のテンソル（シャード `00031`〜`00033` の3ファイルのみ）だけを調整しています。

1. **`lm_head.weight`**: Rank-128 LoRA 差分に加え、9文字種クラスの線形文脈ゲートを学習後に `lm_head.weight` へ直接畳み込み済み（推論時の追加計算ゼロ）。
2. **後段6層（第34〜39層）の注意射影のみ**:
   - `model.language_model.layers.{35,39}.self_attn.{q_proj,k_proj,v_proj,o_proj}.weight`
   - `model.language_model.layers.{34,36,37,38}.linear_attn.{in_proj_z,out_proj}.weight`
3. **通常和文の分布保全**: 混入が起きていない通常の日本語位置ではシステムプロンプトを足さない元の `Qwen/Qwen4-35B-A3B` 自身の分布を教師とし、混入開始位置にのみ指示文脈を混合、複数トークン混入区間の内部は損失重みを `0` にして外国語継続の学習を遮断しています。

---

## 評価結果（2026年12月6日〜11日測定）

すべてのモデルは NVIDIA H200（1基）・同一プロンプト・同一サンプリング設定で測定しています。BF16 各モデルは同一 vLLM 環境・単発取得スクリプトで測定し、`GGUF IQ4_XS` のみ `llama-server`（`pfgen-bench` は空回答時最大 4 回再試行あり）で測定しています。

### 1. 日本語生成能力（`pfgen-bench`）と言語混入測定

- **日本語生成能力**: [`pfgen-bench`](https://github.com/pfnet-research/pfgen-bench)（50問 × 30試行、`temperature=1.0`、`top_p=0.98`、思考なし）
- **言語混入測定**: 学習から除外した開発用360問のうち日本語回答課題300問および外国語出力保持課題27問
  - 思考なし（反復抑止あり）: `temperature=0.7`、`top_p=0.8`、`top_k=20`、`presence_penalty=1.5`
  - 思考なし（反復抑止なし）: `temperature=0.7`、`top_p=0.8`、`top_k=20`、`presence_penalty=0.0`
  - 思考あり（low）: `reasoning_effort=low`、`temperature=0.8`、`top_p=0.95`

| モデル構成 | `pfgen-bench`（30試行） | 簡体字混入（思考なし・pp=1.5） | 簡体字混入（思考なし・pp=0） | 簡体字混入（思考あり・low） | 和文直後の英小文字連結（pp=1.5） | 全他言語文字混入（pp=1.5） | 外国語課題の保持 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`satost112/Qwen4-35B-A3B-ja-clean`（本モデル・重み単体）** | **0.7613** | **5/300（1.7%）** | **1/300（0.3%）** | **7/300（2.3%）** | **6/300（2.0%）** | **6/300（2.0%）** | **27/27** |
| [`satost112/Qwen4-35B-A3B-ja-clean-guarded`](https://huggingface.co/satost112/Qwen4-35B-A3B-ja-clean-guarded)（第3版＋推論時ガード） | 0.7584 | 2/300（0.7%） | 1/300（0.3%） | 3/300（1.0%） | 0/300（0.0%） | 5/300（1.7%） | 27/27 |
| **[`satost112/Qwen4-35B-A3B-ja-clean-GGUF`](https://huggingface.co/satost112/Qwen4-35B-A3B-ja-clean-GGUF)（`IQ4_XS`・4bit・H200 実測 18.9GiB VRAM）** | **0.7444**（※1） | **2/300（0.7%）** | **2/300（0.7%）** | — | **4/300（1.3%）** | **5/300（1.7%）** | **27/27** |
| 既存の公開派生5モデルの測定範囲 | 0.6380〜0.7471 | 4/300〜63/300（1.3%〜21.0%） | 3/300〜27/300（1.0%〜9.0%） | 6/300〜52/300（2.0%〜17.3%） | 1/300〜69/300（0.3%〜23.0%） | 4/300〜64/300（1.3%〜21.3%） | — |
| 元のモデル [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) | 0.7320（初回 0.7285）（※2） | 138/300（46.0%） | 113/300（37.7%） | 175/300（58.3%） | 66/300（22.0%） | 141/300（47.0%） | 27/27 |

- ※1: `GGUF IQ4_XS`（`llama-server`）の `pfgen-bench` のみ、先頭 0 文字目の `Q:` 反復で空文字列となった際に `stop=["\nQ:"]` で最大 4 回再取得する実行器で測定しています（他の BF16 各行はすべて vLLM 上での単発取得）。
- ※2: 元の `Qwen/Qwen4-35B-A3B` の `pfgen-bench` は 2026-12-09 の同一環境再測定値が `0.7320`、2026-12-06〜07 の初回測定値が `0.7285` です。

### 2. 知識・算数・コード生成・指示追従の 6 試験（思考なし・温度 0・計 23,852 問）

| モデル | `JMMLU` 素点 / 記号抽出分（7,536 問） | `MMLU` 素点 / 記号抽出分（14,042 問） | `GSM8K`（英語算数 1,319 問） | `MGSM-ja`（日本語算数 250 問） | `HumanEval`（Python 164 問） | `IFEval`（指示追従 541 問） |
|---|---:|---:|---:|---:|---:|---:|
| **本モデル（35B・重み単体）** | **72.58% / 74.47%** | **69.63% / 75.74%** | **96.59%** | **86.80%** | **92.07%** | **79.67%（431/541）** |
| [`Qwen4-28B-A3B-ja-clean`](https://huggingface.co/satost112/Qwen4-28B-A3B-ja-clean)（28B・192 専門家小型版） | 67.40% / 67.50% | 73.15% / 74.18% | 96.21% | 85.20% | 90.24% | 79.85%（432/541） |
| 元の [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) | 73.50% / 74.24% | 67.96% / 75.77% | 96.66% | 88.40% | 94.51% | 80.59%（436/541） |

※ `JMMLU`・`MMLU` の「素点」は `max_tokens=16` 上限で先頭 16 トークン以内に単独の `A`〜`D` が出なかった回答（35B 本モデル `MMLU` で 1,132 問・`JMMLU` で 191 問、28B 版 `MMLU` で 195 問・`JMMLU` で 11 問）を不正解とした値です。記号が抽出できた設問での正答率（「記号抽出分」）では、`JMMLU`・`MMLU` の両方とも 35B 本モデルが 28B 版を上回ります。

---

## 使い方

元の `Qwen/Qwen4-35B-A3B` と同じインターフェース（vLLM / Hugging Face Transformers）でそのまま動作します。

### vLLM での起動例（MTP 3 トークン投機的デコード有効）

```bash
vllm serve satost112/Qwen4-35B-A3B-ja-clean \
  --trust-remote-code \
  --language-model-only \
  --reasoning-parser qwen4 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3}' \
  --max-model-len 32768
```

### Transformers での推論例

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "satost112/Qwen4-35B-A3B-ja-clean"
tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    torch_dtype="auto",
    device_map="auto",
    trust_remote_code=True,
)

messages = [{"role": "user", "content": "社内文書を検索・要約するローカルLLM導入の要点を3つに整理してください。"}]
text = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True,
    enable_thinking=False,
)
inputs = tokenizer([text], return_tensors="pt").to(model.device)
outputs = model.generate(**inputs, max_new_tokens=512, temperature=0.7, top_p=0.8, top_k=20)
print(tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True))
```

---

## ライセンス・開発元

- **ライセンス**: Apache License 2.0（同梱の `LICENSE` および `NOTICE` をご確認ください）
- **ベースモデル**: Alibaba Qwen チーム [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B)
- **開発・公開**: [スキルブリッジ株式会社](https://skillbridge.co.jp/) — 企業のシステム開発・保守とローカルLLM／生成AI導入を月額65万円（税別）で引き受ける **[Aile AI 開発チーム](https://skillbridge.co.jp/ai-kaihatsu-teigaku/)** を提供しています。
