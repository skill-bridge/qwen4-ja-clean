---
license: apache-2.0
base_model: satost112/Qwen4-35B-A3B-ja-clean
language:
  - ja
  - en
pipeline_tag: text-generation
library_name: gguf
tags:
  - qwen4
  - gguf
  - llama.cpp
  - imatrix
  - japanese
  - moe
  - language-mixing
---

# Qwen4-35B-A3B-ja-clean-GGUF（24GB 単一 GPU 全層常駐・日本語 imatrix 較正済み 35B フル知識版）

**`satost112/Qwen4-35B-A3B-ja-clean-GGUF`** は、[`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) の全 256 専門家の知識を無削減のまま保持し、日本語回答への中国語（簡体字）・ハングル・英単語断片の混入を抑えて日本語生成性能を高めた **[`satost112/Qwen4-35B-A3B-ja-clean`](https://huggingface.co/satost112/Qwen4-35B-A3B-ja-clean)**（`pfgen-bench` **0.7613**）を、日本語重要度行列（`imatrix`）で較正・量子化した `llama.cpp` 向け単一ファイル GGUF モデルです。

第 1 層の約 41GB 単語連想表（`per_layer_token_embd`）を非線形 4bit（`iq4_nl`）で格納してファイル容量を約 10GiB 軽量化し、推論時は `--lazy-mode on` のオンデマンド読み込み（mmap）により GPU メモリを一切消費させない構成にしています。これにより NVIDIA H200 上での 16,384 トークン文脈実測 GPU メモリは **`IQ3_M` が 15.91 GiB（16,287 MiB）**・**`IQ4_XS` が 18.92 GiB（19,369 MiB）**・**`Q4_K_M` が 21.16 GiB（21,663 MiB）** となり、**3 種すべてが 24GB 単一 GPU クラスや 32GB 以上の統合メモリ環境に全 41 層常駐で収まります**。

- **16GB GPU 環境で動かしたい場合**: 本リポジトリの `IQ3_M` は H200 実測で `16,287 MiB` と 16GB（`16,384 MiB`）に対する余白が 100 MiB 未満のため、16GB 実機では 16k 文脈が収まらない見込みが高いです。16GB クラスでは専門家を 192 個へ絞った小型版 **[`satost112/Qwen4-28B-A3B-ja-clean-GGUF`](https://huggingface.co/satost112/Qwen4-28B-A3B-ja-clean-GGUF)**（H200 実測: 画面併用機向け `IQ3_M` **12.62 GiB** / 画面出力なしの専用機でぎりぎり収まる `IQ4_XS` **14.91 GiB**）をご利用ください。
- **元の 35B BF16 モデル**: **[`satost112/Qwen4-35B-A3B-ja-clean`](https://huggingface.co/satost112/Qwen4-35B-A3B-ja-clean)**
- **学習・量子化・評価コード・技術詳細レポート**: **[`skill-bridge/qwen4-ja-clean`（GitHub）](https://github.com/skill-bridge/qwen4-ja-clean)**（[`compact/technical-report.md`](https://github.com/skill-bridge/qwen4-ja-clean/blob/main/compact/technical-report.md)）
- **開発・公開**: [スキルブリッジ株式会社](https://skillbridge.co.jp/)（**Apache-2.0 ライセンス**、`LICENSE`・`NOTICE` 同梱）

## 同梱ファイル一覧と GPU メモリ使用量（NVIDIA H200 上での計測値）

計測条件: **データセンター GPU の NVIDIA H200 上**で、`llama-server` にて全 41 層（本体 40 層＋MTP 1 層）を GPU に配置（`-ngl 99`）、単語連想表の遅延読み込み有効（`--lazy-mode on`）、入力トークン埋め込みのみ CPU 配置（`-ot "token_embd\.weight=CPU"`）、文脈長 16,384（`-c 16384 -ctk q8_0 -ctv q8_0 -np 1 -fa on`）で実際に文章生成を行った直後の `nvidia-smi` 実測値です（民生用 24GB / 16GB 実機での直接計測ではありません）。

| ファイル名 | 量子化形式 | ファイル容量 | H200 実測 GPU メモリ（16k 文脈） | 推奨環境と用途 |
|---|---|---:|---:|---|
| **`Qwen4-35B-A3B-ja-clean-IQ3_M.gguf`** | 3bit 重要度較正 | **26.26 GiB**（28.20 GB） | **16,287 MiB（15.91 GiB）** | **20GB〜24GB GPU で長文脈や画面表示の余白を広く取りたい場合（16GB 実機では余白不足のため 28B GGUF 版を推奨）** |
| **`Qwen4-35B-A3B-ja-clean-IQ4_XS.gguf`** | 4bit 重要度較正 | **29.35 GiB**（31.51 GB） | **19,369 MiB（18.92 GiB）** | **24GB GPU 1 枚（余白約 5.1 GiB）での標準推奨版（`pfgen-bench` 0.7444・簡体字混入 0.7%）** |
| **`Qwen4-35B-A3B-ja-clean-Q4_K_M.gguf`** | 4bit K-quant | **31.68 GiB**（34.01 GB） | **21,663 MiB（21.16 GiB）** | **24GB GPU（画面表示なしの専用機）および 32GB 以上の Apple Silicon / ワークステーション向け高ビット幅版** |
| `Qwen4-35B-A3B-ja-clean-imatrix.gguf` | 較正データ | 0.37 GiB（0.40 GB） | — | 別形式を独自に量子化したい場合の日本語較正ファイル |

### 量子化時の精度保護設計

`Qwen4` 特有の構造で劣化しやすい以下のテンソルを個別に保護しています（詳細は [`compact/run_35b_refine.sh`](https://github.com/skill-bridge/qwen4-ja-clean/blob/main/compact/run_35b_refine.sh)・[`compact/run_28b_gguf.sh`](https://github.com/skill-bridge/qwen4-ja-clean/blob/main/compact/run_28b_gguf.sh)）。
- 出口層 `output.weight`: `q8_0`、入力埋め込み `token_embd.weight`: `q6_k`（`--process-output --nextn` 付き日本語 100 チャンク `imatrix` で較正）
- 出口の Hyper-Connection（`output_hc_.*`）および GatedDeltaNet 減衰ゲート（`ssm_beta_alpha`）・第 1 層短畳み込み（`ple_conv1d`）: **`f16` で無劣化保護**
- 各層のストリーム結合（`hc_.*`）・常時稼働の共有専門家（`ffn_.*_shexp`）・MTP 結合（`nextn.eh_proj`）: **`q8_0` で保護**
- 第 1 層の単語連想表（`per_layer_token_embd`、行長 128）: ブロック幅 32 の非線形 4bit **`iq4_nl`**（`q8_0` 比で約 10GiB 軽量化しつつ想起精度を維持）

## 評価結果（`IQ4_XS` 実測値と BF16 版の比較）

| モデル | 実行基盤 / `pfgen` 実行器 | `pfgen-bench`（50 問×30 試行） | 簡体字混入（思考なし `pp=1.5`） | 簡体字混入（思考なし `pp=0`） | 和文直後の英小文字連結（`pp=1.5`） | 全他言語文字混入（`pp=1.5`） | 外国語課題の保持 |
|---|---|---:|---:|---:|---:|---:|---:|
| **`Qwen4-35B-A3B-ja-clean-IQ4_XS.gguf`（4bit・H200 実測 18.92GiB VRAM）** | `llama.cpp` / 空回答再試行あり | **0.7444** | **2/300（0.7%）** | **2/300（0.7%）** | **4/300（1.3%）** | **5/300（1.7%）** | **27/27** |
| [`Qwen4-35B-A3B-ja-clean`](https://huggingface.co/satost112/Qwen4-35B-A3B-ja-clean)（35B BF16 重み単体） | vLLM / 単発取得 | 0.7613 | 5/300（1.7%） | 1/300（0.3%） | 6/300（2.0%） | 6/300（2.0%） | 27/27 |
| [`Qwen4-28B-A3B-ja-clean-IQ4_XS.gguf`](https://huggingface.co/satost112/Qwen4-28B-A3B-ja-clean-GGUF)（28B 4bit・H200 実測 14.91GiB VRAM） | `llama.cpp` / 空回答再試行あり | 0.6997 | 0/300（0.0%） | 1/300（0.3%） | 1/300（0.3%） | 2/300（0.7%） | 27/27 |
| 元の [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B)（35B BF16 無圧縮） | vLLM / 単発取得 | 0.7320（初回 0.7285） | 138/300（46.0%） | 113/300（37.7%） | 66/300（22.0%） | 141/300（47.0%） | 27/27 |

- `GGUF` 版（`llama-server`）の `pfgen-bench` は、先頭 0 文字目の `Q:` 反復で空文字列が返った場合のみ `stop=["\nQ:"]` で最大 4 回再取得する実行器で測定しています。vLLM 単発取得で測定した BF16 版（35B `0.7613`、元モデル 12/9 再測定 `0.7320`・12/6-7 測定 `0.7285`）とは実行基盤および空回答処理の条件が異なるため参考比較となります。
- 300 問開発セットでの言語混入測定は同一採点器で実施しており、日本語 300 問での簡体字混入率は **0.7%（2/300）**、途中終了・空欄・反復は **0 件**、外国語出力課題の保持は **27/27** です。

## 使い方（`llama.cpp`）

`Qwen4` 対応版の `llama.cpp` を使用し、`--lazy-mode on` を付けることで約 10.7GiB の単語連想表がディスクからのオンデマンド参照（mmap）となり、GPU メモリを消費しません。

### 24GB 単一 GPU での OpenAI 互換サーバー起動例（思考なし高速応答）

```bash
llama-server \
  -m Qwen4-35B-A3B-ja-clean-IQ4_XS.gguf \
  --port 8000 \
  --lazy-mode on \
  -ot "token_embd\.weight=CPU" \
  -ngl 99 \
  -c 16384 \
  -ctk q8_0 -ctv q8_0 \
  -np 1 \
  -fa on \
  --reasoning off \
  --chat-template-kwargs '{"enable_thinking":false,"reasoning_effort":"off"}'
```

※ 16GB GPU で動かす場合は、192 専門家小型版の **[`satost112/Qwen4-28B-A3B-ja-clean-GGUF`](https://huggingface.co/satost112/Qwen4-28B-A3B-ja-clean-GGUF)**（画面表示を併用する Windows / Linux PC では `IQ3_M`［H200 実測 12.62 GiB］、画面出力のない専用機ではぎりぎり収まる `IQ4_XS`［同 14.91 GiB］）を使用してください。思考モードを使う場合は `--reasoning off` と `--chat-template-kwargs` を外してください。

## ライセンス・開発元

- **ライセンス**: Apache License 2.0（同梱の `LICENSE`・`NOTICE`）
- **ベースモデル**: Alibaba Qwen チーム [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) → [`satost112/Qwen4-35B-A3B-ja-clean`](https://huggingface.co/satost112/Qwen4-35B-A3B-ja-clean)
- **開発・公開**: [スキルブリッジ株式会社](https://skillbridge.co.jp/) — 企業のシステム開発・保守とローカルLLM／生成AI導入を月額65万円（税別）で引き受ける **[Aile AI 開発チーム](https://skillbridge.co.jp/ai-kaihatsu-teigaku/)** を提供しています。
