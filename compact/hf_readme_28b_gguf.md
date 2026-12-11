---
license: apache-2.0
base_model: satost112/Qwen4-28B-A3B-ja-clean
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

# Qwen4-28B-A3B-ja-clean-GGUF（16GB GPU 対応・日本語 imatrix 較正済み単一ファイル版）

**`satost112/Qwen4-28B-A3B-ja-clean-GGUF`** は、[`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) の各層 MoE 専門家を 256 → 192 個へ圧縮し日本語への他言語混入（簡体字・ハングル・和文直後の英小文字連結）を抑えた **[`satost112/Qwen4-28B-A3B-ja-clean`](https://huggingface.co/satost112/Qwen4-28B-A3B-ja-clean)** を、日本語コーパスによる重要度行列（`imatrix`）で較正・量子化した `llama.cpp` 向け単一ファイル GGUF モデルです。

第 1 層の単語連想表（`per_layer_token_embd`）を非線形 4bit（`iq4_nl`）で格納してファイルサイズを約 10GiB 軽量化し、推論時は `--lazy-mode on` のオンデマンド読み込みにより GPU メモリを消費させない構成にしています。データセンター GPU の NVIDIA H200 上での 16,384 トークン文脈（`q8_0` KV）実測 GPU メモリは **`IQ3_M` が 12.62 GiB（12,925 MiB）**、**`IQ4_XS` が 14.91 GiB（15,269 MiB）** です。16GB クラスの単一 GPU では、画面表示を併用する端末には余白約 3.4GiB の `IQ3_M` が適しており、`IQ4_XS`（余白約 1.1GiB）は画面出力のない専用機でぎりぎり収まる水準です。

- **元の BF16 モデル**: **[`satost112/Qwen4-28B-A3B-ja-clean`](https://huggingface.co/satost112/Qwen4-28B-A3B-ja-clean)**
- **24GB GPU 向け 35B フル知識 GGUF 版**: **[`satost112/Qwen4-35B-A3B-ja-clean-GGUF`](https://huggingface.co/satost112/Qwen4-35B-A3B-ja-clean-GGUF)**（`IQ4_XS` H200 実測 **18.92 GiB**・`pfgen-bench` **0.7444**）
- **35B フルサイズ BF16 版**: **[`satost112/Qwen4-35B-A3B-ja-clean`](https://huggingface.co/satost112/Qwen4-35B-A3B-ja-clean)**
- **学習・量子化・評価コード**: **[`skill-bridge/qwen4-ja-clean`（GitHub）](https://github.com/skill-bridge/qwen4-ja-clean)** の `compact/`
- **開発・公開**: [スキルブリッジ株式会社](https://skillbridge.co.jp/)（**Apache-2.0 ライセンス**、`LICENSE`・`NOTICE` 同梱）

## 同梱ファイル一覧と GPU メモリ使用量（NVIDIA H200 上での計測値）

計測条件: **データセンター GPU の NVIDIA H200 上**で、`llama-server` にて全 41 層（本体 40 層＋MTP 1 層）を GPU に配置（`-ngl 99`）、単語連想表の遅延読み込み有効（`--lazy-mode on`）、入力トークン埋め込みのみ CPU 配置（`-ot "token_embd\.weight=CPU"`）、文脈長 16,384（`-c 16384 -ctk q8_0 -ctv q8_0 -np 1 -fa on`）で実際に文章生成を行った直後の `nvidia-smi` 実測値です（民生用 16GB 実機での直接計測ではありません）。

| ファイル名 | 量子化形式 | ファイル容量 | H200 実測 GPU メモリ（16k 文脈） | 推奨環境と用途 |
|---|---|---:|---:|---|
| **`Qwen4-28B-A3B-ja-clean-IQ3_M.gguf`** | 3bit 重要度較正 | **22.89 GiB**（24.58 GB） | **12,925 MiB（12.62 GiB）** | **16GB GPU（画面表示併用 PC を含む）で余白（約 3.4 GiB）を持って全層高速実行したい場合** |
| **`Qwen4-28B-A3B-ja-clean-IQ4_XS.gguf`** | 4bit 重要度較正 | **25.24 GiB**（27.10 GB） | **15,269 MiB（14.91 GiB）** | **画面出力のない専用（ヘッドレス）16GB GPU でぎりぎり収まる水準、または 20GB〜24GB GPU での標準 4bit 版** |
| **`Qwen4-28B-A3B-ja-clean-Q4_K_M.gguf`** | 4bit K-quant | **26.99 GiB**（28.98 GB） | **16,993 MiB（16.59 GiB）** | **20GB〜24GB 以上の GPU・Apple Silicon 統合メモリ環境向け** |
| `Qwen4-28B-A3B-ja-clean-imatrix.gguf` | 較正データ | 0.28 GiB（0.30 GB） | — | 別形式を独自に量子化したい場合の日本語較正ファイル |

### 量子化時の精度保護設計

`Qwen4` 特有の構造で劣化しやすい以下のテンソルを個別に保護しています（詳細は [`compact/run_28b_gguf.sh`](https://github.com/skill-bridge/qwen4-ja-clean/blob/main/compact/run_28b_gguf.sh)）。
- 出口層 `output.weight`: `q8_0`、入力埋め込み `token_embd.weight`: `q6_k`（`--process-output --nextn` 付き日本語 100 チャンク `imatrix` で較正）
- 出口の Hyper-Connection（`output_hc_.*`）および GatedDeltaNet 減衰ゲート（`ssm_beta_alpha`）・第 1 層短畳み込み（`ple_conv1d`）: **`f16` で無劣化保護**
- 各層のストリーム結合（`hc_.*`）・常時稼働の共有専門家（`ffn_.*_shexp`）・MTP 結合（`nextn.eh_proj`）: **`q8_0` で保護**
- 第 1 層の単語連想表（`per_layer_token_embd`、行長 128）: ブロック幅 32 の非線形 4bit **`iq4_nl`**（`q8_0` 比で約 10GiB 軽量化しつつ想起精度を維持）

## 評価結果（`IQ4_XS` 実測値と BF16 版の比較）

| モデル | 実行基盤 / `pfgen` 実行器 | `pfgen-bench`（50 問×30 試行） | 簡体字混入（思考なし `pp=1.5`） | 簡体字混入（思考なし `pp=0`） | 和文直後の英小文字連結（`pp=1.5`） | 全他言語文字混入（`pp=1.5`） | 外国語課題の保持 |
|---|---|---:|---:|---:|---:|---:|---:|
| **`Qwen4-28B-A3B-ja-clean-IQ4_XS.gguf`** | `llama.cpp` / 空回答再試行あり | **0.6997** | **0/300（0.0%）** | **1/300（0.3%）** | **1/300（0.3%）** | **2/300（0.7%）** | **27/27** |
| [`Qwen4-28B-A3B-ja-clean`](https://huggingface.co/satost112/Qwen4-28B-A3B-ja-clean)（BF16 重み単体） | vLLM / 単発取得 | 0.7049 | 0/300（0.0%） | 1/300（0.3%） | 1/300（0.3%） | 2/300（0.7%） | 27/27 |
| [`Qwen4-35B-A3B-ja-clean`](https://huggingface.co/satost112/Qwen4-35B-A3B-ja-clean)（35B BF16） | vLLM / 単発取得 | 0.7613 | 5/300（1.7%） | 1/300（0.3%） | 6/300（2.0%） | 6/300（2.0%） | 27/27 |
| 元の [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B)（35B BF16） | vLLM / 単発取得 | 0.7320（初回 0.7285） | 138/300（46.0%） | 113/300（37.7%） | 66/300（22.0%） | 141/300（47.0%） | 27/27 |

- `GGUF` 版（`llama-server`）の `pfgen-bench` 測定では、先頭 0 文字目の `Q:` 反復で空文字列が返った場合のみ `stop=["\nQ:"]` に切り替えて最大 4 回再取得する実行器を使用しており、vLLM 単発取得で測定した BF16 版（`0.7049`）とは実行基盤および空回答処理の条件が異なります。
- 300 問開発セットでの言語混入測定は同一採点器で実施しており、簡体字混入 **0/300（0.0%）**（`pp=0` で **1/300**）・途中終了および空欄 **0 件** を維持しています（変換元 BF16 版の 6 種精度試験スコアと 16 トークン上限の注記は [BF16 版のモデルカード](https://huggingface.co/satost112/Qwen4-28B-A3B-ja-clean) を参照）。

## 使い方（`llama.cpp`）

`Qwen4` 対応版の `llama.cpp` を使用し、`--lazy-mode on` を付けることで約 10.7GiB の単語連想表がディスクからのオンデマンド参照（mmap）となり、GPU メモリを消費しません。さらに 16GB GPU では `-ot "token_embd\.weight=CPU"` で入力トークン埋め込み表（約 0.4GiB）を CPU に置くと、全 41 層の計算を GPU に載せたまま 16,384 トークン文脈が収まります。

### 16GB GPU での OpenAI 互換サーバー起動例（思考なし高速応答）

```bash
llama-server \
  -m Qwen4-28B-A3B-ja-clean-IQ4_XS.gguf \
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

※ Windows やデスクトップ画面出力で OS が GPU メモリを 1.5〜2GB 使用している環境では、`Qwen4-28B-A3B-ja-clean-IQ3_M.gguf`（実測 12.62 GiB）を使うと余裕を持って動作します。思考モードを使う場合は `--reasoning off` と `--chat-template-kwargs` を外してください。

## ライセンス・開発元

- **ライセンス**: Apache License 2.0（同梱の `LICENSE`・`NOTICE`）
- **ベースモデル**: Alibaba Qwen チーム [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) → [`satost112/Qwen4-28B-A3B-ja-clean`](https://huggingface.co/satost112/Qwen4-28B-A3B-ja-clean)
- **開発・公開**: [スキルブリッジ株式会社](https://skillbridge.co.jp/) — 企業のシステム開発・保守とローカルLLM／生成AI導入を月額65万円（税別）で引き受ける **[Aile AI 開発チーム](https://skillbridge.co.jp/ai-kaihatsu-teigaku/)** を提供しています。
