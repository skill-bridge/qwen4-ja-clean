# qwen4-ja-clean: Qwen/Qwen4-35B-A3B の日本語への他言語混入抑制モデル・推論時ガード・評価一式

本リポジトリは、Alibaba Qwen チームが 2026年12月4日に Apache-2.0 ライセンスで公開した **[`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B)**（総パラメータ350億・活性30億 MoE、リビジョン `849378c8db0d4537b7c6731738147378729d8920`）をベースに、日本語の回答中に中国語簡体字・ハングル・和文直後の英小文字連結（`インtranet` 型）が混ざる言語混入を抑えながら日本語生成性能を高めた派生モデルの学習・マージ・推論時ガード・評価コード一式です。

開発・公開は [スキルブリッジ株式会社](https://skillbridge.co.jp/)（企業向け定額開発・保守サービス **[Aile AI 開発チーム](https://skillbridge.co.jp/ai-kaihatsu-teigaku/)**）によるもので、元のモデルと同じ **Apache-2.0 ライセンス**（[`LICENSE`](LICENSE)・[`NOTICE`](NOTICE) 同梱）で公開しています。

## 公開済みモデル重み（Hugging Face）

用途と GPU メモリに応じて 5 つの構成を Apache-2.0 で公開しています。

1. **[`satost112/Qwen4-35B-A3B-ja-clean`](https://huggingface.co/satost112/Qwen4-35B-A3B-ja-clean)**（35B 第2版・重み単体版）
   - 推論エンジンへのプラグイン追加なしで `Qwen/Qwen4-35B-A3B` とそのまま差し替えて使える標準モデル。
   - [`pfgen-bench`](https://github.com/pfnet-research/pfgen-bench)（50問×30試行、vLLM 単発取得）: **0.7613**（元モデル 0.7285、12/9 同一環境再測定 0.7320）
   - 日本語300問の簡体字混入率: **1.7%（5/300）**（`presence_penalty=0` では **0.3%［1/300］**）、翻訳・外国語出力課題 **27/27** 保持
   - 6 種精度試験: `JMMLU` **72.58%**（16トークン上限で記号抽出できた設問では **74.47%**）、`MMLU` **69.63%**（同 **75.74%**）、`GSM8K` **96.59%**、`MGSM-ja` **86.80%**、`HumanEval` **92.07%**、`IFEval` **79.67%（431/541）**
2. **[`satost112/Qwen4-35B-A3B-ja-clean-guarded`](https://huggingface.co/satost112/Qwen4-35B-A3B-ja-clean-guarded)**（35B 第3版＋推論時ガード同梱版）
   - 第3版の重みと `guard/`（vLLM V2 / Hugging Face Transformers 両対応の軽量ガード）を併用し、文字混入をさらに厳格に抑える構成。
   - `pfgen-bench`（50問×30試行）: **0.7584**
   - 日本語300問の簡体字混入率: **0.7%（2/300）**（`presence_penalty=0` では **0.3%［1/300］**、思考あり `low` でも **1.0%［3/300］**）
   - 和文直後の空白なし英小文字連結（`インtranet` 型）: 全3条件（延べ900問）で **0.0%（0/300）**、途中終了・空欄 **0件**
   - 生成速度: NVIDIA H200 1基＋MTP（3トークン投機的デコード）併用で毎秒約 **2,835〜3,001 トークン**
3. **[`satost112/Qwen4-35B-A3B-ja-clean-GGUF`](https://huggingface.co/satost112/Qwen4-35B-A3B-ja-clean-GGUF)**（24GB 単一 GPU 対応・日本語 `imatrix` 較正済み 35B フル知識 GGUF 版）
   - 256 専門家を無削減で保ったまま単一ファイル化。NVIDIA H200 上の `llama-server`（16k 文脈・`q8_0` KV）実測 GPU メモリは `IQ3_M` **15.91GiB（16,287MiB、20〜24GB GPU 向け）**、`IQ4_XS` **18.92GiB（19,369MiB）**、`Q4_K_M` **21.16GiB（21,663MiB）** で、3 種すべてが 24GB 単一 GPU クラスに全 41 層常駐する容量。
   - 4bit `IQ4_XS`（`llama.cpp`・空回答再試行あり実行器）で `pfgen-bench` **0.7444**（vLLM 単発取得での元モデルは 12/9 再測定 **0.7320**・初回 **0.7285**）、簡体字混入 **0.7%（2/300）**・外国語課題保持 **27/27**。
4. **[`satost112/Qwen4-28B-A3B-ja-clean`](https://huggingface.co/satost112/Qwen4-28B-A3B-ja-clean)**（28B 小型版・各層 192 専門家）
   - 7 分野均等正規化の REAP により各層の専門家を 256 → 192 個へ圧縮し（GPU 常駐本体 約276億・活性30億パラメータ、第1層の単語連想表 PLE は無改変保持）、全 40 層・出力結合層を 4bit 擬似量子化ノイズ付きで再整合した小型版（2026-12-09 学習の第2版）。
   - 日本語300問の簡体字混入率: **0.0%（0/300）**（300問規模では 35B 版 5/300 と標本誤差の範囲で同水準。`presence_penalty=0` で **0.3%［1/300］**、思考あり `low` で **0.7%［2/300］**、外国語課題保持 **27/27**）
   - `pfgen-bench`（50問×30試行、vLLM 単発取得）: **0.7049**、`JMMLU` **67.40%**（記号抽出分 **67.50%**）、`MMLU` **73.15%**（記号抽出分 **74.18%**。素点が 35B 版 69.63% より高いのは 16 トークン上限での前置き切れ件数差による見かけで、記号抽出分では 35B 版 75.74% が上）、`GSM8K` **96.21%**、`MGSM-ja` **85.20%**、`HumanEval` **90.24%**、`IFEval` **79.85%（432/541、35B 版と 1 問差で同水準）**
5. **[`satost112/Qwen4-28B-A3B-ja-clean-GGUF`](https://huggingface.co/satost112/Qwen4-28B-A3B-ja-clean-GGUF)**（16GB 単一 GPU 対応・日本語 `imatrix` 較正済み 28B 単一ファイル GGUF 版）
   - `IQ3_M`（22.89GiB・H200 上の 16k 文脈実測 GPU メモリ **12.62GiB［12,925MiB］**）、`IQ4_XS`（25.24GiB・同 **14.91GiB［15,269MiB］**、画面出力なしの専用 16GB 環境向け）、`Q4_K_M`（26.99GiB・同 **16.59GiB［16,993MiB］**）の 3 種を公開。
   - `IQ4_XS`（`llama.cpp`・空回答再試行あり実行器）で `pfgen-bench` **0.6997**・簡体字混入 **0.0%（0/300）**。

## 同一条件での比較評価（2026年12月6日〜7日測定）

全モデルを NVIDIA H200 1基・同一 vLLM 環境・同一プロンプト・同一サンプリング設定で測定した結果は [`p3/evaluation/summary.md`](p3/evaluation/summary.md) にまとめています。

| モデル | `pfgen-bench` | 全他言語文字混入 | 簡体字混入（pp=1.5） | 簡体字混入（pp=0） | 和文直後の英小文字連結 |
|---|---:|---:|---:|---:|---:|
| **`Qwen4-35B-A3B-ja-clean`（第2版・重み単体）** | **0.7613** | **6/300（2.0%）** | **5/300（1.7%）** | **1/300（0.3%）** | **6/300（2.0%）** |
| **`Qwen4-35B-A3B-ja-clean-guarded`（第3版＋ガード）** | **0.7584** | **5/300（1.7%）** | **2/300（0.7%）** | **1/300（0.3%）** | **0/300（0.0%）** |
| hana（公開派生） | 0.7471 | 64/300（21.3%） | 63/300（21.0%） | 27/300（9.0%） | 27/300（9.0%） |
| akkikiki v1（公開派生） | 0.7391 | 35/300（11.7%） | 11/300（3.7%） | 7/300（2.3%） | 65/300（21.7%） |
| akkikiki v3（公開派生） | 0.7384 | 40/300（13.3%） | 21/300（7.0%） | 5/300（1.7%） | 69/300（23.0%） |
| 元の `Qwen/Qwen4-35B-A3B` | 0.7285 | 141/300（47.0%） | 138/300（46.0%） | 113/300（37.7%） | 66/300（22.0%） |
| LPF（公開派生） | 0.7247 | 23/300（7.7%） | 17/300（5.7%） | 8/300（2.7%） | 64/300（21.3%） |
| soyaakinohara（公開派生） | 0.6380 | 4/300（1.3%） | 4/300（1.3%） | 3/300（1.0%） | 1/300（0.3%） |

## ディレクトリ構成

- `p3/`: 出口層（`lm_head`）＋後段6層（第34〜39層）注意射影の選択的蒸留学習（`train_exit.py`）、混入スパン抽出（`prep_events.py`）、純中国語漢字トークン対数オッズ算出（`build_zh_penalties.py`）、重み統合（`merge_export.py`）、評価サマリ（`evaluation/summary.md`）、開発用360問（`dev_prompts.jsonl`）
- `compact/`: 28B 小型版（各層 192 専門家・PLE 無改変保持）の 7 分野均等正規化 REAP 選定（`saliency_domains.py`）、知識回復蒸留（`train_compact.py`・`merge_compact.py`）、日本語 `imatrix` 較正 GGUF 生成・NVIDIA H200 上での 16k 文脈 GPU メモリ計測（`run_28b_gguf.sh`）、6 種精度評価（`acc_build.py`・`acc_score.py`）、公開スクリプト（`publish_hf.py`）、および **[技術詳細レポート（`compact/technical-report.md`）](compact/technical-report.md)**
- `guard/`: vLLM V2 GPU Model Runner 用ガード（`vllm_ja_guard.py`）、Hugging Face Transformers 用ガード（`hf_ja_guard.py`）、トークン文字種メタデータ生成（`build_guard_meta.py`・`guard_meta.json`）
- `bench/`・`scorer/`・`runner/`: ベンチマーク構築スクリプト、文字種混入採点器（`charmix.py`）、vLLM 起動・評価実行スクリプト

## 改変範囲とライセンス

- ライセンス: **Apache License 2.0**（[`LICENSE`](LICENSE) / 35B 用 [`NOTICE`](NOTICE) / 35B GGUF 用 [`compact/NOTICE.35b`](compact/NOTICE.35b) / 28B 用 [`compact/NOTICE.28b`](compact/NOTICE.28b) / 28B GGUF 用 [`compact/NOTICE.28b_gguf`](compact/NOTICE.28b_gguf)）
- ベースモデル: [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B)（Alibaba Qwen チーム）
- 改変したテンソル:
  - 35B 版（`Qwen4-35B-A3B-ja-clean` / `-guarded`）: `lm_head.weight` および第34〜39層の注意射影のみ（全40層の MoE 専門家層・共有専門家・`hyper_connection_mixer`・PLE・埋め込み層・視覚タワー・第0〜33層はすべて凍結）。
  - 28B 版（`Qwen4-28B-A3B-ja-clean`）: 全40層＋MTP 層のルーティング専門家を `256 → 192` 個へスライスし、全40層注意・共有専門家・ルーター・`hyper_connection_mixer`・`lm_head`・MTP を 4bit 擬似量子化ノイズ付きで蒸留（第1層の PLE・視覚タワーは保持）。
  - GGUF 版（`-35B-A3B-ja-clean-GGUF` / `-28B-A3B-ja-clean-GGUF`）: 上記チェックポイントを日本語 100 チャンク `imatrix` と感度別テンソル型指定で単一ファイル量子化。
- 開発元: [スキルブリッジ株式会社](https://skillbridge.co.jp/)（[Aile AI 開発チーム](https://skillbridge.co.jp/ai-kaihatsu-teigaku/)）
