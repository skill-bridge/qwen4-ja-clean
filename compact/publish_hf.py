"""実測完了後にモデルカード（README.md）を生成し、Hugging Face へ
1) satost112/Qwen4-28B-A3B-ja-clean（BF16 safetensors + 推論時ガード同梱）
2) satost112/Qwen4-28B-A3B-ja-clean-GGUF（日本語 imatrix 較正済み単一ファイル IQ3_M / IQ4_XS / Q4_K_M）
を Apache-2.0（LICENSE・NOTICE 同梱）でアップロードする。

HF_TOKEN は標準入力から受け取り、ディスクやコマンドライン引数に残さない。
"""
import argparse
import os
import shutil
import sys
from pathlib import Path

from huggingface_hub import HfApi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bf16-dir", default="/home/ubuntu/models/Qwen4-28B-A3B-ja-clean")
    ap.add_argument("--gguf-dir", default="/home/ubuntu/models/Qwen4-28B-A3B-ja-clean-GGUF")
    ap.add_argument("--guard-dir", default="/home/ubuntu/work/qj/guard")
    ap.add_argument("--bf16-readme")
    ap.add_argument("--gguf-readme")
    ap.add_argument("--only", choices=["all", "bf16", "gguf"], default="all")
    ap.add_argument("--bf16-repo", default="satost112/Qwen4-28B-A3B-ja-clean")
    ap.add_argument("--gguf-repo", default="satost112/Qwen4-28B-A3B-ja-clean-GGUF")
    a = ap.parse_args()

    token = sys.stdin.read().strip()
    if not token:
        raise SystemExit("HF token expected on stdin")

    bf16_dir = Path(a.bf16_dir)
    gguf_dir = Path(a.gguf_dir)
    guard_src = Path(a.guard_dir)

    targets = []
    if a.only in ("all", "bf16"):
        # BF16 リポジトリに README.md とオプション用の軽量ガード一式を同梱
        shutil.copy2(a.bf16_readme, bf16_dir / "README.md")
        dst_guard = bf16_dir / "guard"
        dst_guard.mkdir(exist_ok=True)
        for fn in ["vllm_ja_guard.py", "hf_ja_guard.py", "build_guard_meta.py", "guard_meta.json"]:
            if (guard_src / fn).exists():
                shutil.copy2(guard_src / fn, dst_guard / fn)
        targets.append((a.bf16_repo, bf16_dir))
    if a.only in ("all", "gguf"):
        # GGUF リポジトリに README.md を配置
        shutil.copy2(a.gguf_readme, gguf_dir / "README.md")
        targets.append((a.gguf_repo, gguf_dir))

    # 必須ファイル検証（Apache-2.0 準拠）
    for _, d in targets:
        for req in ("LICENSE", "NOTICE", "README.md"):
            if not (d / req).is_file():
                raise SystemExit(f"Missing required attribution file {d / req}")

    os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
    api = HfApi(token=token)
    user = api.whoami().get("name")
    print(f"Authenticated to Hugging Face as: {user}", flush=True)

    for repo_id, folder in targets:
        print(f"Creating/verifying repo {repo_id}...", flush=True)
        api.create_repo(repo_id=repo_id, repo_type="model", private=False, exist_ok=True)
        print(f"Uploading {folder} -> {repo_id}...", flush=True)
        info = api.upload_folder(
            repo_id=repo_id,
            repo_type="model",
            folder_path=str(folder),
            commit_message=f"Upload {repo_id.split('/')[-1]} (Apache-2.0, LICENSE/NOTICE included)",
        )
        print(f"Finished uploading {repo_id}: {info}", flush=True)


if __name__ == "__main__":
    main()
