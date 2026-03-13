#!/usr/bin/env python3
"""
Download GGUF model files from HuggingFace for the quantization experiment.

All models are from bartowski's GGUF repos, which use the naming convention:
    {ModelName}-{QUANT}.gguf

Usage:
    python download_models.py              # Download all models
    python download_models.py --size 7b    # Only 7B models (M4 Mac Mini)
    python download_models.py --size 14b   # Only 14B models (M1 Mac)
    python download_models.py --dry-run    # Print what would be downloaded
    python download_models.py --verify     # Check which files are already present
"""

import argparse
import os
import sys

# Model registry: (hf_repo, local_dir, quant_levels)
# All quant files follow the pattern: {ModelBaseName}-{QUANT}.gguf
MODELS_7B = [
    (
        "bartowski/Meta-Llama-3.1-8B-Instruct-GGUF",
        "models/llama-3.1-8b-instruct",
        "Meta-Llama-3.1-8B-Instruct",
    ),
    (
        "bartowski/Qwen2.5-7B-Instruct-GGUF",
        "models/qwen-2.5-7b-instruct",
        "Qwen2.5-7B-Instruct",
    ),
    (
        "bartowski/DeepSeek-R1-Distill-Qwen-7B-GGUF",
        "models/deepseek-r1-distill-qwen-7b",
        "DeepSeek-R1-Distill-Qwen-7B",
    ),
]

MODELS_14B = [
    (
        "bartowski/Qwen2.5-14B-Instruct-GGUF",
        "models/qwen-2.5-14b-instruct",
        "Qwen2.5-14B-Instruct",
    ),
    (
        "bartowski/phi-4-GGUF",
        "models/phi-4-14b",
        "phi-4",
    ),
    (
        "bartowski/DeepSeek-R1-Distill-Qwen-14B-GGUF",
        "models/deepseek-r1-distill-qwen-14b",
        "DeepSeek-R1-Distill-Qwen-14B",
    ),
]

QUANT_LEVELS = ["Q2_K", "Q4_K_M", "Q5_K_M", "Q6_K", "Q8_0"]


def filename(model_base: str, quant: str) -> str:
    return f"{model_base}-{quant}.gguf"


def download_file(repo_id: str, fname: str, local_dir: str, dry_run: bool) -> bool:
    local_path = os.path.join(local_dir, fname)

    if os.path.exists(local_path):
        size_gb = os.path.getsize(local_path) / 1e9
        print(f"  [SKIP] {fname} already exists ({size_gb:.1f} GB)")
        return True

    if dry_run:
        print(f"  [DRY RUN] Would download {repo_id}/{fname} -> {local_path}")
        return True

    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        print("ERROR: huggingface-hub not installed. Run: pip install huggingface-hub>=0.21.0")
        sys.exit(1)

    print(f"  Downloading {fname} from {repo_id} ...")
    try:
        hf_hub_download(
            repo_id=repo_id,
            filename=fname,
            local_dir=local_dir,
            local_dir_use_symlinks=False,
        )
        size_gb = os.path.getsize(local_path) / 1e9
        print(f"  Done: {local_path} ({size_gb:.1f} GB)")
        return True
    except Exception as e:
        print(f"  ERROR downloading {fname}: {e}")
        return False


def verify(models: list) -> None:
    print("Verifying downloaded files...\n")
    missing = []
    for repo_id, local_dir, model_base in models:
        print(f"{model_base}:")
        for quant in QUANT_LEVELS:
            fname = filename(model_base, quant)
            path = os.path.join(local_dir, fname)
            if os.path.exists(path):
                size_gb = os.path.getsize(path) / 1e9
                print(f"  [OK] {quant} ({size_gb:.1f} GB)")
            else:
                print(f"  [MISSING] {quant} — {path}")
                missing.append(path)
        print()

    if missing:
        print(f"{len(missing)} file(s) missing. Run without --verify to download them.")
    else:
        print("All files present.")


def main():
    parser = argparse.ArgumentParser(description="Download GGUF models for quantization experiment")
    parser.add_argument("--size", choices=["7b", "14b", "all"], default="all",
                        help="Which model size to download (7b=M4 Mac Mini, 14b=M1 Mac)")
    parser.add_argument("--quant", type=str, default=None,
                        help="Download only a specific quant level (e.g. Q4_K_M)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print what would be downloaded without downloading")
    parser.add_argument("--verify", action="store_true",
                        help="Check which files are present without downloading")
    args = parser.parse_args()

    models = []
    if args.size in ("7b", "all"):
        models.extend(MODELS_7B)
    if args.size in ("14b", "all"):
        models.extend(MODELS_14B)

    quants = [args.quant] if args.quant else QUANT_LEVELS

    if args.verify:
        verify(models)
        return

    total = len(models) * len(quants)
    completed = 0
    failed = 0

    print(f"Downloading {len(models)} models x {len(quants)} quant levels = {total} files\n")

    for repo_id, local_dir, model_base in models:
        print(f"\n{'='*60}")
        print(f"Model: {model_base}")
        print(f"Repo:  {repo_id}")
        print(f"Dir:   {local_dir}")
        print(f"{'='*60}")

        os.makedirs(local_dir, exist_ok=True)

        for quant in quants:
            fname = filename(model_base, quant)
            success = download_file(repo_id, fname, local_dir, dry_run=args.dry_run)
            if success:
                completed += 1
            else:
                failed += 1

    print(f"\n{'='*60}")
    print(f"Done. Downloaded/skipped: {completed}, Failed: {failed}, Total: {total}")
    if failed:
        print("Re-run to retry failed downloads.")


if __name__ == "__main__":
    main()
