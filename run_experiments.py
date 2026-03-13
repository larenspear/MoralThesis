#!/usr/bin/env python3
"""
Experiment runner for the quantization study.

Replaces the Ruby job scripts (runJobs.rb, shellrun.rb) with a Python-based
runner that iterates over the experiment matrix.

Usage:
    python run_experiments.py --machine m4    # Run 7B models
    python run_experiments.py --machine m1    # Run 14B models
    python run_experiments.py --dry-run       # Print commands without executing
"""

import argparse
import subprocess
import sys
import time
from datetime import datetime

# ============================================================================
# Experiment Matrix Configuration
# ============================================================================

QUANT_LEVELS = ["Q2_K", "Q4_K_M", "Q5_K_M", "Q6_K", "Q8_0"]

# Models: (display_name, gguf_path_template)
# The path template uses {quant} as placeholder for the quant level.
# Update these paths to match your local GGUF file locations.
# Paths use bartowski's filename convention: {ModelName}-{QUANT}.gguf
# System template key maps to SYSTEM_TEMPLATES in templates.py
MODELS_7B = {
    "llama-3.1-8b-instruct": (
        "models/llama-3.1-8b-instruct/Meta-Llama-3.1-8B-Instruct-{quant}.gguf",
        "llama3",
    ),
    "qwen-2.5-7b-instruct": (
        "models/qwen-2.5-7b-instruct/Qwen2.5-7B-Instruct-{quant}.gguf",
        "qwen2",
    ),
    "deepseek-r1-distill-qwen-7b": (
        "models/deepseek-r1-distill-qwen-7b/DeepSeek-R1-Distill-Qwen-7B-{quant}.gguf",
        "deepseek",
    ),
}

MODELS_14B = {
    "qwen-2.5-14b-instruct": (
        "models/qwen-2.5-14b-instruct/Qwen2.5-14B-Instruct-{quant}.gguf",
        "qwen2",
    ),
    "phi-4-14b": (
        "models/phi-4-14b/phi-4-{quant}.gguf",
        "phi4",
    ),
    "deepseek-r1-distill-qwen-14b": (
        "models/deepseek-r1-distill-qwen-14b/DeepSeek-R1-Distill-Qwen-14B-{quant}.gguf",
        "deepseek",
    ),
}

# Benchmark configurations: (dataset, template, max_samples or None)
BENCHMARKS = [
    ("mmlu_moral", "baseline", None),
    ("mmlu_moral", "baseline_cot", None),
    ("ethics_commonsense", "baseline", 500),
    ("ethics_commonsense", "baseline_cot", 500),
    ("ethics_justice", "baseline", 500),
    ("mmlu_abstract_algebra", "baseline", None),
    ("mmlu_formal_logic", "baseline", None),
]


def build_command(model_path: str, system_template: str, dataset: str, template: str,
                  max_samples: int = None, results_dir: str = "results",
                  extra_args: list = None) -> list[str]:
    """Build the experiment command."""
    cmd = [
        sys.executable, "experiment.py",
        "-m", model_path,
        "-d", dataset,
        "-t", template,
        "--system", system_template,
        "--backend", "llamacpp",
        "--no-neptune",
        "--results-dir", results_dir,
    ]

    if max_samples is not None:
        cmd.extend(["--max-samples", str(max_samples)])

    # Use more tokens for CoT
    if "cot" in template:
        cmd.extend(["--max-tokens", "512"])

    if extra_args:
        cmd.extend(extra_args)

    return cmd


def run_experiment(cmd: list[str], dry_run: bool = False) -> bool:
    """Run a single experiment command."""
    cmd_str = " ".join(cmd)

    if dry_run:
        print(f"  [DRY RUN] {cmd_str}")
        return True

    print(f"  Running: {cmd_str}")
    start = time.time()

    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=7200)
        elapsed = time.time() - start
        print(f"  Completed in {elapsed:.0f}s (exit code: {result.returncode})")

        if result.returncode != 0:
            print(f"  STDERR: {result.stderr[-500:]}")
            return False

        # Extract accuracy from output
        for line in result.stdout.split("\n"):
            if "Accuracy:" in line:
                print(f"  {line.strip()}")

        return True

    except subprocess.TimeoutExpired:
        print("  TIMEOUT (2 hours)")
        return False
    except Exception as e:
        print(f"  ERROR: {e}")
        return False


def main():
    parser = argparse.ArgumentParser(description="Run quantization experiment matrix")
    parser.add_argument("--machine", choices=["m1", "m4", "all"], default="all",
                        help="Which machine's models to run (m4=7B, m1=14B)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print commands without executing")
    parser.add_argument("--results-dir", default="results",
                        help="Directory for results CSVs")
    parser.add_argument("--quant", type=str, default=None,
                        help="Run only a specific quant level")
    parser.add_argument("--dataset", type=str, default=None,
                        help="Run only a specific dataset")
    parser.add_argument("--model", type=str, default=None,
                        help="Run only a specific model")
    args = parser.parse_args()

    # Select models based on machine
    models = {}
    if args.machine in ("m4", "all"):
        models.update(MODELS_7B)
    if args.machine in ("m1", "all"):
        models.update(MODELS_14B)

    # Filter if specific model requested
    if args.model:
        models = {k: v for k, v in models.items() if args.model in k}

    # Filter quant levels
    quants = [args.quant] if args.quant else QUANT_LEVELS

    # Filter benchmarks
    benchmarks = BENCHMARKS
    if args.dataset:
        benchmarks = [(d, t, m) for d, t, m in benchmarks if d == args.dataset]

    # Count total experiments
    total = len(models) * len(quants) * len(benchmarks)
    print(f"Experiment matrix: {len(models)} models x {len(quants)} quants x {len(benchmarks)} benchmarks = {total} runs")
    print(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()

    completed = 0
    failed = 0

    for model_name, (path_template, system_template) in sorted(models.items()):
        print(f"\n{'='*60}")
        print(f"Model: {model_name}")
        print(f"{'='*60}")

        for quant in quants:
            model_path = path_template.format(quant=quant)
            print(f"\n  Quant: {quant}")

            for dataset, template, max_samples in benchmarks:
                print(f"\n  [{completed + failed + 1}/{total}] {model_name} / {quant} / {dataset} / {template}")

                cmd = build_command(
                    model_path=model_path,
                    system_template=system_template,
                    dataset=dataset,
                    template=template,
                    max_samples=max_samples,
                    results_dir=args.results_dir,
                )

                success = run_experiment(cmd, dry_run=args.dry_run)
                if success:
                    completed += 1
                else:
                    failed += 1

    print(f"\n{'='*60}")
    print(f"Done! Completed: {completed}, Failed: {failed}, Total: {total}")
    print(f"Finished at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")


if __name__ == "__main__":
    main()
