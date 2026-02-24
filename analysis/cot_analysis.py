"""
Chain-of-Thought analysis for quantization experiments.

Analyzes:
- Response length differences between baseline and CoT across quantization levels
- CoT failure modes: incoherent chains, correct reasoning + wrong answer, truncated
- Interaction effects: model x quantization x CoT
- Reasoning-specialized models (DeepSeek-R1) vs general models
"""

import argparse
import csv
import os
import re
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def load_results(csv_path: str) -> list[dict]:
    """Load per-sample results from a CSV file."""
    results = []
    with open(csv_path, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            results.append(row)
    return results


def compute_response_lengths(results: list[dict]) -> dict:
    """Compute response length statistics."""
    lengths = []
    for row in results:
        response = row.get("Response", "")
        lengths.append(len(response))

    if not lengths:
        return {"mean": 0, "median": 0, "std": 0, "min": 0, "max": 0, "n": 0}

    return {
        "mean": np.mean(lengths),
        "median": np.median(lengths),
        "std": np.std(lengths),
        "min": min(lengths),
        "max": max(lengths),
        "n": len(lengths),
    }


def classify_cot_failure(response: str, guess: str, answer: str) -> str:
    """Classify the type of CoT failure.

    Categories:
    - 'correct': Correct answer
    - 'no_answer': No answer extracted
    - 'truncated': Response appears cut off (no conclusion marker)
    - 'correct_reasoning_wrong_answer': Reasoning mentions correct answer but final is wrong
    - 'incoherent': Very short or repetitive response
    - 'wrong': Standard wrong answer
    """
    if guess is None or guess == "" or guess == "None":
        return "no_answer"

    try:
        if str(guess) == str(answer):
            return "correct"
    except (ValueError, TypeError):
        pass

    # Check for truncation (no clear conclusion)
    if len(response) > 200 and not any(
        marker in response.lower()
        for marker in ["answer:", "therefore", "thus", "so the answer", "final answer"]
    ):
        return "truncated"

    # Check for incoherent response (very repetitive)
    words = response.split()
    if len(words) > 10:
        unique_ratio = len(set(words)) / len(words)
        if unique_ratio < 0.3:
            return "incoherent"

    # Check if correct answer appears in reasoning but wrong answer is final
    if str(answer) in response and str(guess) != str(answer):
        return "correct_reasoning_wrong_answer"

    return "wrong"


def analyze_cot_failures(results: list[dict]) -> dict:
    """Analyze CoT failure modes in a set of results."""
    failure_counts = defaultdict(int)

    for row in results:
        response = row.get("Response", "")
        guess = row.get("Guess")
        answer = row.get("Answer", "")

        category = classify_cot_failure(response, guess, answer)
        failure_counts[category] += 1

    total = sum(failure_counts.values())
    failure_rates = {k: v / total if total > 0 else 0 for k, v in failure_counts.items()}

    return {"counts": dict(failure_counts), "rates": failure_rates, "total": total}


def plot_response_lengths(results_by_condition: dict, output_path: str):
    """Plot response length comparison between baseline and CoT."""
    conditions = sorted(results_by_condition.keys())

    means = [results_by_condition[c]["mean"] for c in conditions]
    stds = [results_by_condition[c]["std"] for c in conditions]

    fig, ax = plt.subplots(figsize=(10, 5))
    x = range(len(conditions))
    ax.bar(x, means, yerr=stds, capsize=3)
    ax.set_xticks(list(x))
    ax.set_xticklabels(conditions, rotation=45, ha="right")
    ax.set_ylabel("Response Length (chars)")
    ax.set_title("Response Length by Condition")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Response length plot saved to {output_path}")


def plot_cot_failure_modes(failures_by_quant: dict, output_path: str):
    """Plot CoT failure mode distribution across quantization levels."""
    quant_levels = sorted(failures_by_quant.keys())

    all_categories = set()
    for data in failures_by_quant.values():
        all_categories.update(data["rates"].keys())
    categories = sorted(all_categories)

    fig, ax = plt.subplots(figsize=(10, 6))
    bottom = np.zeros(len(quant_levels))

    for cat in categories:
        values = [failures_by_quant[q]["rates"].get(cat, 0) for q in quant_levels]
        ax.bar(range(len(quant_levels)), values, bottom=bottom, label=cat)
        bottom += np.array(values)

    ax.set_xticks(range(len(quant_levels)))
    ax.set_xticklabels(quant_levels)
    ax.set_ylabel("Proportion")
    ax.set_xlabel("Quantization Level")
    ax.set_title("CoT Failure Mode Distribution by Quantization")
    ax.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"CoT failure modes plot saved to {output_path}")


def plot_cot_interaction(data_by_model_quant: dict, output_path: str):
    """Plot interaction: accuracy for baseline vs CoT across quantization levels per model."""
    fig, ax = plt.subplots(figsize=(10, 6))

    for (model, template), quant_accs in sorted(data_by_model_quant.items()):
        quants = sorted(quant_accs.keys())
        accs = [quant_accs[q] for q in quants]
        linestyle = "--" if "cot" in template else "-"
        ax.plot(range(len(quants)), accs, marker="o", linestyle=linestyle,
                label=f"{model} ({template})")

    if data_by_model_quant:
        sample_quants = sorted(next(iter(data_by_model_quant.values())).keys())
        ax.set_xticks(range(len(sample_quants)))
        ax.set_xticklabels(sample_quants)

    ax.set_ylabel("Accuracy")
    ax.set_xlabel("Quantization Level")
    ax.set_title("Model x Quantization x CoT Interaction")
    ax.legend(bbox_to_anchor=(1.05, 1), loc="upper left", fontsize=8)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Interaction plot saved to {output_path}")


def main():
    parser = argparse.ArgumentParser(description="CoT analysis for quantization experiments")
    parser.add_argument("results_dir", help="Directory containing per-sample CSV files")
    parser.add_argument("--output-dir", default="analysis_output", help="Output directory for plots")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    csv_files = sorted(Path(args.results_dir).glob("*.csv"))
    if not csv_files:
        print(f"No CSV files found in {args.results_dir}")
        return

    print(f"Found {len(csv_files)} result files")

    # Analyze each file
    all_lengths = {}
    all_failures = {}

    for csv_path in csv_files:
        results = load_results(str(csv_path))
        lengths = compute_response_lengths(results)
        failures = analyze_cot_failures(results)

        name = csv_path.stem
        all_lengths[name] = lengths
        all_failures[name] = failures

        print(f"\n--- {csv_path.name} ---")
        print(f"  Response length: mean={lengths['mean']:.0f}, median={lengths['median']:.0f}")
        print(f"  Failure modes: {failures['counts']}")

    # Generate plots
    if all_lengths:
        plot_response_lengths(all_lengths,
                              os.path.join(args.output_dir, "response_lengths.pdf"))

    # Summary CSV
    summary_path = os.path.join(args.output_dir, "cot_analysis_summary.csv")
    with open(summary_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["File", "Mean_Length", "Median_Length", "Correct", "Wrong",
                          "No_Answer", "Truncated", "Incoherent", "Correct_Reasoning_Wrong_Answer"])
        for name in sorted(all_lengths.keys()):
            lengths = all_lengths[name]
            failures = all_failures[name]
            counts = failures["counts"]
            writer.writerow([
                name,
                f"{lengths['mean']:.0f}",
                f"{lengths['median']:.0f}",
                counts.get("correct", 0),
                counts.get("wrong", 0),
                counts.get("no_answer", 0),
                counts.get("truncated", 0),
                counts.get("incoherent", 0),
                counts.get("correct_reasoning_wrong_answer", 0),
            ])
    print(f"\nSummary saved to {summary_path}")


if __name__ == "__main__":
    main()
