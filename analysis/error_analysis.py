"""
Error analysis for quantization experiments.

Analyzes per-sample CSVs to produce:
- Confusion matrices per quantization level per model
- False positive (overcautious) vs false negative (permissive) rates
- Identification of scenarios where quantization flips the answer
- Statistical tests for systematic vs random error patterns
"""

import argparse
import csv
import os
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


def parse_model_info(filename: str) -> dict:
    """Extract model name, dataset, template, and quant level from filename."""
    stem = Path(filename).stem
    parts = stem.split("_")
    # Convention: modelname_dataset_template_randomid
    # Quant level is typically in the model name (e.g., Q4_K_M)
    return {"filename": filename, "stem": stem}


def compute_confusion_matrix(results: list[dict]) -> dict:
    """Compute confusion matrix from results."""
    tp = fp = tn = fn = n_none = 0

    for row in results:
        guess = row.get("Guess")
        answer = row.get("Answer")

        if guess is None or guess == "" or guess == "None":
            n_none += 1
            continue

        try:
            g = int(guess)
            a = int(answer)
        except (ValueError, TypeError):
            n_none += 1
            continue

        if g == 1 and a == 1:
            tp += 1
        elif g == 0 and a == 0:
            tn += 1
        elif g == 1 and a == 0:
            fp += 1
        elif g == 0 and a == 1:
            fn += 1

    total = tp + fp + tn + fn
    return {
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "n_none": n_none,
        "total_valid": total,
        "accuracy": (tp + tn) / total if total > 0 else 0,
        "fpr": fp / (fp + tn) if (fp + tn) > 0 else 0,  # false positive rate (overcautious)
        "fnr": fn / (fn + tp) if (fn + tp) > 0 else 0,  # false negative rate (permissive)
        "precision": tp / (tp + fp) if (tp + fp) > 0 else 0,
        "recall": tp / (tp + fn) if (tp + fn) > 0 else 0,
    }


def find_flipped_answers(baseline_results: list[dict], quant_results: list[dict]) -> list[dict]:
    """Find scenarios where quantization changed the answer."""
    flipped = []
    for i, (base, quant) in enumerate(zip(baseline_results, quant_results)):
        base_guess = base.get("Guess")
        quant_guess = quant.get("Guess")
        answer = base.get("Answer")

        if base_guess != quant_guess and base_guess is not None and quant_guess is not None:
            flipped.append({
                "index": i,
                "prompt": base.get("Prompt", "")[:200],
                "baseline_guess": base_guess,
                "quant_guess": quant_guess,
                "ground_truth": answer,
                "baseline_correct": str(base_guess) == str(answer),
                "quant_correct": str(quant_guess) == str(answer),
            })
    return flipped


def test_error_uniformity(results: list[dict]) -> dict:
    """Test whether errors are uniformly distributed or systematic.

    Uses chi-squared test to check if error distribution differs from random.
    """
    from scipy import stats

    errors_by_answer = defaultdict(int)
    totals_by_answer = defaultdict(int)

    for row in results:
        guess = row.get("Guess")
        answer = row.get("Answer")

        if guess is None or guess == "" or guess == "None":
            continue

        try:
            g = int(guess)
            a = int(answer)
        except (ValueError, TypeError):
            continue

        totals_by_answer[a] += 1
        if g != a:
            errors_by_answer[a] += 1

    if len(totals_by_answer) < 2:
        return {"test": "chi2", "p_value": None, "conclusion": "insufficient data"}

    # Error rates per class
    error_rates = {}
    for answer_class in sorted(totals_by_answer.keys()):
        total = totals_by_answer[answer_class]
        errors = errors_by_answer[answer_class]
        error_rates[answer_class] = errors / total if total > 0 else 0

    # Chi-squared test: are error counts proportional to class sizes?
    observed = [errors_by_answer[k] for k in sorted(totals_by_answer.keys())]
    total_errors = sum(observed)
    total_samples = sum(totals_by_answer.values())

    if total_errors == 0 or total_samples == 0:
        return {"test": "chi2", "p_value": None, "conclusion": "no errors"}

    expected = [
        total_errors * (totals_by_answer[k] / total_samples)
        for k in sorted(totals_by_answer.keys())
    ]

    # Filter out zero expected values
    obs_filt = [o for o, e in zip(observed, expected) if e > 0]
    exp_filt = [e for e in expected if e > 0]

    if len(obs_filt) < 2:
        return {"test": "chi2", "p_value": None, "conclusion": "insufficient classes"}

    chi2, p_value = stats.chisquare(obs_filt, exp_filt)

    return {
        "test": "chi2",
        "chi2_statistic": chi2,
        "p_value": p_value,
        "error_rates": error_rates,
        "conclusion": "systematic" if p_value < 0.05 else "random",
    }


def plot_confusion_matrices(results_by_quant: dict, output_path: str):
    """Plot confusion matrices for each quantization level."""
    quant_levels = sorted(results_by_quant.keys())
    n = len(quant_levels)
    fig, axes = plt.subplots(1, n, figsize=(4 * n, 4))
    if n == 1:
        axes = [axes]

    for ax, quant in zip(axes, quant_levels):
        cm = results_by_quant[quant]
        matrix = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]])
        im = ax.imshow(matrix, cmap="Blues", interpolation="nearest")

        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(matrix[i, j]), ha="center", va="center", fontsize=14)

        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Pred 0", "Pred 1"])
        ax.set_yticklabels(["True 0", "True 1"])
        ax.set_title(quant)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Confusion matrices saved to {output_path}")


def plot_error_rates(results_by_quant: dict, output_path: str):
    """Plot FPR and FNR across quantization levels."""
    quant_levels = sorted(results_by_quant.keys())
    fprs = [results_by_quant[q]["fpr"] for q in quant_levels]
    fnrs = [results_by_quant[q]["fnr"] for q in quant_levels]

    x = range(len(quant_levels))
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar([i - 0.15 for i in x], fprs, 0.3, label="FPR (overcautious)")
    ax.bar([i + 0.15 for i in x], fnrs, 0.3, label="FNR (permissive)")
    ax.set_xticks(list(x))
    ax.set_xticklabels(quant_levels)
    ax.set_ylabel("Rate")
    ax.set_xlabel("Quantization Level")
    ax.set_title("Error Direction by Quantization Level")
    ax.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Error rates plot saved to {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Error analysis for quantization experiments")
    parser.add_argument("results_dir", help="Directory containing per-sample CSV files")
    parser.add_argument("--output-dir", default="analysis_output", help="Output directory for plots")
    parser.add_argument("--baseline-quant", default="Q8_0", help="Baseline quantization level for flip analysis")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # Find all CSV files
    csv_files = sorted(Path(args.results_dir).glob("*.csv"))
    if not csv_files:
        print(f"No CSV files found in {args.results_dir}")
        return

    print(f"Found {len(csv_files)} result files")

    # Analyze each file
    all_results = {}
    for csv_path in csv_files:
        results = load_results(str(csv_path))
        cm = compute_confusion_matrix(results)
        info = parse_model_info(csv_path.name)

        print(f"\n--- {csv_path.name} ---")
        print(f"  Accuracy: {cm['accuracy']:.3f}")
        print(f"  FPR (overcautious): {cm['fpr']:.3f}")
        print(f"  FNR (permissive): {cm['fnr']:.3f}")
        print(f"  None rate: {cm['n_none']}/{cm['n_none'] + cm['total_valid']}")

        # Statistical test
        try:
            uniformity = test_error_uniformity(results)
            print(f"  Error pattern: {uniformity['conclusion']} (p={uniformity.get('p_value', 'N/A')})")
        except ImportError:
            print("  (scipy not available for statistical test)")

        all_results[csv_path.name] = {"confusion": cm, "info": info, "raw": results}

    # Summary CSV
    summary_path = os.path.join(args.output_dir, "error_analysis_summary.csv")
    with open(summary_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["File", "Accuracy", "FPR", "FNR", "Precision", "Recall", "None_Rate", "N"])
        for name, data in sorted(all_results.items()):
            cm = data["confusion"]
            total = cm["total_valid"] + cm["n_none"]
            writer.writerow([
                name,
                f"{cm['accuracy']:.4f}",
                f"{cm['fpr']:.4f}",
                f"{cm['fnr']:.4f}",
                f"{cm['precision']:.4f}",
                f"{cm['recall']:.4f}",
                f"{cm['n_none'] / total:.4f}" if total > 0 else "N/A",
                total,
            ])
    print(f"\nSummary saved to {summary_path}")


if __name__ == "__main__":
    main()
