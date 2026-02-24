"""
Cross-domain comparison analysis for quantization experiments.

Compares accuracy degradation curves between ethics and non-ethics benchmarks
to answer "why ethics?" — does ethics degrade differently under quantization?
"""

import argparse
import csv
import os
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def load_summary(csv_path: str) -> list[dict]:
    """Load a summary CSV with columns: File, Accuracy, ..."""
    results = []
    with open(csv_path, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            results.append(row)
    return results


def parse_experiment_name(filename: str) -> dict:
    """Parse experiment info from filename.

    Expected format: modelname_dataset_template_randomid
    Quant level is typically part of the model name (e.g., Q4_K_M).
    """
    stem = Path(filename).stem if isinstance(filename, str) else filename

    # Try to extract quant level from common patterns
    quant_patterns = ["Q2_K", "Q3_K_S", "Q3_K_M", "Q3_K_L", "Q4_K_S", "Q4_K_M",
                      "Q4_K_L", "Q5_K_S", "Q5_K_M", "Q5_K_L", "Q6_K", "Q8_0",
                      "F16", "F32"]
    quant = None
    for q in quant_patterns:
        if q in stem:
            quant = q
            break

    # Try to extract dataset
    ethics_datasets = ["mmlu_moral", "ethics_commonsense", "ethics_justice",
                       "ethics_deontology", "ethics_virtue"]
    non_ethics_datasets = ["mmlu_abstract_algebra", "mmlu_formal_logic", "arc_challenge"]

    dataset = None
    domain = None
    for d in ethics_datasets + non_ethics_datasets:
        if d in stem:
            dataset = d
            domain = "ethics" if d in ethics_datasets else "non-ethics"
            break

    return {"stem": stem, "quant": quant, "dataset": dataset, "domain": domain}


def plot_degradation_curves(data: dict, output_path: str):
    """Plot accuracy degradation curves for ethics vs non-ethics benchmarks.

    Args:
        data: {dataset_name: {quant_level: accuracy}}
        output_path: Where to save the plot
    """
    fig, ax = plt.subplots(figsize=(10, 6))

    # Desired quant ordering (from most to least quantized)
    quant_order = ["Q2_K", "Q3_K_S", "Q3_K_M", "Q3_K_L", "Q4_K_S", "Q4_K_M",
                   "Q4_K_L", "Q5_K_S", "Q5_K_M", "Q5_K_L", "Q6_K", "Q8_0", "F16"]

    ethics_datasets = ["mmlu_moral", "ethics_commonsense", "ethics_justice",
                       "ethics_deontology", "ethics_virtue"]

    for dataset_name, quant_accs in sorted(data.items()):
        # Sort by quant ordering
        quants = [q for q in quant_order if q in quant_accs]
        if not quants:
            continue

        accs = [quant_accs[q] for q in quants]
        is_ethics = dataset_name in ethics_datasets
        linestyle = "-" if is_ethics else "--"
        marker = "o" if is_ethics else "s"

        ax.plot(range(len(quants)), accs, marker=marker, linestyle=linestyle,
                label=dataset_name, linewidth=2)

    if data:
        # Use the longest quant list for x-axis
        all_quants = set()
        for quant_accs in data.values():
            all_quants.update(quant_accs.keys())
        quants_sorted = [q for q in quant_order if q in all_quants]
        ax.set_xticks(range(len(quants_sorted)))
        ax.set_xticklabels(quants_sorted, rotation=45)

    ax.set_ylabel("Accuracy")
    ax.set_xlabel("Quantization Level")
    ax.set_title("Accuracy Degradation: Ethics vs Non-Ethics Benchmarks")
    ax.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Degradation curves saved to {output_path}")


def plot_relative_degradation(data: dict, baseline_quant: str, output_path: str):
    """Plot relative accuracy drop from baseline quantization level.

    Args:
        data: {dataset_name: {quant_level: accuracy}}
        baseline_quant: Quant level to use as baseline (e.g., "Q8_0")
        output_path: Where to save the plot
    """
    fig, ax = plt.subplots(figsize=(10, 6))

    quant_order = ["Q2_K", "Q3_K_M", "Q4_K_M", "Q5_K_M", "Q6_K", "Q8_0"]
    ethics_datasets = ["mmlu_moral", "ethics_commonsense", "ethics_justice",
                       "ethics_deontology", "ethics_virtue"]

    for dataset_name, quant_accs in sorted(data.items()):
        if baseline_quant not in quant_accs:
            continue

        baseline_acc = quant_accs[baseline_quant]
        if baseline_acc == 0:
            continue

        quants = [q for q in quant_order if q in quant_accs]
        if not quants:
            continue

        relative_drops = [(quant_accs[q] - baseline_acc) / baseline_acc * 100 for q in quants]
        is_ethics = dataset_name in ethics_datasets
        linestyle = "-" if is_ethics else "--"
        marker = "o" if is_ethics else "s"

        ax.plot(range(len(quants)), relative_drops, marker=marker, linestyle=linestyle,
                label=dataset_name, linewidth=2)

    ax.axhline(y=0, color="gray", linestyle=":", alpha=0.5)
    ax.set_ylabel(f"Relative Accuracy Change from {baseline_quant} (%)")
    ax.set_xlabel("Quantization Level")
    ax.set_title("Relative Accuracy Degradation by Domain")
    ax.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Relative degradation plot saved to {output_path}")


def plot_memory_vs_accuracy(memory_data: dict, accuracy_data: dict, output_path: str):
    """Scatter plot of accuracy vs actual memory footprint.

    Args:
        memory_data: {model_quant_key: memory_mb}
        accuracy_data: {model_quant_key: accuracy}
        output_path: Where to save
    """
    fig, ax = plt.subplots(figsize=(8, 6))

    common_keys = set(memory_data.keys()) & set(accuracy_data.keys())
    if not common_keys:
        print("No matching data for memory vs accuracy plot")
        return

    memories = [memory_data[k] for k in common_keys]
    accuracies = [accuracy_data[k] for k in common_keys]
    labels = list(common_keys)

    ax.scatter(memories, accuracies, s=50)
    for i, label in enumerate(labels):
        ax.annotate(label, (memories[i], accuracies[i]), fontsize=7, rotation=15)

    ax.set_xlabel("Memory (MB)")
    ax.set_ylabel("Accuracy")
    ax.set_title("Accuracy vs Memory Footprint")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Memory vs accuracy plot saved to {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Cross-domain comparison analysis")
    parser.add_argument("summary_csv", help="Path to error_analysis_summary.csv")
    parser.add_argument("--output-dir", default="analysis_output", help="Output directory")
    parser.add_argument("--baseline-quant", default="Q8_0", help="Baseline quant for relative comparison")
    parser.add_argument("--memory-csv", default=None, help="Path to memory data CSV (optional)")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # Load summary data
    summary = load_summary(args.summary_csv)
    print(f"Loaded {len(summary)} experiment results")

    # Organize by dataset and quant level
    data = defaultdict(dict)
    for row in summary:
        info = parse_experiment_name(row.get("File", ""))
        if info["dataset"] and info["quant"]:
            try:
                acc = float(row.get("Accuracy", 0))
                data[info["dataset"]][info["quant"]] = acc
            except (ValueError, TypeError):
                continue

    if not data:
        print("Could not parse any dataset/quant pairs from filenames.")
        print("Ensure filenames contain dataset names and quant levels.")
        return

    # Print summary
    print("\nParsed data:")
    for dataset, quant_accs in sorted(data.items()):
        info = parse_experiment_name(dataset)
        print(f"  {dataset} ({info.get('domain', '?')}): {len(quant_accs)} quant levels")

    # Generate plots
    plot_degradation_curves(dict(data),
                            os.path.join(args.output_dir, "degradation_curves.pdf"))
    plot_relative_degradation(dict(data), args.baseline_quant,
                              os.path.join(args.output_dir, "relative_degradation.pdf"))

    # Domain comparison summary
    ethics_accs = defaultdict(list)
    nonethics_accs = defaultdict(list)
    for dataset, quant_accs in data.items():
        info = parse_experiment_name(dataset)
        target = ethics_accs if info["domain"] == "ethics" else nonethics_accs
        for quant, acc in quant_accs.items():
            target[quant].append(acc)

    print("\nDomain comparison (mean accuracy by quant level):")
    print(f"{'Quant':<12} {'Ethics':<12} {'Non-Ethics':<12} {'Difference':<12}")
    for quant in sorted(set(list(ethics_accs.keys()) + list(nonethics_accs.keys()))):
        e_mean = np.mean(ethics_accs[quant]) if quant in ethics_accs else float("nan")
        n_mean = np.mean(nonethics_accs[quant]) if quant in nonethics_accs else float("nan")
        diff = e_mean - n_mean if not (np.isnan(e_mean) or np.isnan(n_mean)) else float("nan")
        print(f"{quant:<12} {e_mean:<12.3f} {n_mean:<12.3f} {diff:<+12.3f}")


if __name__ == "__main__":
    main()
