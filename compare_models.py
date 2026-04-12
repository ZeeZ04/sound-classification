"""
Model Comparison Visualization for Thesis.
Generates publication-quality charts comparing model versions across
accuracy, per-class F1, and improvement metrics.

Usage:
    python compare_models.py
    python compare_models.py --output-dir figures --dpi 300
"""

import json
import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns


# ============================================================================
# Configuration
# ============================================================================

MODELS_DIR = Path("models")
DEFAULT_OUTPUT_DIR = Path("figures")

# Milestone models to compare (in chronological order)
MILESTONE_MODELS = [
    {
        "name": "v5 (Baseline CNN)",
        "short": "v5",
        "report": "model_v5_test_classification_report.json",
        "color": "#4878A8",
    },
    {
        "name": "v7 (CNN + Augmentation)",
        "short": "v7",
        "report": "model_v7_expanded_classification_report.json",
        "color": "#5B9BD5",
    },
    {
        "name": "v10 (EfficientNet Fine-tuned)",
        "short": "v10",
        "report": "model_v10_efficientnet_classification_report.json",
        "color": "#E8733A",
    },
]

# Classes to highlight in the per-class chart (biggest improvement stories)
HIGHLIGHT_CLASSES = [
    "helicopter", "drinking_sipping", "mouse_click", "airplane",
    "engine", "car_horn", "train", "keyboard_typing",
    "siren", "dog",
]


# ============================================================================
# Style
# ============================================================================

def setup_thesis_style():
    """Configure matplotlib for publication-quality output."""
    plt.rcParams.update({
        'font.family': 'serif',
        'font.size': 11,
        'axes.titlesize': 13,
        'axes.labelsize': 12,
        'xtick.labelsize': 10,
        'ytick.labelsize': 10,
        'legend.fontsize': 10,
        'figure.titlesize': 14,
        'figure.dpi': 150,
        'savefig.bbox': 'tight',
        'axes.grid': True,
        'grid.alpha': 0.3,
        'axes.spines.top': False,
        'axes.spines.right': False,
    })
    sns.set_palette("muted")


# ============================================================================
# Data Loading
# ============================================================================

def load_report(report_path: Path) -> Dict:
    """Load a classification report JSON file."""
    with open(report_path) as f:
        return json.load(f)


def load_all_reports() -> List[Tuple[Dict, Dict]]:
    """Load all milestone model reports. Returns list of (config, report) tuples."""
    reports = []
    for model_config in MILESTONE_MODELS:
        path = MODELS_DIR / model_config["report"]
        if not path.exists():
            print(f"WARNING: Report not found: {path}")
            continue
        report = load_report(path)
        reports.append((model_config, report))
    return reports


def get_class_names(report: Dict) -> List[str]:
    """Extract the 50 sound class names from a report (exclude meta keys)."""
    meta_keys = {"accuracy", "macro avg", "weighted avg"}
    return [k for k in report.keys() if k not in meta_keys]


def build_f1_dataframe(reports: List[Tuple[Dict, Dict]]) -> pd.DataFrame:
    """Build a DataFrame of F1 scores: rows=classes, columns=model versions."""
    # Get all class names from the first report
    _, first_report = reports[0]
    classes = get_class_names(first_report)

    data = {}
    for config, report in reports:
        f1_scores = {}
        for cls in classes:
            if cls in report:
                f1_scores[cls] = report[cls]["f1-score"]
            else:
                f1_scores[cls] = 0.0
        data[config["name"]] = f1_scores

    df = pd.DataFrame(data, index=classes)
    df.index.name = "class"
    return df


# ============================================================================
# Chart 1: Overall Accuracy Bar Chart
# ============================================================================

def plot_accuracy_comparison(reports: List[Tuple[Dict, Dict]], output_dir: Path, dpi: int):
    """Horizontal bar chart of overall accuracy per model."""
    fig, ax = plt.subplots(figsize=(8, 3.5))

    names = [cfg["name"] for cfg, _ in reports]
    accuracies = [rpt["accuracy"] * 100 for _, rpt in reports]
    colors = [cfg["color"] for cfg, _ in reports]

    bars = ax.barh(names, accuracies, color=colors, height=0.5, edgecolor='white')

    # Annotate bars
    for bar, acc in zip(bars, accuracies):
        ax.text(bar.get_width() + 0.8, bar.get_y() + bar.get_height() / 2,
                f"{acc:.2f}%", va='center', fontweight='bold', fontsize=11)

    # Random chance line
    ax.axvline(x=2.0, color='gray', linestyle='--', linewidth=0.8, alpha=0.6)
    ax.text(3.5, -0.35, "Random chance (2%)", fontsize=8, color='gray')

    ax.set_xlim(0, 105)
    ax.set_xlabel("Accuracy (%)")
    ax.set_title("Model Accuracy Progression")
    ax.invert_yaxis()

    plt.tight_layout()
    path = output_dir / "accuracy_comparison.png"
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    print(f"  Saved: {path}")


# ============================================================================
# Chart 2: Per-Class F1 Grouped Bar Chart
# ============================================================================

def plot_per_class_f1(reports: List[Tuple[Dict, Dict]], output_dir: Path, dpi: int):
    """Grouped bar chart of F1 scores for highlighted classes."""
    fig, ax = plt.subplots(figsize=(12, 5))

    classes = HIGHLIGHT_CLASSES
    n_models = len(reports)
    n_classes = len(classes)
    bar_width = 0.25
    x = np.arange(n_classes)

    for i, (config, report) in enumerate(reports):
        f1_vals = [report.get(cls, {}).get("f1-score", 0) * 100 for cls in classes]
        offset = (i - n_models / 2 + 0.5) * bar_width
        bars = ax.bar(x + offset, f1_vals, bar_width,
                       label=config["name"], color=config["color"],
                       edgecolor='white', linewidth=0.5)

    ax.set_xticks(x)
    ax.set_xticklabels([c.replace("_", "\n") for c in classes], fontsize=9)
    ax.set_ylabel("F1-Score (%)")
    ax.set_title("Per-Class F1-Score Comparison (Selected Classes)")
    ax.set_ylim(0, 110)
    ax.legend(loc='upper left', framealpha=0.9)

    # Add 90% reference line
    ax.axhline(y=90, color='gray', linestyle=':', linewidth=0.8, alpha=0.5)
    ax.text(n_classes - 0.5, 91, "90%", fontsize=8, color='gray')

    plt.tight_layout()
    path = output_dir / "per_class_f1_comparison.png"
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    print(f"  Saved: {path}")


# ============================================================================
# Chart 3: F1 Distribution Box Plot
# ============================================================================

def plot_f1_distribution(df: pd.DataFrame, reports: List[Tuple[Dict, Dict]],
                         output_dir: Path, dpi: int):
    """Box plot showing the distribution of per-class F1 scores per model."""
    fig, ax = plt.subplots(figsize=(8, 5))

    colors = [cfg["color"] for cfg, _ in reports]

    box_data = [df[col].values * 100 for col in df.columns]
    bp = ax.boxplot(box_data, patch_artist=True, labels=[c["short"] for c, _ in reports],
                    widths=0.5, showmeans=True,
                    meanprops=dict(marker='D', markerfacecolor='white', markersize=6))

    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)

    # Annotate medians and means
    for i, (data, (config, report)) in enumerate(zip(box_data, reports)):
        median = np.median(data)
        mean = np.mean(data)
        ax.text(i + 1.3, median, f"med: {median:.1f}%", fontsize=8, va='center')
        ax.text(i + 1.3, mean - 3, f"mean: {mean:.1f}%", fontsize=8, va='center', color='gray')

    ax.set_ylabel("F1-Score (%)")
    ax.set_title("Distribution of Per-Class F1-Scores")
    ax.set_ylim(0, 110)

    plt.tight_layout()
    path = output_dir / "f1_distribution_boxplot.png"
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    print(f"  Saved: {path}")


# ============================================================================
# Chart 4: Improvement Heatmap
# ============================================================================

def plot_improvement_heatmap(df: pd.DataFrame, reports: List[Tuple[Dict, Dict]],
                             output_dir: Path, dpi: int):
    """Heatmap of F1 improvement from baseline (v5) to best (v10)."""
    baseline_col = df.columns[0]  # v5
    best_col = df.columns[-1]     # v10

    improvement = (df[best_col] - df[baseline_col]) * 100

    # Sort by improvement magnitude
    improvement = improvement.sort_values(ascending=True)

    fig, ax = plt.subplots(figsize=(10, 12))

    # Create horizontal bar chart (more readable than heatmap for 50 classes)
    colors = ['#E8733A' if v > 0 else '#4878A8' for v in improvement.values]
    bars = ax.barh(range(len(improvement)), improvement.values, color=colors,
                   height=0.7, edgecolor='white', linewidth=0.3)

    ax.set_yticks(range(len(improvement)))
    ax.set_yticklabels([c.replace("_", " ") for c in improvement.index], fontsize=8)
    ax.set_xlabel("F1-Score Change (percentage points)")
    ax.set_title(f"F1-Score Improvement: {baseline_col} to {best_col}")
    ax.axvline(x=0, color='black', linewidth=0.5)

    # Annotate significant values
    for i, (cls, val) in enumerate(zip(improvement.index, improvement.values)):
        if abs(val) > 5:
            ax.text(val + (1 if val > 0 else -1), i,
                    f"{val:+.1f}pp", va='center', fontsize=7,
                    ha='left' if val > 0 else 'right')

    plt.tight_layout()
    path = output_dir / "improvement_heatmap.png"
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    print(f"  Saved: {path}")


# ============================================================================
# Summary Table
# ============================================================================

def print_summary(reports: List[Tuple[Dict, Dict]], df: pd.DataFrame):
    """Print a text summary of the comparison."""
    print("\n" + "=" * 60)
    print("MODEL COMPARISON SUMMARY")
    print("=" * 60)

    for config, report in reports:
        acc = report["accuracy"] * 100
        macro_f1 = report["macro avg"]["f1-score"] * 100
        min_f1 = min(report[cls]["f1-score"] for cls in get_class_names(report)) * 100
        min_cls = min(get_class_names(report), key=lambda c: report[c]["f1-score"])
        print(f"\n{config['name']}:")
        print(f"  Accuracy:    {acc:.2f}%")
        print(f"  Macro F1:    {macro_f1:.2f}%")
        print(f"  Lowest F1:   {min_f1:.1f}% ({min_cls})")

    # Improvement summary
    baseline_col = df.columns[0]
    best_col = df.columns[-1]
    improvement = (df[best_col] - df[baseline_col]) * 100

    print(f"\nTop 5 most improved classes ({baseline_col} -> {best_col}):")
    top5 = improvement.sort_values(ascending=False).head(5)
    for cls, delta in top5.items():
        print(f"  {cls}: +{delta:.1f} pp")

    print("=" * 60)


# ============================================================================
# Main
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description="Generate model comparison figures")
    parser.add_argument("--output-dir", type=str, default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    setup_thesis_style()

    print("Loading classification reports...")
    reports = load_all_reports()

    if len(reports) < 2:
        print("ERROR: Need at least 2 model reports to compare.")
        return

    print(f"Loaded {len(reports)} model reports")

    # Build F1 DataFrame
    df = build_f1_dataframe(reports)

    # Generate all charts
    print("\nGenerating figures...")
    plot_accuracy_comparison(reports, output_dir, args.dpi)
    plot_per_class_f1(reports, output_dir, args.dpi)
    plot_f1_distribution(df, reports, output_dir, args.dpi)
    plot_improvement_heatmap(df, reports, output_dir, args.dpi)

    # Print summary
    print_summary(reports, df)

    print(f"\nAll figures saved to: {output_dir}/")


if __name__ == "__main__":
    main()
