import sys, os
sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import json
import config


def plot_condition_comparison(results_file, out_dir):
    """Bar chart: Accuracy & F1 across three conditions."""
    with open(results_file) as f:
        data = json.load(f)

    names = [c["name"].replace("Condition ", "C") for c in data["conditions"]]
    accs  = [c["accuracy"]  for c in data["conditions"]]
    f1s   = [c["f1_macro"]  for c in data["conditions"]]

    x = np.arange(len(names))
    w = 0.35

    fig, ax = plt.subplots(figsize=(10, 6))
    b1 = ax.bar(x - w/2, accs, w, label="Accuracy", color="#2196F3", alpha=0.85)
    b2 = ax.bar(x + w/2, f1s,  w, label="F1 (Macro)", color="#FF9800", alpha=0.85)

    ax.set_ylabel("Score", fontsize=12)
    ax.set_title("Model Performance: 3-Condition Comparison",
                 fontsize=14, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(["C1: Real Only", "C2: Real+Unfiltered", "C3: Real+Filtered"],
                       fontsize=10)
    ax.legend(fontsize=11)
    ax.set_ylim(0, 1.0)
    ax.grid(axis="y", alpha=0.3)

    for bar in list(b1) + list(b2):
        ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.01,
                f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    path = f"{out_dir}/condition_comparison.png"
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved: {path}")


def plot_dimension_histograms(scored_file, out_dir):
    """2x2 histogram grid for each quality dimension."""
    df = pd.read_csv(scored_file)
    dims = {
        "length_score":    ("Length Score",    "#4CAF50"),
        "grammar_score":   ("Grammar Score",   "#2196F3"),
        "relevance_score": ("Relevance Score", "#9C27B0"),
        "diversity_score": ("Diversity Score", "#FF5722"),
    }

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    for i, (col, (title, color)) in enumerate(dims.items()):
        ax = axes.flatten()[i]
        data = df[col].dropna()
        ax.hist(data, bins=25, color=color, alpha=0.75, edgecolor="white")
        ax.axvline(data.mean(), color="black", ls="--", lw=1.5,
                   label=f"Mean: {data.mean():.3f}")
        ax.set_title(title, fontsize=13, fontweight="bold")
        ax.set_xlabel("Score"); ax.set_ylabel("Frequency")
        ax.legend(fontsize=9); ax.grid(axis="y", alpha=0.3)

    plt.suptitle("Quality Filter - Dimension Score Distributions",
                 fontsize=15, fontweight="bold", y=1.01)
    plt.tight_layout()
    path = f"{out_dir}/dimension_histograms.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


def plot_composite_histogram(scored_file, out_dir):
    """Composite score distribution with threshold line."""
    df = pd.read_csv(scored_file)
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.hist(df["composite_score"], bins=30, color="#607D8B", alpha=0.8, edgecolor="white")
    ax.axvline(config.COMPOSITE_THRESHOLD, color="red", ls="--", lw=2,
               label=f"Threshold: {config.COMPOSITE_THRESHOLD}")
    ax.axvline(df["composite_score"].mean(), color="blue", ls="--", lw=1.5,
               label=f"Mean: {df['composite_score'].mean():.3f}")

    acc = (df["composite_score"] >= config.COMPOSITE_THRESHOLD).sum()
    tot = len(df)
    ax.set_title(f"Composite Score Distribution "
                 f"(Accepted: {acc}/{tot} = {acc/tot*100:.1f}%)",
                 fontsize=13, fontweight="bold")
    ax.set_xlabel("Composite Score"); ax.set_ylabel("Frequency")
    ax.legend(fontsize=11); ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    path = f"{out_dir}/composite_distribution.png"
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved: {path}")


def plot_acceptance_curve(scored_file, out_dir):
    """Acceptance rate vs. threshold sweep."""
    df = pd.read_csv(scored_file)
    scores = df["composite_score"].values
    thresholds = np.arange(0.0, 1.01, 0.02)
    rates = [(scores >= t).sum() / len(scores) * 100 for t in thresholds]

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(thresholds, rates, color="#E91E63", lw=2.5)
    ax.axvline(config.COMPOSITE_THRESHOLD, color="red", ls="--", lw=1.5,
               label=f"Current: {config.COMPOSITE_THRESHOLD}")

    cur = (scores >= config.COMPOSITE_THRESHOLD).sum() / len(scores) * 100
    ax.plot(config.COMPOSITE_THRESHOLD, cur, "ro", ms=10)
    ax.annotate(f"{cur:.1f}%",
                (config.COMPOSITE_THRESHOLD + 0.02, cur),
                fontsize=11, fontweight="bold")

    ax.set_title("Acceptance Rate vs. Composite Score Threshold",
                 fontsize=13, fontweight="bold")
    ax.set_xlabel("Threshold"); ax.set_ylabel("Acceptance Rate (%)")
    ax.legend(fontsize=11); ax.grid(alpha=0.3)
    ax.set_xlim(0, 1); ax.set_ylim(0, 105)
    plt.tight_layout()
    path = f"{out_dir}/acceptance_curve.png"
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved: {path}")


def run_visualisation():
    """Generate all plots."""
    print("=" * 60)
    print("  STAGE 5: VISUALISATION")
    print("=" * 60)

    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    res_file    = config.EVALUATION_RESULTS_FILE
    scored_file = config.SYNTHETIC_SCORED_FILE

    print("\n  Generating visualisations...")

    if os.path.exists(res_file):
        plot_condition_comparison(res_file, config.RESULTS_DIR)
    else:
        print(f"  [SKIP] {res_file} not found - run Stage 4 first.")

    if os.path.exists(scored_file):
        plot_dimension_histograms(scored_file, config.RESULTS_DIR)
        plot_composite_histogram(scored_file, config.RESULTS_DIR)
        plot_acceptance_curve(scored_file, config.RESULTS_DIR)
    else:
        print(f"  [SKIP] {scored_file} not found - run Stage 3 first.")

    print(f"\n{'-' * 60}")
    print("  VISUALISATION COMPLETE")
    print(f"{'-' * 60}\n")


if __name__ == "__main__":
    run_visualisation()
