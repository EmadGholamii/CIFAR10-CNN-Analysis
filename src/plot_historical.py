"""Rebuild comparison charts from archived CSVs, without training or invented values."""
from pathlib import Path
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
COLORS = ("#2563eb", "#0f766e", "#d97706", "#7c3aed", "#be185d", "#475569", "#0284c7", "#b45309")


def load_rows(name):
    with (RESULTS / name).open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def save_fig(fig, name):
    (RESULTS / "figures").mkdir(exist_ok=True)
    fig.savefig(RESULTS / "figures" / name, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def accuracy_chart(metrics, cases, title, footnote, name):
    fig, ax = plt.subplots(figsize=(9, 4.9 if len(cases) <= 5 else 6))
    data = [float(metrics[run]["accuracy"]) for run, _ in cases]
    labels = [label for _, label in cases]
    bars = ax.barh(labels, data, color=[COLORS[i % len(COLORS)] for i in range(len(data))], height=0.6)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.06)
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.set_xlabel("Reported test accuracy")
    ax.grid(axis="x", alpha=0.2)
    ax.set_axisbelow(True)
    for bar, value in zip(bars, data):
        ax.text(value + 0.012, bar.get_y() + bar.get_height() / 2, f"{value:.2%}", va="center", fontsize=10)
    fig.suptitle(title, fontweight="bold", fontsize=15)
    fig.text(0.01, 0.015, footnote, color="#475569", fontsize=8.5)
    fig.tight_layout(rect=(0.01, 0.06, 1, 0.93))
    save_fig(fig, name)


def loss_chart(history, cases, title, footnote, name):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharex=True)
    for i, (run_id, label) in enumerate(cases):
        rows = [r for r in history if r["run_id"] == run_id]
        epochs = [int(r["epoch"]) for r in rows]
        for ax, metric in zip(axes, ("train_loss", "val_loss")):
            ax.plot(epochs, [float(r[metric]) for r in rows], color=COLORS[i], lw=2, label=label)
    for ax, title_ax in zip(axes, ("Training loss", "Validation loss")):
        ax.set(title=title_ax, xlabel="Epoch", ylabel="Cross-entropy")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(alpha=0.2)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.suptitle(title, fontweight="bold", fontsize=15)
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.9), ncol=len(cases), frameon=False)
    fig.text(0.01, 0.02, footnote, color="#475569", fontsize=8.5)
    fig.tight_layout(rect=(0, 0.07, 1, 0.83))
    save_fig(fig, name)


def main():
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False,
                         "axes.spines.right": False, "axes.labelcolor": "#334155",
                         "text.color": "#1e293b"})
    metrics = {row["run_id"]: row for row in load_rows("metrics.csv")}
    history = load_rows("training_history.csv")
    accuracy_chart(metrics, [
        ("baseline_cnn", "Baseline CNN"), ("depth_2", "2-layer CNN"), ("depth_3", "3-layer CNN"),
        ("depth_4", "4-layer CNN"), ("resnet18_head", "ResNet18 head only"),
        ("resnet18_finetuned", "ResNet18 fine-tuned")],
        "Architecture & transfer learning", "Archived runs; differing budgets and preprocessing limit direct comparisons.",
        "model_comparison.png")
    accuracy_chart(metrics, [
        ("dropout_0p1_wd_0p001", "Dropout 0.1 | WD 0.001"),
        ("dropout_0p4_wd_0p001", "Dropout 0.4 | WD 0.001"),
        ("dropout_0p7_wd_0p001", "Dropout 0.7 | WD 0.001"),
        ("dropout_0p2_wd_0p1", "Dropout 0.2 | WD 0.1"),
        ("dropout_0p2_wd_0p00001", "Dropout 0.2 | WD 0.00001"),
        ("wd_0p1", "No dropout | WD 0.1"),
        ("wd_0p001", "No dropout | WD 0.001"),
        ("wd_0p00001", "No dropout | WD 0.00001")],
        "Regularization comparison", "Archived test metrics; single run per configuration, not a significance test.",
        "regularization_comparison.png")
    loss_chart(history, [("depth_2", "2 conv layers"), ("depth_3", "3 conv layers"), ("depth_4", "4 conv layers")],
               "CNN depth", "Original logs show 20 epochs per depth; numeric gradient values were not logged.",
               "depth_loss.png")
    loss_chart(history, [("step_lr", "Step"), ("constant_lr", "Constant"), ("cosine_lr", "Cosine")],
               "Learning-rate scheduling", "Source cosine schedule used T_max=10 for 15 epochs.",
               "scheduling_loss.png")
    loss_chart(history, [("with_bn", "With BN"), ("without_bn", "Without BN")],
               "Batch normalization", "Original two-hidden-layer classifier; both trained for 15 epochs.",
               "batch_norm_loss.png")
    loss_chart(history, [("baseline_cnn", "Baseline"), ("augmented_cnn", "Augmentation (leakage)")],
               "Data augmentation — historical comparison", "Validation overlap in augmented run invalidates its validation comparison.",
               "augmentation_loss.png")


if __name__ == "__main__":
    main()
