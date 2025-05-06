"""Write checkpoints, metadata and figures for new runs only."""
from pathlib import Path
import csv
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from .data import CLASSES
from .training import clone_state


def write_rows(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_run(destination, model, history, best_epoch, test_metrics, metadata):
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    write_rows(destination / "history.csv", history)
    results = dict(metadata=metadata, best_epoch=best_epoch, test=test_metrics)
    (destination / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    torch.save(clone_state(model), destination / "best_model.pt")
    epochs = [row["epoch"] for row in history]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, metric in zip(axes, ("loss", "accuracy")):
        for split in ("train", "val"):
            ax.plot(epochs, [row[f"{split}_{metric}"] for row in history], label=split.title())
        ax.axvline(best_epoch, color="gray", linestyle=":", label="Selected epoch")
        ax.set(xlabel="Epoch", ylabel=metric.title(), title=metric.title())
        ax.grid(alpha=0.25)
        ax.legend()
    fig.tight_layout()
    fig.savefig(destination / "learning_curves.png", dpi=150)
    plt.close(fig)
    if history[0]["first_conv_mean_abs_grad"] is not None:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(epochs, [r["first_conv_mean_abs_grad"] for r in history])
        ax.set(xlabel="Epoch", ylabel="Mean absolute gradient", title="First convolution")
        ax.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(destination / "first_conv_gradients.png", dpi=150)
        plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 6))
    image = ax.imshow(test_metrics["confusion_matrix"], cmap="Blues")
    ax.set(xticks=range(10), yticks=range(10), xticklabels=CLASSES, yticklabels=CLASSES,
           xlabel="Predicted label", ylabel="True label", title="Test confusion matrix")
    ax.tick_params(axis="x", labelrotation=55)
    fig.colorbar(image, ax=ax)
    fig.tight_layout()
    fig.savefig(destination / "confusion_matrix.png", dpi=150)
    plt.close(fig)
    return {"run_id": metadata["run_id"], "best_epoch": best_epoch,
            "best_val_loss": history[best_epoch - 1]["val_loss"],
            "test_accuracy": test_metrics["accuracy"],
            "test_precision_weighted": test_metrics["precision_weighted"],
            "test_recall_weighted": test_metrics["recall_weighted"],
            "test_f1_weighted": test_metrics["f1_weighted"]}
