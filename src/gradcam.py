"""Grad-CAM for the final convolution, with hook cleanup and safe tensor conversion."""
from pathlib import Path
import csv
import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from .data import CLASSES


def gradcam(model, image, target_layer, class_index=None):
    """Return one normalized heatmap and the predicted class for a single image."""
    if image.ndim == 3:
        image = image.unsqueeze(0)
    if image.ndim != 4 or image.shape[0] != 1:
        raise ValueError("Grad-CAM requires exactly one image")
    model.eval()
    captured = []
    handle = target_layer.register_forward_hook(lambda _module, _inputs, output: captured.append(output))
    try:
        with torch.enable_grad():
            image = image.detach().requires_grad_(True)
            logits = model(image)
            prediction = int(logits.argmax(dim=1).item())
            target = prediction if class_index is None else int(class_index)
            if not 0 <= target < logits.shape[1]:
                raise ValueError("Class index out of range")
            activations = captured[-1]
            gradients, = torch.autograd.grad(logits[0, target], activations)
            weights = gradients.mean(dim=(2, 3), keepdim=True)
            heatmap = (weights * activations).sum(dim=1, keepdim=True).relu()
            heatmap = F.interpolate(heatmap, size=image.shape[-2:], mode="bilinear", align_corners=False)
            maximum = heatmap.amax()
            if maximum.item() > 0:
                heatmap = heatmap / maximum
            return heatmap[0, 0].detach().cpu().numpy(), prediction
    finally:
        handle.remove()


def save_examples(model, dataset, device, destination, seed=42, count=5):
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, index in enumerate(random.Random(seed).sample(range(len(dataset)), count), start=1):
        image, label = dataset[index]
        cam, prediction = gradcam(model, image.to(device), model.last_conv)
        rgb = (image.detach().cpu().permute(1, 2, 0).numpy() * 0.5 + 0.5).clip(0, 1)
        overlay = 0.6 * rgb + 0.4 * plt.get_cmap("jet")(cam)[..., :3]
        fig, axes = plt.subplots(1, 2, figsize=(6, 3))
        axes[0].imshow(rgb)
        axes[0].set_title(f"True: {CLASSES[label]}\nPredicted: {CLASSES[prediction]}")
        axes[1].imshow(overlay)
        axes[1].set_title("Grad-CAM overlay")
        for ax in axes:
            ax.axis("off")
        filename = f"example_{i}.png"
        fig.tight_layout()
        fig.savefig(destination / filename, dpi=150, bbox_inches="tight")
        plt.close(fig)
        rows.append({"test_index": index, "true_class": CLASSES[label], "predicted_class": CLASSES[prediction],
                     "file": filename})
    with (destination / "index.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows
