"""Command-line and notebook entry points for the eight experiment families."""
import argparse
from dataclasses import asdict, replace
from pathlib import Path

import torch

from .config import BASELINE, EXPERIMENTS, GROUPS
from .data import load_cifar10, seed_everything
from .models import CNN, build_resnet18, count_parameters, freeze_backbone, unfreeze_backbone
from .training import create_scheduler, evaluate, fit, resolve_device
from .reporting import save_run, write_rows
from .gradcam import save_examples


def _single(spec, group_dir, data_root, batch_size, seed, workers, device):
    seed_everything(seed)
    data = load_cifar10(data_root, batch_size, seed, workers, augmentation=spec.augmentation,
                       pin_memory=device.type == "cuda")
    model = CNN(spec).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=spec.learning_rate, weight_decay=spec.weight_decay)
    scheduler = create_scheduler(optimizer, spec.schedule, spec.epochs)
    history, best_epoch = fit(model, data.train, data.val, optimizer, device, spec.epochs, scheduler,
                              track_gradients=spec.track_gradients)
    test_metrics = evaluate(model, data.test, device, full_metrics=True)
    total, trainable = count_parameters(model)
    metadata = dict(asdict(spec), seed=seed, batch_size=batch_size, device=str(device),
                    train_samples=len(data.train.dataset), validation_samples=len(data.val.dataset),
                    test_samples=len(data.test.dataset), total_parameters=total, trainable_parameters=trainable)
    summary = save_run(group_dir / spec.run_id, model, history, best_epoch, test_metrics, metadata)
    return summary, model, data


def _transfer(group_dir, data_root, batch_size, seed, workers, device, epochs, pretrained):
    seed_everything(seed)
    data = load_cifar10(data_root, batch_size, seed, workers, transfer=True, pin_memory=device.type == "cuda")
    model = build_resnet18(pretrained).to(device)
    summaries = []
    for run_id, head_only, lr, default_epochs in (
            ("resnet18_head", True, 0.001, 15),
            ("resnet18_finetuned", False, 0.0001, 20)):
        if head_only:
            freeze_backbone(model)
        else:
            unfreeze_backbone(model)
        budget = epochs if epochs is not None else default_epochs
        optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()),
                                      lr=lr, weight_decay=0.01)
        history, best_epoch = fit(model, data.train, data.val, optimizer, device, budget, head_only=head_only)
        metrics = evaluate(model, data.test, device, full_metrics=True)
        total, trainable = count_parameters(model)
        metadata = dict(run_id=run_id, pretrained=pretrained, head_only=head_only, epochs=budget,
                        learning_rate=lr, weight_decay=0.01, seed=seed, batch_size=batch_size,
                        device=str(device), image_size=224, normalization="ImageNet",
                        total_parameters=total, trainable_parameters=trainable,
                        train_samples=len(data.train.dataset), validation_samples=len(data.val.dataset),
                        test_samples=len(data.test.dataset))
        summaries.append(save_run(group_dir / run_id, model, history, best_epoch, metrics, metadata))
    return summaries


def run_experiment(group, *, data_root="data", output_root="results/runs", batch_size=256,
                   seed=42, workers=0, device="auto", epochs=None, pretrained=True, checkpoint=None):
    """Train each configuration; select epoch using validation loss, evaluate test once per run."""
    if group not in GROUPS:
        raise ValueError(f"Unknown experiment: {group}")
    if epochs is not None and epochs <= 0:
        raise ValueError("epochs must be positive")
    if batch_size <= 0 or workers < 0:
        raise ValueError("Invalid batch size or workers")
    device = resolve_device(device)
    group_dir = Path(output_root) / group
    # Protect archived results even if a custom output root is passed.
    archive = Path(__file__).resolve().parents[1] / "results"
    if group_dir.resolve() == archive or (group_dir.resolve().is_relative_to(archive) and
                                         not group_dir.resolve().is_relative_to(archive / "runs")):
        raise ValueError("New results must not overwrite archived results; use results/runs/")
    summaries = []
    if group == "transfer":
        summaries = _transfer(group_dir, data_root, batch_size, seed, workers, device, epochs, pretrained)
    elif group == "gradcam":
        if checkpoint is None:
            spec = replace(BASELINE, epochs=epochs if epochs is not None else BASELINE.epochs)
            summary, model, data = _single(spec, group_dir, data_root, batch_size, seed, workers, device)
            summaries.append(summary)
        else:
            seed_everything(seed)
            data = load_cifar10(data_root, batch_size, seed, workers, pin_memory=device.type == "cuda")
            model = CNN(BASELINE).to(device)
            model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
        save_examples(model, data.test.dataset, device, group_dir / "gradcam", seed=seed)
    else:
        for spec in EXPERIMENTS[group]:
            if epochs is not None:
                spec = replace(spec, epochs=epochs)
            summary, _, _ = _single(spec, group_dir, data_root, batch_size, seed, workers, device)
            summaries.append(summary)
    if summaries:
        write_rows(group_dir / "summary.csv", summaries)
    return summaries


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=GROUPS)
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--output-root", default="results/runs")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--no-pretrained", action="store_true", help="Transfer smoke test with random weights")
    parser.add_argument("--checkpoint", help="Existing baseline checkpoint for Grad-CAM")
    args = parser.parse_args(argv)
    run_experiment(args.group, data_root=args.data_root, output_root=args.output_root,
                   batch_size=args.batch_size, seed=args.seed, workers=args.workers, device=args.device,
                   epochs=args.epochs, pretrained=not args.no_pretrained, checkpoint=args.checkpoint)


if __name__ == "__main__":
    main()
