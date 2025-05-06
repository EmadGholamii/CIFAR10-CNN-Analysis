import csv
from pathlib import Path

import nbformat
import numpy as np
from PIL import Image
import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.config import BASELINE, EXPERIMENTS
from src.data import DataBundle, make_subsets, split_indices
from src.gradcam import gradcam
from src.models import CNN, build_resnet18, freeze_backbone, unfreeze_backbone
from src.training import clone_state, create_scheduler, evaluate, fit, train_epoch


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session", autouse=True)
def limit_threads():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def test_model_configurations():
    x = torch.randn(2, 3, 32, 32)
    for specs in EXPERIMENTS.values():
        for spec in specs:
            model = CNN(spec).eval()
            with torch.no_grad():
                assert model(x).shape == (2, 10)
            assert len(model.blocks) == spec.depth
            assert any(isinstance(m, nn.BatchNorm2d) for m in model.modules()) == spec.batch_norm
            assert any(isinstance(m, nn.Dropout) for m in model.modules()) == (spec.dropout > 0)


def test_data_split_and_augmented_indices():
    train, val = split_indices(50_000, 5_000, 42)
    assert len(train) == 45_000 and len(val) == 5_000
    assert len(set(train + val)) == 50_000 and not set(train).intersection(val)
    assert (train, val) == split_indices(50_000, 5_000, 42)
    train, val = split_indices(12, 3, 42)
    plain = TensorDataset(torch.arange(12))
    augmented = TensorDataset(torch.arange(12) + 100)
    train_ds, val_ds = make_subsets(plain, augmented, train, val)
    assert len(train_ds) == 2 * len(train)
    assert set(int(x[0]) % 100 for x in train_ds) == set(train)
    assert set(int(x[0]) for x in val_ds) == set(val)
    with pytest.raises(ValueError):
        make_subsets(plain, augmented, train, train)


def tiny_bundle():
    generator = torch.Generator().manual_seed(7)
    values = torch.randn(24, 3, 32, 32, generator=generator)
    labels = torch.arange(24) % 10
    return DataBundle(DataLoader(TensorDataset(values[:12], labels[:12]), batch_size=4),
                      DataLoader(TensorDataset(values[12:18], labels[12:18]), batch_size=3),
                      DataLoader(TensorDataset(values[18:], labels[18:]), batch_size=3),
                      list(range(12)), list(range(12, 18)))


def test_safe_checkpoint_and_training():
    model = CNN(BASELINE)
    copy = clone_state(model)
    with torch.no_grad():
        model.first_conv.weight.add_(1)
    assert not torch.equal(copy["blocks.0.0.weight"], model.first_conv.weight)
    model.load_state_dict(copy)
    data = tiny_bundle()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    history, best = fit(model, data.train, data.val, optimizer, torch.device("cpu"), 2,
                        create_scheduler(optimizer, "step", 2), track_gradients=True, verbose=False)
    assert len(history) == 2 and history[0]["first_conv_mean_abs_grad"] >= 0
    assert evaluate(model, data.val, "cpu")["loss"] == pytest.approx(min(h["val_loss"] for h in history))
    assert history[best - 1]["val_loss"] == min(h["val_loss"] for h in history)
    test = evaluate(model, data.test, "cpu", full_metrics=True)
    assert 0 <= test["accuracy"] <= 1
    assert np.asarray(test["confusion_matrix"]).shape == (10, 10)
    assert sum(map(sum, test["confusion_matrix"])) == len(data.test.dataset)


def test_gradcam_and_hook_cleanup():
    model = CNN(BASELINE)
    image = torch.randn(3, 32, 32)
    before = len(model.last_conv._forward_hooks)
    map_, prediction = gradcam(model, image, model.last_conv)
    assert map_.shape == (32, 32)
    assert np.isfinite(map_).all() and map_.min() >= 0 and map_.max() <= 1.00001
    assert 0 <= prediction < 10
    assert len(model.last_conv._forward_hooks) == before
    with pytest.raises(ValueError):
        gradcam(model, image, model.last_conv, class_index=11)
    assert len(model.last_conv._forward_hooks) == before


def test_frozen_resnet_backbone_and_bn():
    model = build_resnet18(pretrained=False)
    freeze_backbone(model)
    assert all(not parameter.requires_grad for name, parameter in model.named_parameters()
               if not name.startswith("fc."))
    assert all(parameter.requires_grad for parameter in model.fc.parameters())
    before = model.bn1.running_mean.detach().clone()
    before_conv = model.conv1.weight.detach().clone()
    head_before = model.fc.weight.detach().clone()
    optimizer = torch.optim.AdamW(model.fc.parameters(), lr=0.001)
    data = tiny_bundle()
    train_epoch(model, data.train, optimizer, "cpu", head_only=True)
    assert torch.equal(before, model.bn1.running_mean)
    assert torch.equal(before_conv, model.conv1.weight)
    assert not torch.equal(head_before, model.fc.weight)
    unfreeze_backbone(model)
    assert all(parameter.requires_grad for parameter in model.parameters())


def test_learning_rate_schedulers():
    model = nn.Linear(2, 2)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001)
    assert create_scheduler(opt, "constant", 15) is None
    step = create_scheduler(opt, "step", 15)
    for _ in range(3):
        opt.step()
        step.step()
    assert opt.param_groups[0]["lr"] == pytest.approx(0.0007)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001)
    cosine = create_scheduler(opt, "cosine", 5)
    for _ in range(5):
        opt.step()
        cosine.step()
    assert opt.param_groups[0]["lr"] == pytest.approx(0)


def test_pipeline_synthetic(monkeypatch, tmp_path):
    from src import experiments
    monkeypatch.setattr(experiments, "load_cifar10", lambda *args, **kwargs: tiny_bundle())
    summaries = experiments.run_experiment("baseline", output_root=tmp_path, epochs=1,
                                            batch_size=4, device="cpu")
    assert len(summaries) == 1
    folder = tmp_path / "baseline" / "baseline_cnn"
    assert all((folder / f).is_file()
               for f in ("history.csv", "metrics.json", "best_model.pt",
                         "confusion_matrix.png", "learning_curves.png"))
    experiments.run_experiment("gradcam", output_root=tmp_path, device="cpu",
                               checkpoint=folder / "best_model.pt")
    assert len(list((tmp_path / "gradcam" / "gradcam").glob("*.png"))) == 5


def test_notebooks_and_archived_results():
    notebooks = sorted((ROOT / "notebooks").glob("*.ipynb"))
    assert len(notebooks) == 8
    for path in notebooks:
        notebook = nbformat.read(path, as_version=4)
        nbformat.validate(notebook)
        for cell in notebook.cells:
            if cell.cell_type == "code":
                compile(cell.source, str(path), "exec")
    with (ROOT / "results" / "metrics.csv").open(newline="", encoding="utf-8") as file:
        metrics = list(csv.DictReader(file))
    assert len(metrics) == 21 and sum(bool(row["duplicate_of"]) for row in metrics) == 2
    with (ROOT / "results" / "training_history.csv").open(newline="", encoding="utf-8") as file:
        history = list(csv.DictReader(file))
    assert len(history) == 335
    for run in metrics:
        rows = [r for r in history if r["run_id"] == run["run_id"]]
        assert len(rows) == int(run["epochs"])
        assert min(float(r["val_loss"]) for r in rows) == float(run["min_val_loss"])
    with (ROOT / "results" / "original_image_index.csv").open(newline="", encoding="utf-8") as file:
        images = list(csv.DictReader(file))
    assert len(images) == 29
    for item in images:
        with Image.open(ROOT / "results" / item["path"]) as image:
            assert image.format == "PNG"
            image.verify()
