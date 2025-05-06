"""Sample-weighted losses, safe checkpoint restoration and evaluation."""
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from torch import nn


def resolve_device(device="auto"):
    return torch.device("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else torch.device(device)


def create_scheduler(optimizer, schedule, epochs):
    if schedule == "constant":
        return None
    if schedule == "step":
        return torch.optim.lr_scheduler.StepLR(optimizer, step_size=3, gamma=0.7)
    if schedule == "cosine":
        # Source used T_max=10 for 15 epochs; revised run decays across its full budget.
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=0)
    raise ValueError(f"Unknown schedule: {schedule}")


def clone_state(model):
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def train_epoch(model, loader, optimizer, device, track_gradients=False, head_only=False):
    model.train()
    if head_only:
        # Keep frozen backbone BatchNorm running statistics fixed.
        model.eval()
        model.fc.train()
    criterion = nn.CrossEntropyLoss()
    loss_sum = correct = count = grad_sum = 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, labels)
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite training loss")
        loss.backward()
        n = labels.numel()
        if track_gradients:
            grad_sum += model.first_conv.weight.grad.detach().abs().mean().item() * n
        optimizer.step()
        loss_sum += loss.item() * n
        correct += (logits.detach().argmax(dim=1) == labels).sum().item()
        count += n
    if count == 0:
        raise ValueError("Empty training loader")
    return {"loss": loss_sum / count, "accuracy": correct / count,
            "first_conv_mean_abs_grad": grad_sum / count if track_gradients else None}


@torch.no_grad()
def evaluate(model, loader, device, full_metrics=False):
    model.eval()
    criterion = nn.CrossEntropyLoss(reduction="sum")
    loss_sum = count = correct = 0
    true, predicted = [], []
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        logits = model(images)
        preds = logits.argmax(dim=1)
        loss_sum += criterion(logits, labels).item()
        count += labels.numel()
        correct += (labels == preds).sum().item()
        if full_metrics:
            true.extend(labels.cpu().tolist())
            predicted.extend(preds.cpu().tolist())
    if count == 0:
        raise ValueError("Empty evaluation loader")
    result = {"loss": loss_sum / count, "accuracy": correct / count}
    if full_metrics:
        p, r, f, _ = precision_recall_fscore_support(true, predicted, average="weighted", zero_division=0)
        result.update(accuracy=float(accuracy_score(true, predicted)), precision_weighted=float(p),
                      recall_weighted=float(r), f1_weighted=float(f),
                      confusion_matrix=confusion_matrix(true, predicted, labels=list(range(10))).tolist())
    return result


def fit(model, train, val, optimizer, device, epochs, scheduler=None,
        track_gradients=False, head_only=False, verbose=True):
    if epochs <= 0:
        raise ValueError("epochs must be positive")
    best_loss, best_epoch, best_state = float("inf"), None, None
    history = []
    for epoch in range(1, epochs + 1):
        lr = optimizer.param_groups[0]["lr"]
        train_stats = train_epoch(model, train, optimizer, device, track_gradients, head_only)
        val_stats = evaluate(model, val, device)
        row = dict(epoch=epoch, learning_rate=lr, train_loss=train_stats["loss"],
                   train_accuracy=train_stats["accuracy"], val_loss=val_stats["loss"],
                   val_accuracy=val_stats["accuracy"],
                   first_conv_mean_abs_grad=train_stats["first_conv_mean_abs_grad"])
        history.append(row)
        if val_stats["loss"] < best_loss:
            best_loss, best_epoch, best_state = val_stats["loss"], epoch, clone_state(model)
        if scheduler is not None:
            scheduler.step()
        if verbose:
            print(f"Epoch {epoch:2d}/{epochs} | train loss={row['train_loss']:.4f} | "
                  f"val loss={row['val_loss']:.4f} | val accuracy={row['val_accuracy']:.2%}")
    if best_state is None:
        raise FloatingPointError("No finite validation checkpoint")
    model.load_state_dict(best_state)
    return history, best_epoch
