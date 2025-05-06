"""Explicit experiment configurations derived from the course notebooks."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Experiment:
    run_id: str
    depth: int = 3
    hidden: tuple[int, ...] = (512,)
    batch_norm: bool = True
    dropout: float = 0.3
    weight_decay: float = 0.01  # AdamW default in the original baseline
    learning_rate: float = 0.001
    schedule: str = "step"
    epochs: int = 15
    augmentation: bool = False
    track_gradients: bool = False


BASELINE = Experiment("baseline_cnn")
EXPERIMENTS = {
    "baseline": (BASELINE,),
    "depth": tuple(Experiment(f"depth_{depth}", depth=depth, epochs=20,
                              track_gradients=True) for depth in (2, 3, 4)),
    "regularization": (
        Experiment("dropout_0p1_wd_0p001", hidden=(512, 256), dropout=0.1, weight_decay=0.001),
        Experiment("dropout_0p4_wd_0p001", hidden=(512, 256), dropout=0.4, weight_decay=0.001),
        Experiment("dropout_0p7_wd_0p001", hidden=(512, 256), dropout=0.7, weight_decay=0.001),
        Experiment("dropout_0p2_wd_0p1", hidden=(512, 256), dropout=0.2, weight_decay=0.1),
        Experiment("dropout_0p2_wd_0p00001", hidden=(512, 256), dropout=0.2, weight_decay=0.00001),
        Experiment("wd_0p1", hidden=(512, 256), dropout=0.0, weight_decay=0.1),
        Experiment("wd_0p001", hidden=(512, 256), dropout=0.0, weight_decay=0.001),
        Experiment("wd_0p00001", hidden=(512, 256), dropout=0.0, weight_decay=0.00001),
    ),
    "batch_norm": (
        Experiment("with_bn", hidden=(512, 256), weight_decay=0.001),
        Experiment("without_bn", hidden=(512, 256), batch_norm=False, weight_decay=0.001),
    ),
    "augmentation": (
        BASELINE,
        Experiment("augmented_cnn", augmentation=True),
    ),
    "scheduling": (
        Experiment("step_lr"),
        Experiment("constant_lr", schedule="constant"),
        Experiment("cosine_lr", schedule="cosine"),
    ),
}
GROUPS = ("baseline", "depth", "regularization", "batch_norm", "transfer", "augmentation",
          "scheduling", "gradcam")
