# Archived and reproducible results

These are **historical course outputs**, not results from rerunning the revised implementation.

- `metrics.csv`: 21 original output records, including two records with the same loss history and metrics as the baseline. The `duplicate_of` column identifies them; there are 19 distinct logged runs.
- `training_history.csv`: 335 recorded epoch entries (train and validation losses rounded to four decimal places in the original logs).
- `original_image_index.csv`: provenance of every extracted original PNG (source notebook and zero-based cell/image indices).
- `figures/original/`: 24 unchanged PNGs (21 loss plots including duplicate baseline plots, three gradient plots).
- `gradcam/`: five original test-image/Grad-CAM PNGs; the random indices, a trained checkpoint and numerical heatmap arrays were not included in the submitted files.
- `figures/`: six charts regenerated directly from archived CSV values by `python -m src.plot_historical`.

The historical output metrics are accuracy, weighted precision, weighted recall and weighted F1 on the official test set. Original training code assigned `model.state_dict()` rather than cloning its tensors, so `load_state_dict` did not reliably restore the minimum-validation-loss epoch. Historical test metrics are therefore reported as recorded, not claimed to be best-epoch results. The historical augmentation experiment also included validation samples in its augmented training dataset.

The depth study recorded 20 epochs per model, despite a 15-epoch statement in the report. Exact first-layer gradient values were not recorded as text in those notebooks; the original gradient plots are retained without digitizing values. Per-epoch accuracies were not logged and are not invented.

New runs write checkpoints, loss/accuracy and gradient histories, metrics, and figures under the ignored `results/runs/` directory.
