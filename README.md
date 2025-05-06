# CIFAR-10 | CNN Architecture & Transfer Learning

A PyTorch image-classification study on CIFAR-10, based on a Neural Computing and Deep Learning course project. Eight experiments investigate CNN depth, regularization, batch normalization, transfer learning with ResNet18, data augmentation, learning-rate schedules and Grad-CAM explanations.

## Project overview

The baseline takes 32 × 32 RGB images and predicts one of ten classes. Three convolutional blocks with 32, 64 and 128 channels apply 3 × 3 convolution, batch normalization, ReLU and max pooling. A 512-unit fully connected layer with dropout 0.3 feeds the ten-class classifier. Cross-entropy and AdamW are used for training.

| Study | Configurations |
|---|---|
| Baseline CNN | 3 convolutional layers |
| Depth and gradient flow | 2, 3 and 4 convolutional layers |
| Regularization | 5 dropout/weight-decay combinations and 3 weight-decay-only runs |
| Batch normalization | With and without BN |
| Transfer learning | ImageNet-pretrained ResNet18: classifier head, then full fine-tuning |
| Data augmentation | Horizontal flip, padded crop, color jitter |
| LR schedules | Constant, step decay and cosine annealing |
| Interpretability | Grad-CAM on the last convolution, five test images |

## Historical results

> **Recorded course outputs, not new benchmark results.** The original notebook's checkpoint saving did not clone model tensors; its augmentation experiment mixed validation examples into the augmented training set. The archived results are preserved transparently, and the executable code corrects these issues. The updated models have not been fully retrained.

| Recorded configuration | Test accuracy | Weighted F1 |
|---|---:|---:|
| Baseline CNN | 79.92% | 79.94% |
| 2-layer CNN | 76.48% | 76.42% |
| 3-layer CNN (depth study) | 78.90% | 78.89% |
| 4-layer CNN | 80.35% | 80.35% |
| ResNet18 head-only parameters | 80.57% | 80.51% |
| ResNet18 fine-tuned | 94.92% | 94.91% |
| Augmented CNN (validation leakage) | 81.36% | 81.40% |

![Historical accuracy comparison](results/figures/model_comparison.png)

The highest reported accuracy is from full ResNet18 fine-tuning, but pretrained weights, resized inputs and different epoch budgets limit direct architectural comparison. The head-only source run froze parameters but still updated backbone BatchNorm statistics.

### Depth and gradient flow

![Loss curves at different CNN depths](results/figures/depth_loss.png)

Increasing depth from two to four convolutional layers corresponded to higher recorded test accuracy, but the four-layer model also had a larger train/validation loss gap. The source gradient plots suggest smaller mean absolute gradients in the first layer for the deeper networks, not definitive evidence of vanishing gradients. All three source runs were 20 epochs. See the [original gradient plot](results/figures/original/depth_4_gradients.png) and the [complete archive](results/README.md).

### Regularization and batch normalization

![Historical regularization comparison](results/figures/regularization_comparison.png)

For the two-hidden-layer classifier, dropout 0.1 with weight decay 0.001 yielded 79.13% recorded accuracy; 0.7 dropout at the same decay yielded 76.41%. The weight-decay-only comparison had smaller differences. With BN, the recorded accuracy was 79.35%, versus 76.74% without BN. These are single-run results, not estimates of statistical significance.

[Batch-normalization loss curves](results/figures/batch_norm_loss.png)

### Data augmentation and learning-rate scheduling

The historical augmented model reported 81.36% accuracy but its validation assessment was compromised by overlap between training and validation indices. The revised code augments training indices only.

![Historical learning-rate schedule comparison](results/figures/scheduling_loss.png)

The historical step, constant, and cosine schedules reported 79.92%, 78.52% and 78.87% test accuracy, respectively. Their loss curves and convergence patterns differ; the revised cosine schedule spans the full training budget rather than reaching its minimum at epoch 10.

[Augmentation loss curves (historical, leakage caveat)](results/figures/augmentation_loss.png)

### Model interpretation with Grad-CAM

The original notebook produced five heatmaps from its last convolutional layer, highlighting regions associated with the predicted class score. These examples are qualitative, not evidence that the classifier always reasons correctly.

![Original cat Grad-CAM example](results/gradcam/example_1.png)

![Original automobile Grad-CAM example](results/gradcam/example_4.png)

[Five original examples](results/gradcam/) · [Grad-CAM notebook](notebooks/08_gradcam.ipynb)

## Installation

Python 3.10+ is recommended; the refactored project was checked with Python 3.12 and PyTorch 2.5.1 CPU. For full training, especially 224 × 224 ResNet18 images, use a CUDA-capable GPU and reduce the batch size if memory is limited.

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

For GPU setup, see the [PyTorch installation instructions](https://pytorch.org/get-started/locally/).
CIFAR-10 is downloaded automatically into `data/`; pretrained ResNet18 weights are downloaded on demand by torchvision. Neither is included in this repository.

## Run the experiments

From the repository root:

```bash
python -m src.experiments baseline
python -m src.experiments depth
python -m src.experiments regularization
python -m src.experiments batch_norm
python -m src.experiments transfer --batch-size 32
python -m src.experiments augmentation
python -m src.experiments scheduling
python -m src.experiments gradcam --checkpoint results/runs/baseline/baseline_cnn/best_model.pt
```

Omit `--checkpoint` to train a baseline for Grad-CAM. To run a smaller exploratory **training budget** (the complete data split is still used):

```bash
python -m src.experiments baseline --epochs 1 --device cpu --batch-size 64
```

All eight [Jupyter notebooks](notebooks/) call the same reusable functions. They initially display archived results and have an explicit training switch to avoid starting a long run by accident. New runs choose checkpoints using validation loss and save train/validation losses, accuracies, first-layer gradient statistics where applicable, final test metrics, confusion matrices and weights under `results/runs/`. Each configuration is evaluated on the official test set once after checkpoint selection; use validation rather than test metrics to choose hyperparameters.

## Repository layout

```text
notebooks/    Eight interactive experiment entry points
src/          Model, data, training, scheduling, reporting and Grad-CAM
data/         Dataset instructions; downloaded data excluded
docs/         Technical methodology and limitations
results/      Original outputs and regenerated historical comparisons
tests/        Verification on synthetic examples, no dataset download
```

## Archive and verification

- [Historical metrics](results/metrics.csv): 21 records (19 distinct histories and two repeated baseline records).
- [Training histories](results/training_history.csv): 335 original epoch observations.
- [Original image index](results/original_image_index.csv): all 29 source images, including five Grad-CAM examples.
- [Methodology and limitations](docs/methodology.md): design decisions, original issues and revised protocol.

```bash
python -m src.plot_historical
python -m pytest -q
```

The tests verify model shapes, dataset split isolation, checkpoint restoration, Grad-CAM and the runnable pipeline on synthetic data. Full training is not included in package validation.

## References

- Krizhevsky, A. (2009). *Learning Multiple Layers of Features from Tiny Images.* [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html).
- He, K., Zhang, X., Ren, S., & Sun, J. (2016). *Deep Residual Learning for Image Recognition.*
- Ioffe, S., & Szegedy, C. (2015). *Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift.*
- Selvaraju, R. R., et al. (2017). *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization.*
- Loshchilov, I., & Hutter, F. (2019). *Decoupled Weight Decay Regularization.*

The original exercise and Persian report are not redistributed. The source exercise prohibits sharing student work; retain this repository privately unless public portfolio distribution is authorized.
