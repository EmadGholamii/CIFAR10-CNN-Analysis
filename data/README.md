# Dataset

This project uses CIFAR-10: 60,000 RGB images (32 × 32) in ten classes.
The official training set contains 50,000 examples; the official test set contains 10,000.

The code downloads CIFAR-10 via torchvision. The training set is split with a fixed seed into
45,000 training and 5,000 validation examples. The official test set is never merged into
the other subsets. In the revised augmentation experiment, the unmodified and augmented
views contain only the same 45,000 training indices (90,000 views per epoch).

No dataset or pretrained model weights are distributed here. Downloaded files are ignored by Git.
See the [CIFAR dataset website](https://www.cs.toronto.edu/~kriz/cifar.html).
