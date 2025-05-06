"""Reproducible, disjoint CIFAR-10 training / validation / test datasets."""
from dataclasses import dataclass
import random

import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader, Subset
from torchvision import datasets, transforms

CIFAR_MEAN = (0.5, 0.5, 0.5)
CIFAR_STD = (0.5, 0.5, 0.5)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
CLASSES = ("airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck")


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def split_indices(size=50_000, val_size=5_000, seed=42):
    if not 0 < val_size < size:
        raise ValueError("Validation size must be between zero and the dataset size")
    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(size, generator=generator).tolist()
    return indices[:size - val_size], indices[size - val_size:]


def build_transform(augmentation=False, transfer=False):
    steps = []
    if augmentation:
        steps.extend([transforms.RandomHorizontalFlip(), transforms.RandomCrop(32, padding=4),
                      transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.2)])
    if transfer:
        steps.append(transforms.Resize((224, 224)))
    mean, std = (IMAGENET_MEAN, IMAGENET_STD) if transfer else (CIFAR_MEAN, CIFAR_STD)
    return transforms.Compose([*steps, transforms.ToTensor(), transforms.Normalize(mean, std)])


def make_subsets(plain, augmented, train_indices, val_indices):
    """Augment only training indices; never concatenate the entire official train set."""
    if set(train_indices) & set(val_indices):
        raise ValueError("Training and validation indices overlap")
    train = Subset(plain, train_indices)
    if augmented is not None:
        if len(augmented) != len(plain):
            raise ValueError("Plain and augmented views must align")
        train = ConcatDataset([train, Subset(augmented, train_indices)])
    return train, Subset(plain, val_indices)


@dataclass
class DataBundle:
    train: DataLoader
    val: DataLoader
    test: DataLoader
    train_indices: list
    val_indices: list


def load_cifar10(root="data", batch_size=256, seed=42, workers=0,
                 augmentation=False, transfer=False, download=True, pin_memory=False):
    plain = datasets.CIFAR10(root=root, train=True, download=download,
                             transform=build_transform(transfer=transfer))
    augmented = (datasets.CIFAR10(root=root, train=True, download=False,
                                  transform=build_transform(augmentation=True, transfer=transfer))
                 if augmentation else None)
    test = datasets.CIFAR10(root=root, train=False, download=download,
                            transform=build_transform(transfer=transfer))
    train_indices, val_indices = split_indices(len(plain), 5000, seed)
    train, val = make_subsets(plain, augmented, train_indices, val_indices)
    options = dict(batch_size=batch_size, num_workers=workers, pin_memory=pin_memory)
    return DataBundle(
        DataLoader(train, shuffle=True, generator=torch.Generator().manual_seed(seed), **options),
        DataLoader(val, shuffle=False, **options),
        DataLoader(test, shuffle=False, **options), train_indices, val_indices)
