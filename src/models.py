"""Configurable CIFAR-10 CNN and transfer-learning helpers."""
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

from .config import Experiment


class CNN(nn.Module):
    """3x3 convolution / optional BN / ReLU / 2x2 pooling blocks."""

    def __init__(self, spec: Experiment):
        super().__init__()
        if spec.depth not in (2, 3, 4):
            raise ValueError("depth must be 2, 3 or 4")
        channels = (32, 64, 128, 256)[:spec.depth]
        self.blocks = nn.ModuleList()
        in_channels = 3
        for out_channels in channels:
            layers = [nn.Conv2d(in_channels, out_channels, 3, padding=1)]
            if spec.batch_norm:
                layers.append(nn.BatchNorm2d(out_channels))
            layers.extend([nn.ReLU(), nn.MaxPool2d(2)])
            self.blocks.append(nn.Sequential(*layers))
            in_channels = out_channels
        spatial = 32 // (2 ** spec.depth)
        layers = [nn.Flatten()]
        in_features = channels[-1] * spatial * spatial
        for width in spec.hidden:
            layers.extend([nn.Linear(in_features, width), nn.ReLU()])
            if spec.dropout:
                layers.append(nn.Dropout(spec.dropout))
            in_features = width
        layers.append(nn.Linear(in_features, 10))
        self.classifier = nn.Sequential(*layers)

    @property
    def first_conv(self):
        return self.blocks[0][0]

    @property
    def last_conv(self):
        return self.blocks[-1][0]

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        return self.classifier(x)


def build_resnet18(pretrained=True):
    model = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
    model.fc = nn.Linear(model.fc.in_features, 10)
    return model


def freeze_backbone(model):
    """Only the new classification head is trainable."""
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    for parameter in model.fc.parameters():
        parameter.requires_grad_(True)


def unfreeze_backbone(model):
    for parameter in model.parameters():
        parameter.requires_grad_(True)


def count_parameters(model):
    return sum(parameter.numel() for parameter in model.parameters()), sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
