import torch
from torch import nn
from torchvision import models


class BasicCNN(nn.Module):
    """Lightweight convolutional classifier for RGB images."""

    def __init__(self, num_classes: int = 10, input_channels: int = 3):
        super().__init__()
        self.conv1 = nn.Conv2d(input_channels, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.conv3 = nn.Conv2d(64, 64, 3, padding=1)
        self.norm1 = nn.BatchNorm2d(32)
        self.norm2 = nn.BatchNorm2d(64)
        self.norm3 = nn.BatchNorm2d(64)
        self.pool = nn.MaxPool2d(2, 2)
        self.avg_pool = nn.AdaptiveAvgPool2d((4, 4))
        self.fc1 = nn.Linear(64 * 4 * 4, 256)
        self.fc2 = nn.Linear(256, 128)
        self.classifier = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.pool(torch.relu(self.norm1(self.conv1(x))))
        x = self.pool(torch.relu(self.norm2(self.conv2(x))))
        x = self.pool(torch.relu(self.norm3(self.conv3(x))))
        x = self.avg_pool(x)
        x = torch.flatten(x, 1)
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        return self.classifier(x)

    @property
    def num_parameters(self):
        return sum(param.numel() for param in self.parameters())


def build_teacher(num_classes: int = 10, pretrained: bool = True):
    """ResNet-18 with partial fine-tuning of the last two residual stages."""
    weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, num_classes)

    # freeze the stem and the first two residual stages:
    model.frozen_blocks = ('conv1', 'bn1', 'relu', 'maxpool', 'layer1', 'layer2')
    for name in model.frozen_blocks:
        block = getattr(model, name)
        block.requires_grad_(False)
        block.eval()
    return model


class UniformTeacher(nn.Module):
    """Parameter-free teacher with constant logits; distilling from it at T=1 is label smoothing."""

    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.num_classes = num_classes

    def forward(self, x):
        return x.new_zeros(x.size(0), self.num_classes)
