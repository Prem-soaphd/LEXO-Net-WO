import torch
import torch.nn as nn
from torchvision import models

class LEXNet(nn.Module):
    """MobileNetV3-Large backbone plus two convolutional blocks and a binary head."""
    def __init__(self, num_classes=2, c1=64, c2=128, kernel_size=3,
                 dropout=0.30, pretrained=True, image_size=224):
        super().__init__()
        if kernel_size not in (3, 5, 7):
            raise ValueError("kernel_size must be one of {3, 5, 7}.")
        weights = models.MobileNet_V3_Large_Weights.DEFAULT if pretrained else None
        base = models.mobilenet_v3_large(weights=weights)
        self.backbone = nn.Sequential(*list(base.features.children())[:-2])
        was_training = self.backbone.training
        self.backbone.eval()
        with torch.no_grad():
            channels = self.backbone(torch.zeros(1, 3, image_size, image_size)).shape[1]
        self.backbone.train(was_training)

        pad = kernel_size // 2
        self.conv_block1 = nn.Sequential(
            nn.Conv2d(channels, c1, kernel_size, padding=pad, bias=False),
            nn.BatchNorm2d(c1), nn.ReLU(inplace=True))
        self.conv_block2 = nn.Sequential(
            nn.Conv2d(c1, c2, kernel_size, padding=pad, bias=False),
            nn.BatchNorm2d(c2), nn.ReLU(inplace=True))
        self.head_conv = nn.Sequential(
            nn.Conv2d(c2, 512, kernel_size=1, bias=False),
            nn.BatchNorm2d(512), nn.ReLU(inplace=True))
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(512, num_classes))

    def forward(self, x):
        x = self.backbone(x)
        x = self.conv_block1(x)
        x = self.conv_block2(x)
        x = self.head_conv(x)
        return self.classifier(self.pool(x))
