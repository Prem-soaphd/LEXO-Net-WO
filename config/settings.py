from dataclasses import dataclass

@dataclass
class ModelConfig:
    image_size: int = 224
    c1: int = 64
    c2: int = 128
    kernel_size: int = 3
    dropout: float = 0.30
    num_classes: int = 2
    pretrained: bool = True

@dataclass
class TrainConfig:
    batch_size: int = 16
    epochs: int = 30
    learning_rate: float = 0.001
    weight_decay: float = 1e-4
    validation_fraction: float = 0.15
    num_workers: int = 2
    seed: int = 2026

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# Manuscript-reported reference values only; not forced into new optimisation runs.
REPORTED_WAOA_CONFIGURATION = {"C1": 64, "C2": 128, "K": 3, "DR": 0.30, "eta": 0.001}
