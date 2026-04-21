from pathlib import Path

import torch
import torch.nn as nn
from torchvision import datasets, models, transforms


IMAGE_SIZE = 224
DEFAULT_BATCH_SIZE = 16


# ---------------------------------------------------------------------------
# Custom Xception-style CNN (kept for backward compatibility)
# ---------------------------------------------------------------------------

class SeparableConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(
                in_channels,
                in_channels,
                kernel_size=3,
                stride=stride,
                padding=1,
                groups=in_channels,
                bias=False,
            ),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class SimpleXception(nn.Module):
    def __init__(self, num_classes: int) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            SeparableConvBlock(32, 64),
            SeparableConvBlock(64, 128, stride=2),
            SeparableConvBlock(128, 256, stride=2),
            SeparableConvBlock(256, 512, stride=2),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Linear(512, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)


# ---------------------------------------------------------------------------
# Device helper
# ---------------------------------------------------------------------------

def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------------------
# Checkpoint unpacking
# ---------------------------------------------------------------------------

def unpack_checkpoint(checkpoint: object) -> tuple[dict[str, torch.Tensor], dict]:
    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
        metadata = {key: value for key, value in checkpoint.items() if key != "state_dict"}
        if not isinstance(state_dict, dict):
            raise TypeError("Checkpoint 'state_dict' must be a dictionary of tensors.")
        return state_dict, metadata

    if isinstance(checkpoint, dict):
        return checkpoint, {}

    raise TypeError("Checkpoint format is not supported.")


# ---------------------------------------------------------------------------
# Model building
# ---------------------------------------------------------------------------

def build_model(model_name: str, num_classes: int, pretrained: bool = False) -> nn.Module:
    """Build a classification model by name.

    Supported names: ``mobilenet``, ``efficientnet``, ``xception``.
    """
    model_name = model_name.lower()

    if model_name == "mobilenet":
        weights = models.MobileNet_V2_Weights.DEFAULT if pretrained else None
        model = models.mobilenet_v2(weights=weights)
        in_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(in_features, num_classes),
        )
        return model

    if model_name == "efficientnet":
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = models.efficientnet_b0(weights=weights)
        in_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(in_features, num_classes),
        )
        return model

    if model_name == "xception":
        return SimpleXception(num_classes=num_classes)

    raise ValueError("Model name must be 'mobilenet', 'efficientnet', or 'xception'.")


# ---------------------------------------------------------------------------
# Layer unfreezing for fine-tuning
# ---------------------------------------------------------------------------

def freeze_backbone(model: nn.Module) -> None:
    """Freeze all parameters so only the classifier head trains."""
    for param in model.parameters():
        param.requires_grad = False


def unfreeze_classifier(model: nn.Module, model_name: str) -> None:
    """Ensure the classifier head is trainable (called after freeze_backbone)."""
    model_name = model_name.lower()

    if model_name in ("mobilenet", "efficientnet"):
        for param in model.classifier.parameters():
            param.requires_grad = True
    elif model_name == "xception":
        for param in model.classifier.parameters():
            param.requires_grad = True


def unfreeze_last_blocks(model: nn.Module, model_name: str) -> None:
    """Unfreeze the last few backbone blocks + classifier for fine-tuning.

    This is called after the initial warmup phase where only the
    classifier head was trained.
    """
    model_name = model_name.lower()

    if model_name == "mobilenet":
        # Unfreeze last 4 inverted-residual blocks + classifier.
        for layer in model.features[-4:]:
            for param in layer.parameters():
                param.requires_grad = True
        for param in model.classifier.parameters():
            param.requires_grad = True

    elif model_name == "efficientnet":
        # Unfreeze last 3 MBConv blocks + classifier.
        for layer in model.features[-3:]:
            for param in layer.parameters():
                param.requires_grad = True
        for param in model.classifier.parameters():
            param.requires_grad = True

    elif model_name == "xception":
        # Custom model — unfreeze everything.
        for param in model.parameters():
            param.requires_grad = True


# ---------------------------------------------------------------------------
# Discriminative learning-rate optimizer builder
# ---------------------------------------------------------------------------

def build_optimizer(
    model: nn.Module,
    model_name: str,
    base_lr: float,
    weight_decay: float = 1e-4,
    fine_tune: bool = False,
) -> torch.optim.AdamW:
    """Build an AdamW optimizer with discriminative learning rates.

    When ``fine_tune=True`` the unfrozen backbone layers get a lower LR
    (``base_lr * 0.1``) while the classifier head gets ``base_lr``.
    When ``fine_tune=False`` only the classifier head is in the param
    groups (backbone is frozen).
    """
    model_name = model_name.lower()

    if model_name in ("mobilenet", "efficientnet") and fine_tune:
        backbone_params = []
        head_params = list(model.classifier.parameters())

        for name, param in model.named_parameters():
            if param.requires_grad and not name.startswith("classifier"):
                backbone_params.append(param)

        param_groups = [
            {"params": backbone_params, "lr": base_lr * 0.1},
            {"params": head_params, "lr": base_lr},
        ]
    else:
        # Warmup or Xception: just the trainable params.
        trainable = [p for p in model.parameters() if p.requires_grad]
        param_groups = [{"params": trainable, "lr": base_lr}]

    return torch.optim.AdamW(param_groups, weight_decay=weight_decay)


# ---------------------------------------------------------------------------
# Data augmentation & transforms
# ---------------------------------------------------------------------------

def get_transforms() -> tuple[transforms.Compose, transforms.Compose]:
    """Return (train_transform, test_transform) with strong augmentation.

    The training augmentation is deliberately aggressive to force the
    model to learn soil *texture* patterns instead of memorising
    colour / orientation cues.  This directly reduces confusion between
    visually similar classes (Peat / Clay, Alluvial / Red).
    """
    train_transform = transforms.Compose(
        [
            transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.7, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(20),
            transforms.ColorJitter(
                brightness=0.3, contrast=0.3, saturation=0.25, hue=0.05
            ),
            transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
            transforms.RandomGrayscale(p=0.05),
            transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.0)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            transforms.RandomErasing(p=0.15, scale=(0.02, 0.15)),
        ]
    )

    test_transform = transforms.Compose(
        [
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )

    return train_transform, test_transform


# ---------------------------------------------------------------------------
# Dataset loading
# ---------------------------------------------------------------------------

def resolve_dataset_root(base_dir: Path) -> Path:
    candidates = [
        base_dir.parent / "dataset",
        base_dir.parent / "Dataset",
    ]

    for candidate in candidates:
        train_dir = candidate / "Train"
        test_dir = candidate / "test"
        if train_dir.exists() and test_dir.exists():
            return candidate

    raise FileNotFoundError(
        "Dataset folder not found. Expected 'dataset/Train' and 'dataset/test'."
    )


def load_datasets(base_dir: Path) -> tuple[datasets.ImageFolder, datasets.ImageFolder]:
    dataset_root = resolve_dataset_root(base_dir)
    train_transform, test_transform = get_transforms()

    train_dataset = datasets.ImageFolder(dataset_root / "Train", transform=train_transform)
    test_dataset = datasets.ImageFolder(dataset_root / "test", transform=test_transform)
    return train_dataset, test_dataset
