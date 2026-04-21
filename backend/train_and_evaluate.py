"""Train and evaluate soil classification models.

Improvements over the original version
---------------------------------------
* **Focal Loss** with label smoothing replaces plain cross-entropy.
* **Two-phase training**: warmup (classifier only) → fine-tune (backbone).
* **AdamW** with weight-decay regularisation.
* **CosineAnnealingWarmRestarts** learning-rate scheduler.
* **Gradient clipping** to prevent exploding gradients.
* **Per-class precision / recall / F1** and a *most-confused-pairs* report.
* **EfficientNet-B0** as a new model option.
"""

import argparse
import json
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler

from backend.focal_loss import FocalLoss
from backend.model_utils import (
    DEFAULT_BATCH_SIZE,
    build_model,
    build_optimizer,
    freeze_backbone,
    get_device,
    load_datasets,
    unfreeze_classifier,
    unfreeze_last_blocks,
    unpack_checkpoint,
)


BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"
MODELS_DIR = BASE_DIR / "models"


# ── CLI ────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and evaluate soil classification models"
    )
    parser.add_argument(
        "--model",
        default="both",
        choices=["mobilenet", "efficientnet", "xception", "both"],
        help=(
            "Choose which model to train and evaluate. "
            "'both' trains MobileNet + EfficientNet."
        ),
    )
    parser.add_argument(
        "--epochs", type=int, default=25,
        help="Total number of training epochs (default: 25)",
    )
    parser.add_argument(
        "--batch-size", type=int, default=DEFAULT_BATCH_SIZE,
        help="Batch size",
    )
    parser.add_argument(
        "--learning-rate", type=float, default=1e-3,
        help="Peak learning rate for the classifier head (default: 1e-3)",
    )
    parser.add_argument(
        "--unfreeze-epoch", type=int, default=4,
        help=(
            "Epoch at which the backbone is partially unfrozen for "
            "fine-tuning (default: 4).  Set to 1 to skip warmup."
        ),
    )
    parser.add_argument(
        "--gamma", type=float, default=2.0,
        help="Focal-loss gamma (default: 2.0).  0 = standard cross-entropy.",
    )
    parser.add_argument(
        "--label-smoothing", type=float, default=0.1,
        help="Label-smoothing factor (default: 0.1)",
    )
    parser.add_argument(
        "--limit-train", type=int, default=0,
        help="Optional small subset of training images for quick testing",
    )
    parser.add_argument(
        "--limit-test", type=int, default=0,
        help="Optional small subset of test images for quick testing",
    )
    parser.add_argument(
        "--resume", action="store_true",
        help="Resume from an existing saved checkpoint instead of starting fresh",
    )
    return parser.parse_args()


# ── Dataset helpers ────────────────────────────────────────────────────────

def maybe_limit_dataset(dataset, limit: int):
    if limit and limit > 0:
        limit = min(limit, len(dataset))

        if hasattr(dataset, "targets") and hasattr(dataset, "classes"):
            indices = []
            counts = {class_index: 0 for class_index in range(len(dataset.classes))}
            per_class_limit = max(limit // len(dataset.classes), 1)

            for index, class_index in enumerate(dataset.targets):
                if counts[class_index] < per_class_limit:
                    indices.append(index)
                    counts[class_index] += 1
                if len(indices) >= limit:
                    break

            if len(indices) < limit:
                for index in range(len(dataset)):
                    if index not in indices:
                        indices.append(index)
                    if len(indices) >= limit:
                        break

            return Subset(dataset, indices)

        return Subset(dataset, range(limit))

    return dataset


def get_dataset_targets(dataset) -> list[int]:
    if isinstance(dataset, Subset):
        parent_targets = get_dataset_targets(dataset.dataset)
        return [parent_targets[index] for index in dataset.indices]

    return list(dataset.targets)


def build_train_sampler(dataset, num_classes: int) -> WeightedRandomSampler:
    targets = get_dataset_targets(dataset)
    class_counts = [0] * num_classes

    for target in targets:
        class_counts[target] += 1

    class_weights = [1.0 / count if count else 0.0 for count in class_counts]
    sample_weights = [class_weights[target] for target in targets]

    return WeightedRandomSampler(
        weights=torch.DoubleTensor(sample_weights),
        num_samples=len(sample_weights),
        replacement=True,
    )


def build_class_weights(dataset, num_classes: int, device: torch.device) -> torch.Tensor:
    targets = get_dataset_targets(dataset)
    class_counts = [0] * num_classes

    for target in targets:
        class_counts[target] += 1

    total = sum(class_counts)
    weights = [
        (total / (num_classes * count)) if count else 0.0
        for count in class_counts
    ]
    return torch.tensor(weights, dtype=torch.float32, device=device)


# ── Training ───────────────────────────────────────────────────────────────

def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    max_grad_norm: float = 1.0,
) -> float:
    """Train for one epoch with gradient clipping."""
    model.train()
    running_loss = 0.0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()

        # Gradient clipping to stabilise fine-tuning.
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)

        optimizer.step()
        running_loss += loss.item()

    return running_loss / max(len(loader), 1)


# ── Evaluation ─────────────────────────────────────────────────────────────

def build_confusion_matrix(
    true_labels: list[int], predicted_labels: list[int], num_classes: int
) -> list[list[int]]:
    matrix = [[0 for _ in range(num_classes)] for _ in range(num_classes)]

    for true_label, predicted_label in zip(true_labels, predicted_labels):
        matrix[true_label][predicted_label] += 1

    return matrix


def compute_class_metrics(
    class_names: list[str], confusion_matrix: list[list[int]]
) -> dict:
    """Compute per-class precision, recall, F1, and support."""
    num_classes = len(class_names)
    metrics: dict[str, dict] = {}

    for i in range(num_classes):
        tp = confusion_matrix[i][i]
        support = sum(confusion_matrix[i])  # row sum
        predicted_total = sum(confusion_matrix[j][i] for j in range(num_classes))

        precision = tp / predicted_total if predicted_total else 0.0
        recall = tp / support if support else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall) > 0
            else 0.0
        )

        metrics[class_names[i]] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "support": support,
        }

    return metrics


def compute_most_confused_pairs(
    class_names: list[str], confusion_matrix: list[list[int]], top_k: int = 5
) -> list[dict]:
    """Return the top-K off-diagonal (actual, predicted) pairs by count."""
    pairs = []
    num_classes = len(class_names)

    for i in range(num_classes):
        for j in range(num_classes):
            if i != j and confusion_matrix[i][j] > 0:
                pairs.append(
                    {
                        "actual": class_names[i],
                        "predicted": class_names[j],
                        "count": confusion_matrix[i][j],
                    }
                )

    pairs.sort(key=lambda p: p["count"], reverse=True)
    return pairs[:top_k]


def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    num_classes: int,
    class_names: list[str],
) -> dict:
    """Evaluate the model and return detailed per-class metrics."""
    model.eval()
    correct = 0
    total = 0
    true_labels: list[int] = []
    predicted_labels: list[int] = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            predictions = torch.argmax(outputs, dim=1)

            total += labels.size(0)
            correct += (predictions == labels).sum().item()
            true_labels.extend(labels.cpu().tolist())
            predicted_labels.extend(predictions.cpu().tolist())

    accuracy = correct / total if total else 0.0
    cm = build_confusion_matrix(true_labels, predicted_labels, num_classes)
    class_metrics = compute_class_metrics(class_names, cm)
    confused_pairs = compute_most_confused_pairs(class_names, cm)

    f1_values = [m["f1"] for m in class_metrics.values()]
    macro_f1 = sum(f1_values) / len(f1_values) if f1_values else 0.0

    return {
        "accuracy": round(accuracy, 4),
        "macro_f1": round(macro_f1, 4),
        "class_metrics": class_metrics,
        "most_confused_pairs": confused_pairs,
        "confusion_matrix": cm,
        "true_labels": true_labels,
        "predicted_labels": predicted_labels,
    }


# ── Formatting & saving ───────────────────────────────────────────────────

def format_confusion_matrix(class_names: list[str], matrix: list[list[int]]) -> str:
    lines = ["Confusion Matrix", ""]
    header = ["Actual \\ Predicted"] + class_names
    lines.append(" | ".join(header))
    lines.append("-" * len(lines[-1]))

    for class_name, row in zip(class_names, matrix):
        lines.append(" | ".join([class_name] + [str(value) for value in row]))

    return "\n".join(lines)


def format_class_metrics(class_metrics: dict) -> str:
    """Pretty-print per-class precision / recall / F1."""
    lines = [
        "",
        "Per-Class Metrics",
        "",
        f"{'Class':<20} {'Precision':>10} {'Recall':>10} {'F1':>10} {'Support':>10}",
        "-" * 62,
    ]

    for name, m in class_metrics.items():
        lines.append(
            f"{name:<20} {m['precision']:>10.4f} {m['recall']:>10.4f} "
            f"{m['f1']:>10.4f} {m['support']:>10d}"
        )

    return "\n".join(lines)


def format_confused_pairs(pairs: list[dict]) -> str:
    """Pretty-print the most confused class pairs."""
    if not pairs:
        return ""

    lines = ["", "Most Confused Pairs", ""]

    for p in pairs:
        lines.append(f"  {p['actual']} -> {p['predicted']}  ({p['count']} errors)")

    return "\n".join(lines)


def save_outputs(
    model_name: str, class_names: list[str], metrics: dict, model: nn.Module
) -> None:
    RESULTS_DIR.mkdir(exist_ok=True)
    MODELS_DIR.mkdir(exist_ok=True)

    metrics_path = RESULTS_DIR / f"{model_name}_metrics.json"
    detailed_path = RESULTS_DIR / f"{model_name}_detailed_metrics.json"
    matrix_path = RESULTS_DIR / f"{model_name}_confusion_matrix.txt"
    model_path = MODELS_DIR / f"soil_{model_name}.pth"
    class_names_path = MODELS_DIR / "class_names.json"

    # Basic metrics (backward compatible).
    basic_metrics = {
        "model_name": model_name,
        "accuracy": metrics["accuracy"],
        "class_names": class_names,
        "confusion_matrix": metrics["confusion_matrix"],
    }
    metrics_path.write_text(json.dumps(basic_metrics, indent=2), encoding="utf-8")

    # Detailed metrics (new).
    detailed = {
        "model_name": model_name,
        "accuracy": metrics["accuracy"],
        "macro_f1": metrics["macro_f1"],
        "class_names": class_names,
        "class_metrics": metrics["class_metrics"],
        "most_confused_pairs": metrics["most_confused_pairs"],
        "confusion_matrix": metrics["confusion_matrix"],
    }
    detailed_path.write_text(json.dumps(detailed, indent=2), encoding="utf-8")

    # Human-readable confusion matrix.
    matrix_path.write_text(
        format_confusion_matrix(class_names, metrics["confusion_matrix"]),
        encoding="utf-8",
    )

    # Class names list.
    class_names_path.write_text(json.dumps(class_names, indent=2), encoding="utf-8")

    # Model checkpoint.
    torch.save(
        {
            "model_name": model_name,
            "class_names": class_names,
            "accuracy": metrics["accuracy"],
            "macro_f1": metrics["macro_f1"],
            "state_dict": model.state_dict(),
        },
        model_path,
    )


def maybe_load_existing_checkpoint(
    model_name: str, model: nn.Module, device: torch.device
) -> None:
    model_path = MODELS_DIR / f"soil_{model_name}.pth"
    if not model_path.exists():
        return

    checkpoint = torch.load(model_path, map_location=device)
    state_dict, metadata = unpack_checkpoint(checkpoint)
    checkpoint_model_name = metadata.get("model_name")

    if checkpoint_model_name and checkpoint_model_name != model_name:
        raise ValueError(
            f"Checkpoint {model_path} was saved for '{checkpoint_model_name}', "
            f"not '{model_name}'."
        )

    model.load_state_dict(state_dict)
    print(f"Loaded checkpoint weights: {model_path}")


# ── Main training driver ──────────────────────────────────────────────────

def run_model(model_name: str, args: argparse.Namespace) -> None:
    train_dataset, test_dataset = load_datasets(BASE_DIR)

    class_names = train_dataset.classes
    num_classes = len(class_names)
    limited_train = maybe_limit_dataset(train_dataset, args.limit_train)
    limited_test = maybe_limit_dataset(test_dataset, args.limit_test)

    device = get_device()
    train_sampler = build_train_sampler(limited_train, num_classes=num_classes)
    class_weights = build_class_weights(limited_train, num_classes=num_classes, device=device)

    train_loader = DataLoader(
        limited_train, batch_size=args.batch_size, sampler=train_sampler
    )
    test_loader = DataLoader(
        limited_test, batch_size=args.batch_size, shuffle=False
    )

    # ── Build model ────────────────────────────────────────────────────
    model = build_model(model_name, num_classes=num_classes, pretrained=True).to(device)

    if args.resume:
        maybe_load_existing_checkpoint(model_name, model, device)

    # ── Phase 1 setup: freeze backbone, train classifier only ──────────
    is_pretrained_backbone = model_name in ("mobilenet", "efficientnet")

    if is_pretrained_backbone:
        freeze_backbone(model)
        unfreeze_classifier(model, model_name)
        print(f"Phase 1 (warmup): training classifier head only for "
              f"epochs 1–{args.unfreeze_epoch - 1}")

    # ── Loss function (Focal Loss) ────────────────────────────────────
    criterion = FocalLoss(
        alpha=class_weights,
        gamma=args.gamma,
        label_smoothing=args.label_smoothing,
    )

    # ── Optimizer & scheduler ─────────────────────────────────────────
    optimizer = build_optimizer(
        model, model_name, base_lr=args.learning_rate, fine_tune=False
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=max(args.epochs // 3, 1), T_mult=2
    )

    best_accuracy = -1.0
    best_metrics = None

    print(f"\nTraining {model_name} on {device} for {args.epochs} epochs...")
    print(f"Loss: FocalLoss(gamma={args.gamma}, label_smoothing={args.label_smoothing})")
    print(f"Classes: {class_names}")
    print()

    for epoch in range(1, args.epochs + 1):
        # ── Phase 2: unfreeze backbone at the scheduled epoch ──────
        if is_pretrained_backbone and epoch == args.unfreeze_epoch:
            unfreeze_last_blocks(model, model_name)
            optimizer = build_optimizer(
                model, model_name,
                base_lr=args.learning_rate * 0.1,
                fine_tune=True,
            )
            scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
                optimizer,
                T_0=max((args.epochs - args.unfreeze_epoch + 1) // 3, 1),
                T_mult=2,
            )
            print(
                f"Phase 2 (fine-tune): unfroze backbone at epoch {epoch}, "
                f"LR backbone={args.learning_rate * 0.01:.1e} / "
                f"head={args.learning_rate * 0.1:.1e}"
            )

        loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        scheduler.step(epoch)

        metrics = evaluate_model(
            model, test_loader, device,
            num_classes=num_classes, class_names=class_names,
        )

        current_lr = optimizer.param_groups[-1]["lr"]
        print(
            f"Epoch {epoch:>3}/{args.epochs} | "
            f"Loss {loss:.4f} | "
            f"Acc {metrics['accuracy']:.2%} | "
            f"F1 {metrics['macro_f1']:.4f} | "
            f"LR {current_lr:.2e}"
        )

        if metrics["accuracy"] > best_accuracy:
            best_accuracy = metrics["accuracy"]
            best_metrics = metrics
            save_outputs(model_name, class_names, metrics, model)
            print("  ^ Saved improved checkpoint.")

    # ── Final report ──────────────────────────────────────────────────
    metrics = best_metrics or evaluate_model(
        model, test_loader, device,
        num_classes=num_classes, class_names=class_names,
    )

    print(f"\n{'=' * 62}")
    print(f"{model_name.upper()} - Best Accuracy: {metrics['accuracy']:.2%}")
    print(f"{'=' * 62}")
    print(format_confusion_matrix(class_names, metrics["confusion_matrix"]))
    print(format_class_metrics(metrics["class_metrics"]))
    print(format_confused_pairs(metrics["most_confused_pairs"]))
    print()


def main() -> None:
    args = parse_args()

    if args.model == "both":
        models_to_run = ["mobilenet", "efficientnet"]
    else:
        models_to_run = [args.model]

    for model_name in models_to_run:
        run_model(model_name, args)


if __name__ == "__main__":
    main()
