"""Focal Loss for multi-class classification.

Focal Loss down-weights easy examples so the model focuses on the
hard-to-distinguish soil pairs (e.g. Peat vs Clay, Alluvial vs Red).

Reference:
    Lin et al., "Focal Loss for Dense Object Detection", ICCV 2017.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """Focal Loss with optional per-class weights and label smoothing.

    Args:
        alpha:  Per-class weight tensor of shape ``(num_classes,)``.
                Pass the output of ``build_class_weights()`` to handle
                class imbalance.  ``None`` means equal weight.
        gamma:  Focusing parameter.  ``gamma = 0`` is equivalent to
                standard cross-entropy.  Higher values (2–5) increase
                the focus on hard/misclassified examples.
        label_smoothing:  Fraction of the label probability mass that is
                          redistributed uniformly.  ``0.0`` disables.
    """

    def __init__(
        self,
        alpha: torch.Tensor | None = None,
        gamma: float = 2.0,
        label_smoothing: float = 0.1,
    ) -> None:
        super().__init__()
        self.gamma = gamma
        self.label_smoothing = label_smoothing

        if alpha is not None:
            self.register_buffer("alpha", alpha.float())
        else:
            self.alpha = None

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Compute focal loss.

        Args:
            inputs:  Raw logits of shape ``(batch, num_classes)``.
            targets: Ground-truth class indices of shape ``(batch,)``.

        Returns:
            Scalar loss averaged over the batch.
        """
        num_classes = inputs.size(1)

        # Apply label smoothing to the one-hot targets.
        with torch.no_grad():
            smooth_targets = torch.zeros_like(inputs)
            smooth_targets.fill_(self.label_smoothing / (num_classes - 1))
            smooth_targets.scatter_(1, targets.unsqueeze(1), 1.0 - self.label_smoothing)

        # Log-softmax for numerical stability.
        log_probs = F.log_softmax(inputs, dim=1)
        probs = log_probs.exp()

        # Focal modulation: (1 - p_t) ^ gamma
        focal_weight = (1.0 - probs).pow(self.gamma)

        # Weighted cross-entropy with focal modulation.
        loss = -focal_weight * smooth_targets * log_probs

        # Apply per-class alpha weights.
        if self.alpha is not None:
            alpha = self.alpha.unsqueeze(0)  # (1, num_classes)
            loss = loss * alpha

        # Sum over classes, mean over batch.
        return loss.sum(dim=1).mean()
