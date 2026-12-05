from pathlib import Path

import torch
from torch import Tensor, nn

from mlops_homework.model import WineClassifier


class WinePredictor(nn.Module):
    """Normalize raw Wine features and return class logits."""

    mean: Tensor
    scale: Tensor

    def __init__(
        self,
        classifier: WineClassifier,
        mean: Tensor,
        scale: Tensor,
    ) -> None:
        super().__init__()
        self.classifier = classifier
        self.register_buffer("mean", mean.detach().clone().double())
        self.register_buffer("scale", scale.detach().clone().double())

    # PyTorch declares forward as a mutable callable attribute.
    def forward(self, inputs: Tensor) -> Tensor:  # ty: ignore[invalid-mutable-override]
        normalized = ((inputs.double() - self.mean) / self.scale).float()
        return self.classifier(normalized)


def load_predictor(checkpoint_path: Path) -> WinePredictor:
    """Load model weights and training-set normalization."""
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    classifier = WineClassifier(hidden_features=checkpoint["hidden_features"])
    classifier.load_state_dict(checkpoint["model_state"])

    predictor = WinePredictor(
        classifier=classifier,
        mean=checkpoint["mean"],
        scale=checkpoint["scale"],
    )
    predictor.eval()
    return predictor
