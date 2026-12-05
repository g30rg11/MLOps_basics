import json
from pathlib import Path

import pytest
import torch

from mlops_homework.export_onnx import export_checkpoint
from mlops_homework.inference import WinePredictor
from mlops_homework.model import WineClassifier
from mlops_homework.train import run_training


@pytest.mark.unit
def test_predictor_applies_normalization() -> None:
    torch.manual_seed(42)

    classifier = WineClassifier(hidden_features=8)
    mean = torch.arange(13, dtype=torch.float64)
    scale = torch.arange(1, 14, dtype=torch.float64)
    predictor = WinePredictor(classifier, mean, scale)
    predictor.eval()

    raw_features = torch.randn(4, 13, dtype=torch.float64)

    with torch.no_grad():
        expected = classifier(((raw_features - mean) / scale).float())
        actual = predictor(raw_features)

    torch.testing.assert_close(actual, expected)
    assert actual.shape == (4, 3)


@pytest.mark.integration
def test_onnx_export_matches_pytorch(tmp_path: Path) -> None:
    training_dir = tmp_path / "training"
    run_training(
        epochs=2,
        output_dir=training_dir,
        hidden_features=8,
        track=False,
    )

    output_path = tmp_path / "export" / "wine.onnx"
    report = export_checkpoint(
        checkpoint_path=training_dir / "model.pt",
        output_path=output_path,
    )

    assert output_path.stat().st_size > 0
    assert report["checked_batch_sizes"] == [1, 8, 36, 178]
    assert report["normalization_included"] is True
    assert report["class_predictions_match"] is True

    saved_report = json.loads(
        output_path.with_suffix(".validation.json").read_text(encoding="utf-8")
    )
    assert saved_report == report
