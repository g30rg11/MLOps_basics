import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from mlops_homework import train


@pytest.mark.unit
def test_tracking_logs_parameters_metrics_and_artifacts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tracking = MagicMock()
    monkeypatch.setattr(train, "mlflow", tracking)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")

    metrics = train.run_training(
        epochs=2,
        output_dir=tmp_path,
        hidden_features=8,
        learning_rate=0.005,
        batch_size=16,
        track=True,
        run_name="test-run",
    )

    tracking.set_tracking_uri.assert_called_once_with("http://127.0.0.1:5000")
    tracking.set_experiment.assert_called_once_with("wine-classification")
    tracking.start_run.assert_called_once_with(run_name="test-run")

    tracking.log_params.assert_called_once()
    params = tracking.log_params.call_args.args[0]
    assert params["epochs"] == 2
    assert params["hidden_features"] == 8
    assert params["learning_rate"] == 0.005
    assert params["batch_size"] == 16
    assert params["seed"] == 42

    history = json.loads((tmp_path / "history.json").read_text(encoding="utf-8"))
    assert [entry["epoch"] for entry in history] == [1, 2]

    assert tracking.log_metrics.call_count == 3
    for entry in history:
        tracking.log_metrics.assert_any_call(
            {"train_loss": entry["train_loss"]},
            step=entry["epoch"],
        )

    tracking.log_metrics.assert_any_call(
        {
            "test_loss": metrics["loss"],
            "test_accuracy": metrics["accuracy"],
        },
        step=2,
    )

    assert tracking.log_artifact.call_count == 3
    for filename in ("model.pt", "metrics.json", "history.json"):
        artifact = tmp_path / filename
        assert artifact.is_file()
        tracking.log_artifact.assert_any_call(str(artifact))


@pytest.mark.unit
def test_training_without_tracking_does_not_call_mlflow(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tracking = MagicMock()
    monkeypatch.setattr(train, "mlflow", tracking)

    train.run_training(
        epochs=1,
        output_dir=tmp_path,
        track=False,
    )

    assert tracking.mock_calls == []
    assert (tmp_path / "model.pt").is_file()
    assert (tmp_path / "metrics.json").is_file()
    assert (tmp_path / "history.json").is_file()
