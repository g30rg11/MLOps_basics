import json
import math
from pathlib import Path

import pytest

from mlops_homework.profiling import profile_training


@pytest.mark.integration
def test_profiling_creates_reports(tmp_path: Path) -> None:
    profile_training(output_dir=tmp_path, epochs=1)

    for filename in (
        "cpu_time.txt",
        "cpu_memory.txt",
        "trace.json",
        "summary.json",
    ):
        assert (tmp_path / filename).stat().st_size > 0

    time_report = (tmp_path / "cpu_time.txt").read_text(encoding="utf-8")
    assert "wine_train_epoch" in time_report

    trace = json.loads((tmp_path / "trace.json").read_text(encoding="utf-8"))
    assert any(
        event.get("name") == "wine_train_epoch" for event in trace["traceEvents"]
    )

    summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert summary["warmup_epochs"] == 1
    assert summary["profiled_epochs"] == 1
    assert len(summary["train_losses"]) == 1

    loss = summary["train_losses"][0]
    assert math.isfinite(loss)
    assert loss >= 0

    gradients = summary["last_batch_gradient_norms"]
    assert set(gradients) == {
        "block.linear.weight",
        "block.linear.bias",
        "output.weight",
        "output.bias",
    }
    assert all(math.isfinite(value) and value >= 0 for value in gradients.values())


@pytest.mark.unit
@pytest.mark.parametrize("epochs", [0, -1])
def test_profiling_rejects_invalid_epochs(
    tmp_path: Path,
    epochs: int,
) -> None:
    output_dir = tmp_path / "profiling"

    with pytest.raises(ValueError, match="epochs must be positive"):
        profile_training(output_dir=output_dir, epochs=epochs)

    assert not output_dir.exists()
