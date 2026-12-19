from pathlib import Path

import pytest
import torch

from mlops_homework.data import prepare_wine
from mlops_homework.train import run_training
from mlops_homework.wine_csv import export_wine, read_wine


@pytest.mark.unit
def test_csv_reproduces_builtin_split(tmp_path: Path) -> None:
    path = tmp_path / "input" / "wine.csv"
    export_wine(path)
    original = prepare_wine()
    loaded = prepare_wine(input_csv=path)
    torch.testing.assert_close(original.x_train, loaded.x_train)
    torch.testing.assert_close(original.y_test, loaded.y_test)
    assert list(path.parent.iterdir()) == [path]


@pytest.mark.integration
def test_training_uses_supplied_rows(tmp_path: Path) -> None:
    path = tmp_path / "wine.csv"
    export_wine(path)
    lines = path.read_text().splitlines()
    path.write_text("\n".join(lines[:-3]))
    metrics = run_training(epochs=1, output_dir=tmp_path / "run", input_csv=path)
    assert metrics["train_samples"] == 140
    assert metrics["test_samples"] == 35


@pytest.mark.unit
@pytest.mark.parametrize("error", ["schema", "empty", "nan", "wrong_class", "short"])
def test_invalid_input_rejected(tmp_path: Path, error: str) -> None:
    path = tmp_path / "wine.csv"
    export_wine(path)
    lines = path.read_text().splitlines()
    if error == "schema":
        lines[0] = lines[0].replace("target", "label")
    elif error == "empty":
        lines = lines[:1]
    elif error == "nan":
        lines[1] = "nan," + lines[1].split(",", 1)[1]
    elif error == "wrong_class":
        lines[1] = lines[1].rsplit(",", 1)[0] + ",3"
    else:
        lines[1] = lines[1].rsplit(",", 1)[0]
    path.write_text("\n".join(lines))
    with pytest.raises(ValueError):
        read_wine(path)
