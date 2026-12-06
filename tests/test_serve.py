from pathlib import Path

import numpy as np
import onnxruntime as ort
import pytest
from fastapi.testclient import TestClient

from mlops_homework.export_onnx import export_checkpoint
from mlops_homework.serve import create_app
from mlops_homework.train import run_training

pytestmark = pytest.mark.integration

WINE_SAMPLE = [
    14.23,
    1.71,
    2.43,
    15.6,
    127,
    2.8,
    3.06,
    0.28,
    2.29,
    5.64,
    1.04,
    3.92,
    1065,
]


@pytest.fixture(autouse=True)
def clear_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("API_KEY", raising=False)


@pytest.fixture(scope="module")
def model_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    directory = tmp_path_factory.mktemp("serve")
    run_training(
        epochs=2,
        output_dir=directory,
        hidden_features=8,
        track=False,
    )
    path = directory / "wine.onnx"
    export_checkpoint(directory / "model.pt", path)
    return path


def test_health_reports_ready_model(
    model_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("APP_VERSION", "test-version")

    with TestClient(create_app(model_path)) as client:
        response = client.get("/health")

    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["version"] == "test-version"
    assert payload["hostname"]


def test_predict_matches_onnx_runtime(model_path: Path) -> None:
    features = np.asarray(
        [WINE_SAMPLE, [value * 0.95 for value in WINE_SAMPLE]],
        dtype=np.float64,
    )
    session = ort.InferenceSession(
        model_path.read_bytes(),
        providers=["CPUExecutionProvider"],
    )
    expected = np.asarray(session.run(["logits"], {"features": features})[0])

    with TestClient(create_app(model_path)) as client:
        response = client.post(
            "/predict",
            json={"features": features.tolist()},
        )

    assert response.status_code == 200
    payload = response.json()
    actual = np.asarray(payload["logits"])
    assert actual.shape == (2, 3)
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)
    assert payload["predictions"] == expected.argmax(axis=1).tolist()


@pytest.mark.parametrize(
    "features",
    [
        [],
        [[1.0] * 12],
        [[1.0] * 14],
        [["invalid"] * 13],
    ],
    ids=["empty-batch", "too-few-features", "too-many-features", "not-numeric"],
)
def test_predict_rejects_invalid_input(
    model_path: Path,
    features: list[list[float | str]],
) -> None:
    with TestClient(create_app(model_path)) as client:
        response = client.post("/predict", json={"features": features})

    assert response.status_code == 422


@pytest.mark.parametrize(
    ("provided_key", "expected_status"),
    [
        (None, 401),
        ("wrong-key", 401),
        ("test-only-key", 200),
    ],
    ids=["missing-key", "wrong-key", "correct-key"],
)
def test_predict_checks_api_key(
    model_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    provided_key: str | None,
    expected_status: int,
) -> None:
    monkeypatch.setenv("API_KEY", "test-only-key")
    headers = {"X-API-Key": provided_key} if provided_key is not None else {}

    with TestClient(create_app(model_path)) as client:
        response = client.post(
            "/predict",
            json={"features": [WINE_SAMPLE]},
            headers=headers,
        )

    assert response.status_code == expected_status
    if expected_status == 200:
        assert len(response.json()["predictions"]) == 1
    else:
        assert response.json()["detail"] == "Missing or invalid API key"


def test_health_does_not_require_api_key(
    model_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("API_KEY", "test-only-key")

    with TestClient(create_app(model_path)) as client:
        response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"
