import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from sklearn.datasets import load_wine

from mlops_homework.inference import load_predictor


def export_checkpoint(
    checkpoint_path: Path,
    output_path: Path,
) -> dict[str, object]:
    """Export a Wine predictor and verify ONNX Runtime predictions."""
    predictor = load_predictor(checkpoint_path)

    features = load_wine().data.astype(np.float64)
    example = torch.from_numpy(features[:5].copy())

    output_path.parent.mkdir(parents=True, exist_ok=True)

    torch.onnx.export(
        predictor,
        (example,),
        str(output_path),
        input_names=["features"],
        output_names=["logits"],
        dynamo=True,
        dynamic_shapes=({0: torch.export.Dim("batch", min=1)},),
        external_data=False,
        opset_version=18,
    )

    # Read through Python to support Unicode file paths.
    model_bytes = output_path.read_bytes()
    onnx_model = onnx.load_model_from_string(model_bytes)
    onnx.checker.check_model(onnx_model)

    session = ort.InferenceSession(
        model_bytes,
        providers=["CPUExecutionProvider"],
    )

    batch_sizes = [1, 8, 36, len(features)]
    max_abs_difference = 0.0

    for batch_size in batch_sizes:
        batch = features[:batch_size].copy()

        with torch.no_grad():
            expected = predictor(torch.from_numpy(batch)).numpy()

        actual = np.asarray(session.run(["logits"], {"features": batch})[0])

        np.testing.assert_allclose(
            actual,
            expected,
            rtol=1e-5,
            atol=1e-5,
        )
        np.testing.assert_array_equal(
            actual.argmax(axis=1),
            expected.argmax(axis=1),
        )

        difference = float(np.max(np.abs(actual - expected)))
        max_abs_difference = max(max_abs_difference, difference)

    report: dict[str, object] = {
        "checkpoint_sha256": hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(),
        "onnx_sha256": hashlib.sha256(model_bytes).hexdigest(),
        "input_name": "features",
        "input_dtype": "float64",
        "input_features": 13,
        "output_name": "logits",
        "output_classes": 3,
        "normalization_included": True,
        "checked_batch_sizes": batch_sizes,
        "max_abs_difference": max_abs_difference,
        "rtol": 1e-5,
        "atol": 1e-5,
        "class_predictions_match": True,
    }

    report_path = output_path.with_suffix(".validation.json")
    report_path.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    print(f"ONNX model: {output_path}")
    print(f"Validation report: {report_path}")
    print(f"Checked batch sizes: {batch_sizes}")
    print(f"Maximum absolute difference: {max_abs_difference:.8g}")
    print("PyTorch and ONNX Runtime predictions match.")

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Export the Wine model to ONNX.")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("outputs/wine/model.pt"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/onnx/wine.onnx"),
    )
    args = parser.parse_args()

    export_checkpoint(
        checkpoint_path=args.checkpoint,
        output_path=args.output,
    )


if __name__ == "__main__":
    main()
