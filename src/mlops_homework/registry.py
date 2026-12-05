import argparse
import hashlib
import os
from pathlib import Path

import mlflow
import mlflow.pytorch
import torch
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient
from sklearn.datasets import load_wine

from mlops_homework.inference import load_predictor


def register_checkpoint(
    checkpoint_path: Path,
    model_name: str = "wine-classifier",
    alias: str = "champion",
) -> str:
    """Register a checkpoint and verify loading from the registry."""
    predictor = load_predictor(checkpoint_path)

    example = load_wine().data[:5]
    inputs = torch.tensor(example, dtype=torch.float64)

    with torch.no_grad():
        expected = predictor(inputs)

    signature = infer_signature(example, expected.numpy())
    checkpoint_hash = hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()

    mlflow.set_tracking_uri(
        os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
    )
    mlflow.set_experiment("wine-classification")

    with mlflow.start_run(run_name="register-wine"):
        mlflow.set_tags(
            {
                "task": "model-registration",
                "checkpoint_sha256": checkpoint_hash,
            }
        )
        mlflow.log_param(
            "hidden_features",
            predictor.classifier.block.linear.out_features,
        )

        info = mlflow.pytorch.log_model(
            pytorch_model=predictor,
            name="wine-predictor",
            signature=signature,
            input_example=example,
            code_paths=["src/mlops_homework"],
            serialization_format="pt2",
        )

        version = mlflow.register_model(
            model_uri=info.model_uri,
            name=model_name,
        )

        version_uri = f"models:/{model_name}/{version.version}"
        restored = mlflow.pytorch.load_model(version_uri)

        with torch.no_grad():
            actual = restored(inputs)

        torch.testing.assert_close(actual, expected)

        client = MlflowClient()
        client.set_registered_model_alias(
            name=model_name,
            alias=alias,
            version=version.version,
        )

        alias_uri = f"models:/{model_name}@{alias}"
        alias_model = mlflow.pytorch.load_model(alias_uri)

        with torch.no_grad():
            alias_predictions = alias_model(inputs)

        torch.testing.assert_close(alias_predictions, expected)

    print(f"Registered model: {model_name}")
    print(f"Version: {version.version}")
    print(f"Alias: {alias}")
    print(f"Model URI: {alias_uri}")
    print("Predictions match after loading from the registry.")
    return str(version.version)


def main() -> None:
    parser = argparse.ArgumentParser(description="Register a Wine model.")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("outputs/wine/model.pt"),
    )
    parser.add_argument("--name", default="wine-classifier")
    parser.add_argument("--alias", default="champion")
    args = parser.parse_args()

    register_checkpoint(
        checkpoint_path=args.checkpoint,
        model_name=args.name,
        alias=args.alias,
    )


if __name__ == "__main__":
    main()
