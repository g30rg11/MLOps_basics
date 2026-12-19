import argparse
import json
import os
from contextlib import nullcontext
from pathlib import Path

import mlflow
import torch

from mlops_homework.data import make_loader, prepare_wine
from mlops_homework.model import WineClassifier
from mlops_homework.training import evaluate, train_epoch


def run_training(
    epochs: int,
    output_dir: Path,
    seed: int = 42,
    hidden_features: int = 16,
    learning_rate: float = 0.01,
    batch_size: int = 32,
    track: bool = False,
    run_name: str | None = None,
    input_csv: Path | None = None,
) -> dict[str, float | int]:
    """Train on Wine, save results and optionally track with MLflow."""
    if epochs <= 0:
        raise ValueError("epochs must be positive")
    if hidden_features <= 0:
        raise ValueError("hidden_features must be positive")
    if not 0 < learning_rate < float("inf"):
        raise ValueError("learning_rate must be positive and finite")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")

    torch.manual_seed(seed)
    torch.set_num_threads(1)

    data = prepare_wine(seed=seed, input_csv=input_csv)
    train_loader = make_loader(
        data.x_train,
        data.y_train,
        batch_size=batch_size,
        shuffle=True,
        seed=seed,
    )
    test_loader = make_loader(
        data.x_test,
        data.y_test,
        batch_size=batch_size,
        shuffle=False,
    )

    model = WineClassifier(hidden_features=hidden_features)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    if track:
        mlflow.set_tracking_uri(
            os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
        )
        mlflow.set_experiment("wine-classification")

    run_context = mlflow.start_run(run_name=run_name) if track else nullcontext()

    with run_context:
        if track:
            mlflow.log_params(
                {
                    "epochs": epochs,
                    "seed": seed,
                    "hidden_features": hidden_features,
                    "learning_rate": learning_rate,
                    "batch_size": batch_size,
                    "train_samples": len(data.y_train),
                    "test_samples": len(data.y_test),
                    "optimizer": "Adam",
                    "dataset": str(input_csv)
                    if input_csv
                    else "sklearn.datasets.load_wine",
                }
            )

        history: list[dict[str, float | int]] = []
        train_loss = 0.0

        for epoch in range(1, epochs + 1):
            train_loss = train_epoch(model, train_loader, optimizer)
            history.append({"epoch": epoch, "train_loss": train_loss})

            if track:
                mlflow.log_metrics({"train_loss": train_loss}, step=epoch)

        evaluation = evaluate(model, test_loader)
        metrics: dict[str, float | int] = {
            "epochs": epochs,
            "seed": seed,
            "train_samples": len(data.y_train),
            "test_samples": len(data.y_test),
            "train_loss": train_loss,
            "loss": evaluation["loss"],
            "accuracy": evaluation["accuracy"],
        }

        output_dir.mkdir(parents=True, exist_ok=True)

        checkpoint = {
            "model_state": model.state_dict(),
            "hidden_features": hidden_features,
            "mean": data.mean,
            "scale": data.scale,
        }
        model_path = output_dir / "model.pt"
        torch.save(checkpoint, model_path)

        metrics_path = output_dir / "metrics.json"
        metrics_path.write_text(
            json.dumps(metrics, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )

        history_path = output_dir / "history.json"
        history_path.write_text(
            json.dumps(history, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )

        if track:
            mlflow.log_metrics(
                {
                    "test_loss": evaluation["loss"],
                    "test_accuracy": evaluation["accuracy"],
                },
                step=epochs,
            )
            for artifact in (model_path, metrics_path, history_path):
                mlflow.log_artifact(str(artifact))

    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train a small Wine classifier on CPU."
    )
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--hidden-features", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=0.01)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--input-csv", type=Path)
    parser.add_argument("--track", action="store_true")
    parser.add_argument("--run-name", type=str, default=None)
    args = parser.parse_args()

    if args.epochs <= 0:
        parser.error("--epochs must be positive")

    metrics = run_training(
        epochs=args.epochs,
        output_dir=args.output_dir,
        seed=args.seed,
        hidden_features=args.hidden_features,
        learning_rate=args.learning_rate,
        batch_size=args.batch_size,
        track=args.track,
        run_name=args.run_name,
        input_csv=args.input_csv,
    )
    print(json.dumps(metrics, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
