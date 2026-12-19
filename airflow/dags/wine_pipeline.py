"""Manual Wine pipeline for the local Airflow 3 container."""

import json
import os
import shutil
import subprocess
from datetime import UTC, datetime, timedelta
from pathlib import Path
from tempfile import mkdtemp

# Airflow dependencies are installed only in the Compose container.
from airflow.providers.standard.sensors.filesystem import FileSensor  # ty: ignore[unresolved-import]
from airflow.sdk import dag, task  # ty: ignore[unresolved-import]

PYTHON = "/app/.venv/bin/python"
INPUT = Path("/wine/input/wine.csv")


@dag(
    dag_id="wine_pipeline",
    start_date=datetime(2026, 1, 1, tzinfo=UTC),
    schedule=None,
    catchup=False,
    max_active_runs=1,
    default_args={"retries": 1, "retry_delay": timedelta(seconds=20)},
    tags=["wine", "mlops"],
)
def wine_pipeline():
    wait = FileSensor(
        task_id="wait_for_data",
        fs_conn_id="wine_input",
        filepath=INPUT.name,
        mode="reschedule",
        poke_interval=15,
        timeout=600,
        retries=0,
    )

    @task(retries=0)
    def validate_data() -> str:
        # Keep the exact input that this run validated, even if a new CSV arrives.
        folder = Path(mkdtemp(prefix="wine-", dir="/wine/runs"))
        snapshot = folder / INPUT.name
        shutil.copyfile(INPUT, snapshot)
        subprocess.run(
            [PYTHON, "-m", "mlops_homework.wine_csv", "check", snapshot],
            check=True,
        )
        return str(folder)

    @task
    def train_model(folder: str) -> str:
        subprocess.run(
            [
                PYTHON,
                "-m",
                "mlops_homework.train",
                "--input-csv",
                str(Path(folder) / INPUT.name),
                "--epochs",
                os.environ.get("TRAINING_EPOCHS", "20"),
                "--output-dir",
                folder,
            ],
            check=True,
        )
        return folder

    @task
    def export_onnx(folder: str) -> str:
        subprocess.run(
            [
                PYTHON,
                "-m",
                "mlops_homework.export_onnx",
                "--checkpoint",
                str(Path(folder) / "model.pt"),
                "--output",
                str(Path(folder) / "wine.onnx"),
            ],
            check=True,
        )
        return folder

    @task
    def report(folder: str) -> dict:
        run = Path(folder)
        metrics = json.loads((run / "metrics.json").read_text())
        validation = json.loads((run / "wine.validation.json").read_text())
        summary = {
            "folder": folder,
            "accuracy": metrics["accuracy"],
            "loss": metrics["loss"],
            "epochs": metrics["epochs"],
            "onnx_matches": validation["class_predictions_match"],
        }
        print(json.dumps(summary, indent=2))
        return summary

    validated = validate_data()
    wait >> validated
    report(export_onnx(train_model(validated)))


wine_pipeline()
