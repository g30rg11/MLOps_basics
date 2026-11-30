import argparse
import json
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile, record_function

from mlops_homework.data import make_loader, prepare_wine
from mlops_homework.model import WineClassifier
from mlops_homework.training import train_epoch


def profile_training(output_dir: Path, epochs: int = 3) -> None:
    """Profile CPU training after one warm-up epoch."""
    if epochs <= 0:
        raise ValueError("epochs must be positive")

    torch.manual_seed(42)
    torch.set_num_threads(1)

    data = prepare_wine(seed=42)
    loader = make_loader(
        data.x_train,
        data.y_train,
        batch_size=32,
        shuffle=True,
        seed=42,
    )
    model = WineClassifier(hidden_features=32)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

    # Warm up PyTorch and initialize optimizer state.
    train_epoch(model, loader, optimizer)
    optimizer.zero_grad(set_to_none=True)

    losses: list[float] = []

    with profile(
        activities=[ProfilerActivity.CPU],
        record_shapes=True,
        profile_memory=True,
    ) as profiler:
        for _ in range(epochs):
            with record_function("wine_train_epoch"):
                loss = train_epoch(model, loader, optimizer)
            losses.append(loss)
            profiler.step()

    output_dir.mkdir(parents=True, exist_ok=True)

    averages = profiler.key_averages()
    time_table = averages.table(
        sort_by="self_cpu_time_total",
        row_limit=20,
    )
    memory_table = averages.table(
        sort_by="self_cpu_memory_usage",
        row_limit=20,
    )

    (output_dir / "cpu_time.txt").write_text(time_table, encoding="utf-8")
    (output_dir / "cpu_memory.txt").write_text(memory_table, encoding="utf-8")
    profiler.export_chrome_trace(
        str(output_dir / "trace.json"),
        use_python_export=True,
    )

    gradient_norms: dict[str, float] = {}
    for name, parameter in model.named_parameters():
        gradient = parameter.grad
        if gradient is not None:
            gradient_norms[name] = gradient.norm().item()

    summary = {
        "seed": 42,
        "hidden_features": 32,
        "learning_rate": 0.01,
        "batch_size": 32,
        "warmup_epochs": 1,
        "profiled_epochs": epochs,
        "train_losses": losses,
        "last_batch_gradient_norms": gradient_norms,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    print(time_table)
    print(f"\nReports saved to: {output_dir.resolve()}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Profile Wine training.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/profiling"),
    )
    parser.add_argument("--epochs", type=int, default=3)
    args = parser.parse_args()
    profile_training(output_dir=args.output_dir, epochs=args.epochs)


if __name__ == "__main__":
    main()
