"""Verify reloading a saved toy segmentation checkpoint on CPU."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from src.models.toy_segmentation import ToySegmentationModel


def _find_latest_toy_checkpoint(results_dir: Path) -> Path:
    candidates = sorted(results_dir.glob("toy_*/checkpoint.pt"))
    if not candidates:
        raise FileNotFoundError(
            f"No toy checkpoints found under {results_dir}. Run `python -m src.training.train_toy` first."
        )
    return candidates[-1]


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify loading a saved toy checkpoint.")
    parser.add_argument("--checkpoint", type=Path, default=None)
    args = parser.parse_args()

    checkpoint_path = args.checkpoint or _find_latest_toy_checkpoint(Path("results"))

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    model = ToySegmentationModel(in_channels=3)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    images = torch.rand(4, 3, 32, 32)
    with torch.no_grad():
        predictions = model(images)

    print(f"Checkpoint loaded successfully from: {checkpoint_path}")
    print("Saved epoch:", checkpoint["epoch"])
    print("Saved seed:", checkpoint["seed"])
    print("Input shape:", images.shape)
    print("Output shape:", predictions.shape)


if __name__ == "__main__":
    main()
