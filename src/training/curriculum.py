"""Weak-Plume Curriculum Learning (SW-CL) scheduler for STARCOP training.

Implements Methodology 2 (emission-rate / difficulty-aware curriculum):
- Phase 1 (warmup): emphasizes strong/high-SNR plumes + no_plume background scenes
  so the segmentation backbone stabilizes on clear plume morphology.
- Phase 2 (progressive ramp): smoothly unlocks harder weak plumes ordered by their
  verified difficulty_score (from qplume or documented area/mag1c proxy) and
  applies inverse-frequency emphasis to weak plumes so they are not dominated
  by strong-plume gradients.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import torch
from torch.utils.data import WeightedRandomSampler


@dataclass
class CurriculumConfig:
    enabled: bool = True
    warmup_fraction: float = 0.30
    weak_sample_weight: float = 2.0
    strong_sample_weight: float = 1.0
    background_sample_weight: float = 0.8
    min_weak_prob_warmup: float = 0.05


class WeakPlumeCurriculumScheduler:
    """Produces deterministic per-epoch samplers and logs curriculum progression."""

    def __init__(
        self,
        plume_strengths: Sequence[str],
        difficulty_scores: Sequence[float],
        config: CurriculumConfig,
    ) -> None:
        if len(plume_strengths) != len(difficulty_scores):
            raise ValueError("plume_strengths and difficulty_scores must have equal length.")
        self.strengths = [str(s) for s in plume_strengths]
        self.difficulties = np.asarray(difficulty_scores, dtype=np.float64)
        self.config = config
        self.history: list[dict[str, Any]] = []

    def compute_epoch_weights(self, epoch: int, total_epochs: int) -> tuple[np.ndarray, dict[str, Any]]:
        """Return per-sample sampling weights for a 0-indexed epoch."""
        n = len(self.strengths)
        progress = (epoch + 1) / max(total_epochs, 1)

        if not self.config.enabled:
            # Static ablation mode: same weak/strong/background weights from epoch 0,
            # no progressive difficulty gating.
            weights = np.array(
                [
                    self.config.weak_sample_weight
                    if s == "weak"
                    else (
                        self.config.strong_sample_weight
                        if s == "strong"
                        else self.config.background_sample_weight
                    )
                    for s in self.strengths
                ],
                dtype=np.float64,
            )
            info = {
                "epoch": epoch + 1,
                "phase": "static_ablation",
                "difficulty_ceiling": 1.0,
                "weak_weight_scale": 1.0,
                "active_weak_count": sum(1 for s in self.strengths if s == "weak"),
                "active_strong_count": sum(1 for s in self.strengths if s == "strong"),
                "active_bg_count": sum(1 for s in self.strengths if s == "no_plume"),
            }
            return weights, info

        warmup = self.config.warmup_fraction
        if progress <= warmup:
            phase = "phase1_strong_warmup"
            ramp = 0.0
            difficulty_ceiling = 0.35
        else:
            phase = "phase2_weak_curriculum"
            ramp = min(1.0, (progress - warmup) / max(1.0 - warmup, 1e-6))
            # Smoothly expand difficulty ceiling from 0.35 -> 1.0 across Phase 2
            difficulty_ceiling = 0.35 + 0.65 * ramp

        weights = np.zeros(n, dtype=np.float64)
        active_weak = 0
        for i, (strength, diff) in enumerate(zip(self.strengths, self.difficulties)):
            if strength == "strong":
                weights[i] = self.config.strong_sample_weight
            elif strength == "no_plume":
                weights[i] = self.config.background_sample_weight
            else:
                # Weak plume: gated by difficulty ceiling and ramped smoothly
                if diff <= difficulty_ceiling:
                    scale = self.config.min_weak_prob_warmup + (
                        1.0 - self.config.min_weak_prob_warmup
                    ) * ramp
                    weights[i] = self.config.weak_sample_weight * scale
                    active_weak += 1
                else:
                    weights[i] = self.config.min_weak_prob_warmup * 0.25

        # Fallback safety: never allow all-zero weights
        if weights.sum() <= 0:
            weights[:] = 1.0

        info = {
            "epoch": epoch + 1,
            "phase": phase,
            "difficulty_ceiling": round(float(difficulty_ceiling), 4),
            "weak_weight_scale": round(float(ramp), 4),
            "active_weak_count": int(active_weak),
            "active_strong_count": sum(1 for s in self.strengths if s == "strong"),
            "active_bg_count": sum(1 for s in self.strengths if s == "no_plume"),
        }
        return weights, info

    def build_sampler(
        self,
        epoch: int,
        total_epochs: int,
        seed: int,
    ) -> WeightedRandomSampler:
        """Create a deterministic WeightedRandomSampler for the given epoch."""
        weights, info = self.compute_epoch_weights(epoch=epoch, total_epochs=total_epochs)
        self.history.append(info)
        gen = torch.Generator()
        gen.manual_seed(int(seed) + epoch * 997)
        return WeightedRandomSampler(
            weights=torch.as_tensor(weights, dtype=torch.double),
            num_samples=len(weights),
            replacement=True,
            generator=gen,
        )
