from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum
from typing import Any
import torch
from .config import GROUP_INDEX


class TrainMode(str, Enum):
    SENSING = "sensing"
    CONTROL = "control"
    ALIGNMENT = "alignment"
    REGULATION = "regulation"
    JOINT = "joint"


@dataclass
class OscillatorState:
    position: torch.Tensor
    velocity: torch.Tensor


@dataclass
class PlantState:
    actuator: OscillatorState
    tissue: OscillatorState | None
    previous_command: torch.Tensor
    previous_observation: torch.Tensor
    tick: int = 0


@dataclass
class Observation:
    features: torch.Tensor
    controls: torch.Tensor
    clean_controls: torch.Tensor
    pca: torch.Tensor
    strain: torch.Tensor
    vertices: torch.Tensor | None


@dataclass
class Intent:
    z: torch.Tensor
    language: torch.Tensor
    gains: torch.Tensor

    @classmethod
    def neutral(cls, batch: int, device=None, dtype=torch.float32):
        return cls(
            torch.zeros(batch, 96, device=device, dtype=dtype),
            torch.ones(batch, 1, device=device, dtype=dtype),
            torch.ones(batch, 12, device=device, dtype=dtype),
        )

    def command(self, target):
        return (target * self.gains[..., list(GROUP_INDEX)]).clamp(0, 1)

    def filtered(self, target: Intent, alpha: float):
        return Intent(
            *(a + alpha * (b - a) for a, b in zip(self.values(), target.values()))
        )

    def values(self):
        return self.z, self.language, self.gains


@dataclass
class Prediction:
    expression: torch.Tensor
    state_logits: torch.Tensor
    forecast: torch.Tensor
    next_state: torch.Tensor
    hidden: torch.Tensor

    @property
    def state(self):
        x = self.state_logits
        return torch.cat(
            (x[..., :4].softmax(-1), x[..., 4:12].softmax(-1), x[..., 12:].sigmoid()),
            -1,
        )


@dataclass
class Episode:
    identifier: str
    split: str
    arrays: dict[str, torch.Tensor]
    text: list[dict[str, Any]]
    self_reports: list[dict[str, Any]]
    metadata: dict[str, Any]
    # Stored derivations of the arrays (for example a replay-store stage track).
    derived: dict[str, Any] = field(default_factory=dict)
