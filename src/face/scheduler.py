"""Simulation-time brain scheduling; no wall-clock latency claims."""

from __future__ import annotations
from dataclasses import dataclass
from enum import Enum
import math
from .types import Intent


class BrainPhase(str, Enum):
    IDLE = "idle"
    PENDING = "pending"
    READY = "ready"


@dataclass
class BrainRequest:
    identifier: int
    revision: int
    requested_at: float
    apply_at: float
    reasons: tuple[str, ...]


class BrainScheduler:
    def __init__(self, config):
        self.config = config
        self.reset()

    def reset(self):
        self.phase = BrainPhase.IDLE
        self.revision = getattr(self, "revision", -1) + 1
        self.serial = getattr(self, "serial", 0)
        self.request = None
        self.result = None
        self.coalesced = set()
        self.previous_stage = 0
        self.previous_imminent = False
        self.next_summary = 0.0
        self.last_clock = -1.0

    def revise(self):
        self.reset()

    def triggers(self, state, forecast, command, realized):
        c = self.config["runtime"]
        reasons = []
        probability, stage = state[:4].max(-1)
        stage = int(stage)
        if stage != self.previous_stage and float(probability) > c["stage_probability"]:
            reasons.append("stage")
            self.previous_stage = stage
        active = command > c["command_active"]
        if (
            active.any()
            and float((command[active] - realized[active]).abs().mean()) > c["mismatch"]
        ):
            reasons.append("mismatch")
        imminent = float(forecast[204]) < c["imminent_apex"]
        if imminent and not self.previous_imminent:
            reasons.append("imminent_apex")
        self.previous_imminent = imminent
        return reasons

    def poll(self, now, reasons=()):
        if now < self.last_clock:
            raise ValueError("Scheduler time must be monotonic; reset between episodes")
        self.last_clock = now
        reasons = set(reasons)
        if now + 1e-9 >= self.next_summary:
            reasons.add("periodic")
            self.next_summary = now + 1 / self.config["runtime"]["summary_hz"]
        if self.phase != BrainPhase.IDLE:
            self.coalesced.update(reasons)
            return None
        reasons.update(self.coalesced)
        self.coalesced.clear()
        if not reasons:
            return None
        self.serial += 1
        self.request = BrainRequest(
            self.serial,
            self.revision,
            now,
            now + self.config["runtime"]["brain_delay"],
            tuple(sorted(reasons)),
        )
        self.phase = BrainPhase.PENDING
        return self.request

    def complete(self, request, result):
        if (
            self.phase != BrainPhase.PENDING
            or request != self.request
            or request.revision != self.revision
        ):
            return False
        self.result = result
        self.phase = BrainPhase.READY
        return True

    def take_ready(self, now):
        if self.phase != BrainPhase.READY or now + 1e-9 < self.request.apply_at:
            return None
        value = self.result
        self.phase = BrainPhase.IDLE
        self.result = None
        self.request = None
        return value

    def filter_intent(self, current: Intent, target: Intent):
        alpha = 1 - math.exp(
            -1 / self.config["plant"]["hz"] / self.config["runtime"]["intent_tau"]
        )
        return current.filtered(target, alpha)
