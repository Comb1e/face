"""Exact zero-order-hold oscillator updates (stable even above the tick Nyquist rate)."""

from __future__ import annotations
import math
import torch
from torch import nn
from .config import ASYMMETRY_PAIRS, GROUPS, fingerprint
from .types import OscillatorState, PlantState, Observation


def oscillator_step(state: OscillatorState, target, frequency_hz, damping, dt):
    w = torch.as_tensor(frequency_hz, device=target.device, dtype=target.dtype) * (
        2 * math.pi
    )
    z = torch.as_tensor(damping, device=target.device, dtype=target.dtype)
    wd = w * (1 - z * z).sqrt()
    decay = torch.exp(-z * w * dt)
    cos, sin = torch.cos(wd * dt), torch.sin(wd * dt)
    error = state.position - target
    pos = target + decay * (
        (cos + z * w * sin / wd) * error + sin / wd * state.velocity
    )
    vel = decay * (
        -w * w * sin / wd * error + (cos - z * w * sin / wd) * state.velocity
    )
    return OscillatorState(pos, vel)


class ActuationPlant(nn.Module):
    """Actuation and tissue state are explicit, making reset and BPTT predictable."""

    def __init__(self, config, geometry=None):
        super().__init__()
        self.config = config
        self.geometry = geometry
        p = config["plant"]
        if (
            geometry is not None
            and geometry.metadata["calibrated"]
            and fingerprint(p) != fingerprint(geometry.metadata["config"]["plant"])
        ):
            raise ValueError(
                "Plant configuration changed; recalibrate the rig before simulation or training"
            )
        coupling = torch.eye(51)
        for ids in GROUPS:
            for i in ids:
                for j in ids:
                    if i != j:
                        coupling[i, j] = p["coupling"] / max(len(ids) - 1, 1)
        self.register_buffer("coupling", coupling)
        gain = torch.ones(51)
        for left, right in ASYMMETRY_PAIRS:
            gain[left] += p["asymmetry"]
            gain[right] -= p["asymmetry"]
        self.register_buffer("gain", gain)

    def reset(self, batch=1, device=None):
        device = device or self.coupling.device
        z = torch.zeros(batch, 51, device=device)
        tissue = None
        if self.geometry is not None:
            v = self.geometry.neutral.expand(batch, -1, -1)
            tissue = OscillatorState(torch.zeros_like(v), torch.zeros_like(v))
        return PlantState(OscillatorState(z, z.clone()), tissue, z.clone(), z.clone())

    def step(
        self,
        command,
        state,
        *,
        generator=None,
        observation_noise=True,
        disturbance=None,
        shared_noise=False,
    ):
        p = self.config["plant"]
        dt = 1 / p["hz"]
        if command.shape[-1] != 51 or not torch.isfinite(command).all():
            raise ValueError("command must contain 51 finite controls")
        # Neural commands may be BF16; integrate physics in the plant's FP32 dtype.
        command = command.to(self.coupling.dtype).clamp(0, 1)
        target = (command @ self.coupling.T * self.gain).clamp(0, 1)
        if disturbance is not None:
            target = (target + disturbance).clamp(0, 1)
        if p["actuator_noise"]:
            noise_shape = (1, 51) if shared_noise else target.shape
            target = (
                target
                + torch.randn(noise_shape, generator=generator, device=target.device)
                * p["actuator_noise"]
            ).clamp(0, 1)
        actuator = oscillator_step(
            state.actuator, target, p["frequency_hz"], p["damping"], dt
        )
        pos = actuator.position.clamp(0, 1)
        vel = torch.where(
            pos == actuator.position, actuator.velocity, torch.zeros_like(pos)
        )
        actuator = OscillatorState(pos, vel)
        observed = pos
        if observation_noise and p["observation_noise"]:
            noise_shape = (1, 51) if shared_noise else pos.shape
            observed = (
                pos
                + torch.randn(noise_shape, generator=generator, device=pos.device)
                * p["observation_noise"]
            ).clamp(0, 1)
        velocity = (observed - state.previous_observation) / dt
        vertices = None
        tissue = state.tissue
        if self.geometry is not None:
            blend = self.geometry.blend(pos)
            frequencies = torch.as_tensor(p["patch_frequency_hz"], device=pos.device)[
                self.geometry.patch_ids.clamp_min(0)
            ]
            tissue = oscillator_step(
                tissue,
                blend - self.geometry.neutral,
                frequencies[None, :, None],
                p["patch_damping"],
                dt,
            )
            # Eyeballs are rigid, not soft tissue. Non-face vertices are pinned to blend.
            skin = self.geometry.patch_ids >= 0
            vertices = self.geometry.neutral + torch.where(
                skin[None, :, None], tissue.position, blend - self.geometry.neutral
            )
            pca, strain = self.geometry.features(vertices)
        else:
            raise RuntimeError(
                "A calibrated FLAME rig is required for 201-dimensional observations; use actuator_step_only for numerical control checks"
            )
        features = torch.cat(
            (observed, velocity, state.previous_command, pca, strain), -1
        )
        obs = Observation(features, observed, pos, pca, strain, vertices)
        return PlantState(actuator, tissue, command, observed, state.tick + 1), obs

    def actuator_step_only(self, command, oscillator):
        """Numerical actuator diagnostic; never substitutes for mesh observations."""
        command = command.to(self.coupling.dtype).clamp(0, 1)
        target = (command @ self.coupling.T * self.gain).clamp(0, 1)
        result = oscillator_step(
            oscillator,
            target,
            self.config["plant"]["frequency_hz"],
            self.config["plant"]["damping"],
            1 / self.config["plant"]["hz"],
        )
        pos = result.position.clamp(0, 1)
        return OscillatorState(
            pos,
            torch.where(pos == result.position, result.velocity, torch.zeros_like(pos)),
        )


def detach_state(state):
    def osc(x):
        return (
            None
            if x is None
            else OscillatorState(x.position.detach(), x.velocity.detach())
        )

    return PlantState(
        osc(state.actuator),
        osc(state.tissue),
        state.previous_command.detach(),
        state.previous_observation.detach(),
        state.tick,
    )
