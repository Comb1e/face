"""Causal labels and explicitly censored future targets from clean realized controls."""

from __future__ import annotations
from collections import deque
import torch
import torch.nn.functional as F
from .config import GROUPS, EXPRESSION, ASYMMETRY_PAIRS, CONTROLS


def group_activation(a):
    return torch.stack([a[..., list(g)].amax(-1) for g in GROUPS], -1)


def prototypes(device=None):
    rows = [
        dict(mouthSmile=0.8, cheekSquint=0.6),
        dict(browInnerUp=0.7, mouthFrown=0.6, mouthShrugLower=0.4),
        dict(browDown=0.8, eyeSquint=0.3, mouthPress=0.6),
        dict(
            browInnerUp=0.7, browOuterUp=0.5, eyeWide=0.8, mouthStretch=0.5, jawOpen=0.3
        ),
        dict(browInnerUp=0.8, browOuterUp=0.8, eyeWide=0.7, jawOpen=0.6),
        dict(noseSneer=0.7, mouthUpperUp=0.6, browDown=0.3),
    ]
    out = torch.zeros(6, 51, device=device)
    for r, fields in enumerate(rows):
        for name, value in fields.items():
            for i, control in enumerate(CONTROLS):
                if control == name or control in (name + "Left", name + "Right"):
                    out[r, i] = value
    return out


class CausalLabeler:
    def __init__(self, config):
        self.config = config
        self.reset()

    def reset(self):
        self.previous = 0.0
        self.neutral = True
        self.active = torch.zeros(12, dtype=torch.bool)
        n = max(
            1,
            round(
                self.config["labels"]["smoothing_seconds"] * self.config["plant"]["hz"]
            ),
        )
        self.derivatives = deque(maxlen=n)
        self.stages = deque(maxlen=self.config["labels"]["median_frames"])

    def step(self, a):
        if a.shape != (51,):
            raise ValueError("Labeler expects one 51-control frame")
        c = self.config["labels"]
        intensity = float(a[list(EXPRESSION)].norm())
        derivative = (intensity - self.previous) * self.config["plant"]["hz"]
        self.previous = intensity
        self.derivatives.append(derivative)
        self.neutral = intensity < (
            c["neutral_leave"] if self.neutral else c["neutral_enter"]
        )
        d = sum(self.derivatives) / len(self.derivatives)
        raw = (
            0
            if self.neutral
            else (
                1
                if d > c["derivative_threshold"]
                else 3
                if d < -c["derivative_threshold"]
                else 2
            )
        )
        self.stages.append(raw)
        stage = sorted(self.stages)[len(self.stages) // 2]
        group = group_activation(a)
        self.active = torch.where(
            group.cpu() >= c["group_on"],
            True,
            torch.where(group.cpu() < c["group_off"], False, self.active),
        )
        if stage == 0:
            emotion = 0
        else:
            sim = F.cosine_similarity(
                a[list(EXPRESSION)][None, :],
                prototypes(a.device)[:, list(EXPRESSION)],
                dim=-1,
            )
            values, indices = sim.topk(2)
            emotion = (
                int(indices[0]) + 1
                if values[0] >= c["prototype_similarity"]
                and values[0] - values[1] >= c["prototype_margin"]
                else 7
            )
        left, right = zip(*ASYMMETRY_PAIRS)
        asymmetry = (a[list(left)] - a[list(right)]).abs().sum() / (
            torch.maximum(a[list(left)], a[list(right)]).sum() + c["asymmetry_epsilon"]
        )
        return torch.cat(
            (
                F.one_hot(torch.tensor(stage), 4),
                F.one_hot(torch.tensor(emotion), 8),
                self.active.float(),
                asymmetry.cpu()[None],
            )
        ).float()


def labels_for_episode(controls, config, valid=None):
    """Invalid gaps reset causal state and mask all targets crossing the gap."""
    a = controls.detach().cpu().float()
    if a.ndim != 2 or a.shape[1] != 51:
        raise ValueError("Expected [time,51] controls")
    n = len(a)
    valid = torch.ones(n, dtype=torch.bool) if valid is None else valid.cpu().bool()
    labeler = CausalLabeler(config)
    states = []
    for t in range(n):
        if not valid[t]:
            labeler.reset()
        states.append(labeler.step(a[t] if valid[t] else torch.zeros(51)))
    state = torch.stack(states)
    forecast = torch.zeros(n, 217)
    mask = torch.zeros_like(forecast, dtype=torch.bool)
    for h, offset in enumerate(config["labels"]["horizons"]):
        for t in range(max(0, n - offset)):
            if valid[t : t + offset + 1].all():
                forecast[t, h * 51 : (h + 1) * 51] = a[t + offset]
                mask[t, h * 51 : (h + 1) * 51] = True
    group = group_activation(a)
    censored = torch.zeros(n, dtype=torch.bool)
    hz = config["plant"]["hz"]
    for t in range(n):
        end = min(n, t + hz + 1)
        segment = valid[t:end]
        if not valid[t]:
            continue
        apex = (state[t:end, :4].argmax(-1) == 2) & segment
        first = torch.nonzero(apex).flatten()
        if len(first) and segment[: int(first[0]) + 1].all():
            forecast[t, 204] = float(first[0]) / hz
            mask[t, 204] = True
        elif end == t + hz + 1 and segment.all():
            forecast[t, 204] = 1
            mask[t, 204] = True
            censored[t] = True
        if end == t + hz + 1 and segment.all():
            forecast[t, 205:] = group[t:end].amax(0)
            mask[t, 205:] = True
    return {
        "state": state,
        "state_valid": valid,
        "forecast": forecast,
        "forecast_valid": mask,
        "apex_censored": censored,
    }
