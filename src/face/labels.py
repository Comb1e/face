"""Causal labels and explicitly censored future targets from clean realized controls.

History-dependent labels are unknown after every reset (episode start or an
invalid gap) until their own history exists; ``state_valid`` masks each field.
"""

from __future__ import annotations
from collections import deque
from enum import Enum
import torch
import torch.nn.functional as F
from .config import GROUPS, EXPRESSION, ASYMMETRY_PAIRS, CONTROLS

STAGE = slice(0, 4)
EMOTION = slice(4, 12)
FLAGS = slice(12, 24)
ASYMMETRY = 24


class Warmup(Enum):
    """Raw-stage knowledge after a reset (episode start or an invalid gap).

    BRANCH_UNKNOWN: intensity has stayed inside the neutral hysteresis band,
    so whether the face is neutral depends on unobserved history.
    NEUTRAL_ONLY: the branch is known, but the derivative window still lacks
    post-reset differences; only neutral frames have a known raw stage.
    KNOWN: every raw stage follows from observed history.
    A median stage is known once its whole window holds known raw stages.
    """

    BRANCH_UNKNOWN = "branch_unknown"
    NEUTRAL_ONLY = "neutral_only"
    KNOWN = "known"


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
        self.previous = None
        self.neutral = True
        self.active = torch.zeros(12, dtype=torch.bool)
        self.flags_known = torch.zeros(12, dtype=torch.bool)
        self.warmup = Warmup.BRANCH_UNKNOWN
        n = max(
            1,
            round(
                self.config["labels"]["smoothing_seconds"] * self.config["plant"]["hz"]
            ),
        )
        self.derivatives = deque(maxlen=n)
        self.stages = deque(maxlen=self.config["labels"]["median_frames"])
        self.raw_known = deque(maxlen=self.config["labels"]["median_frames"])

    def advance(self, intensity):
        """Warm-up transitions; the labeler never returns to an earlier state."""
        c = self.config["labels"]
        inside = c["neutral_enter"] <= intensity < c["neutral_leave"]
        if self.warmup is Warmup.BRANCH_UNKNOWN and not inside:
            self.warmup = Warmup.NEUTRAL_ONLY
        full = len(self.derivatives) == self.derivatives.maxlen
        if self.warmup is Warmup.NEUTRAL_ONLY and full:
            self.warmup = Warmup.KNOWN

    def step(self, a):
        """One frame's [25] labels and their [25] validity."""
        if a.shape != (51,):
            raise ValueError("Labeler expects one 51-control frame")
        c = self.config["labels"]
        intensity = float(a[list(EXPRESSION)].norm())
        if self.previous is not None:
            self.derivatives.append(
                (intensity - self.previous) * self.config["plant"]["hz"]
            )
        self.previous = intensity
        self.neutral = intensity < (
            c["neutral_leave"] if self.neutral else c["neutral_enter"]
        )
        self.advance(intensity)
        d = sum(self.derivatives) / max(len(self.derivatives), 1)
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
        self.raw_known.append(
            self.warmup is Warmup.KNOWN
            or (self.warmup is Warmup.NEUTRAL_ONLY and self.neutral)
        )
        stage_known = len(self.raw_known) == self.raw_known.maxlen and all(
            self.raw_known
        )
        stage = sorted(self.stages)[len(self.stages) // 2]
        group = group_activation(a).cpu()
        on, off = group >= c["group_on"], group < c["group_off"]
        self.active = torch.where(on, True, torch.where(off, False, self.active))
        # A flag is unknown until its group leaves the hysteresis band once.
        self.flags_known |= on | off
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
        state = torch.cat(
            (
                F.one_hot(torch.tensor(stage), 4),
                F.one_hot(torch.tensor(emotion), 8),
                self.active.float(),
                asymmetry.cpu()[None],
            )
        ).float()
        valid = torch.ones(25, dtype=torch.bool)
        # Emotion is defined through the stage, so it shares stage validity.
        valid[STAGE] = valid[EMOTION] = stage_known
        valid[FLAGS] = self.flags_known
        return state, valid


def labels_for_episode(controls, config, valid=None):
    """Invalid gaps reset causal state and mask all targets crossing the gap.

    ``state_valid`` is a per-field [T,25] mask: invalid frames mask everything,
    and history-dependent fields stay masked until known after each reset.
    """
    a = controls.detach().cpu().float()
    if a.ndim != 2 or a.shape[1] != 51:
        raise ValueError("Expected [time,51] controls")
    n = len(a)
    valid = torch.ones(n, dtype=torch.bool) if valid is None else valid.cpu().bool()
    labeler = CausalLabeler(config)
    states, fields = [], []
    for t in range(n):
        if not valid[t]:
            # The invalid frame itself is masked; history restarts after it.
            labeler.reset()
            states.append(torch.zeros(25))
            fields.append(torch.zeros(25, dtype=torch.bool))
            continue
        state, known = labeler.step(a[t])
        states.append(state)
        fields.append(known)
    if not n:
        raise ValueError("Labels require at least one frame")
    state = torch.stack(states)
    state_valid = torch.stack(fields)
    stage_known = state_valid[:, STAGE.start]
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
        # Time to apex needs known stages from t through the apex or horizon.
        known = segment & stage_known[t:end]
        apex = (state[t:end, STAGE].argmax(-1) == 2) & known
        first = torch.nonzero(apex).flatten()
        if len(first) and known[: int(first[0]) + 1].all():
            forecast[t, 204] = float(first[0]) / hz
            mask[t, 204] = True
        elif end == t + hz + 1 and known.all():
            forecast[t, 204] = 1
            mask[t, 204] = True
            censored[t] = True
        if end == t + hz + 1 and segment.all():
            forecast[t, 205:] = group[t:end].amax(0)
            mask[t, 205:] = True
    return {
        "state": state,
        "state_valid": state_valid,
        "forecast": forecast,
        "forecast_valid": mask,
        "apex_censored": censored,
    }
