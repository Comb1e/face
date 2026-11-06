"""Causal labels and explicitly censored future targets from clean realized controls.

History-dependent labels are unknown after every reset (episode start or an
invalid gap) until their own history exists; ``state_valid`` masks each field.
"""

from __future__ import annotations
from collections import deque
from enum import Enum
from functools import lru_cache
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
    return _prototypes().to(device, copy=True)


@lru_cache(maxsize=1)
def _prototypes():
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
    out = torch.zeros(6, 51)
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

    def stage_step(self, intensity):
        """Scalar stage machine for one valid frame: (median stage, known)."""
        c = self.config["labels"]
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
        return sorted(self.stages)[len(self.stages) // 2], stage_known

    def step(self, a):
        """One frame's [25] labels and their [25] validity."""
        if a.shape != (51,):
            raise ValueError("Labeler expects one 51-control frame")
        c = self.config["labels"]
        intensity, similarity, asymmetry = frame_terms(a[None], self.config)
        stage, stage_known = self.stage_step(float(intensity[0]))
        group = group_activation(a).cpu()
        on, off = group >= c["group_on"], group < c["group_off"]
        self.active = torch.where(on, True, torch.where(off, False, self.active))
        # A flag is unknown until its group leaves the hysteresis band once.
        self.flags_known |= on | off
        stage = torch.tensor([stage])
        state = assemble_state(
            stage, emotions(stage, similarity, c), self.active[None], asymmetry
        )[0]
        valid = torch.ones(25, dtype=torch.bool)
        # Emotion is defined through the stage, so it shares stage validity.
        valid[STAGE] = valid[EMOTION] = stage_known
        valid[FLAGS] = self.flags_known
        return state, valid


def frame_terms(a, config):
    """History-free [T] intensity, [T,6] prototype similarity, [T] asymmetry."""
    expression = a[:, list(EXPRESSION)]
    similarity = F.cosine_similarity(
        expression[:, None], prototypes(a.device)[None, :, list(EXPRESSION)], dim=-1
    )
    left, right = map(list, zip(*ASYMMETRY_PAIRS))
    asymmetry = (a[:, left] - a[:, right]).abs().sum(-1) / (
        torch.maximum(a[:, left], a[:, right]).sum(-1)
        + config["labels"]["asymmetry_epsilon"]
    )
    return expression.norm(dim=-1), similarity, asymmetry


def emotions(stage, similarity, c):
    values, indices = similarity.topk(2, dim=-1)
    matched = (values[:, 0] >= c["prototype_similarity"]) & (
        values[:, 0] - values[:, 1] >= c["prototype_margin"]
    )
    return torch.where(stage == 0, 0, torch.where(matched, indices[:, 0] + 1, 7)).long()


def assemble_state(stage, emotion, active, asymmetry):
    return torch.cat(
        (
            F.one_hot(stage.long(), 4),
            F.one_hot(emotion, 8),
            active.float(),
            asymmetry.cpu()[:, None],
        ),
        -1,
    ).float()


def labels_for_episode(controls, config, valid=None, stages=None):
    """Invalid gaps reset causal state and mask all targets crossing the gap.

    ``state_valid`` is a per-field [T,25] mask: invalid frames mask everything,
    and history-dependent fields stay masked until known after each reset.
    ``stages`` optionally reuses a stored ``stage_track`` result.
    """
    a, valid = _inputs(controls, valid)
    state, state_valid = causal_states(a, config, valid, stages)
    return {
        "state": state,
        "state_valid": state_valid,
        **forecast_targets(a, valid, state, state_valid, config),
    }


def _inputs(controls, valid):
    a = controls.detach().cpu().float()
    if a.ndim != 2 or a.shape[1] != 51:
        raise ValueError("Expected [time,51] controls")
    if not len(a):
        raise ValueError("Labels require at least one frame")
    n = len(a)
    valid = torch.ones(n, dtype=torch.bool) if valid is None else valid.cpu().bool()
    return a, valid


def stage_track(controls, config, valid=None):
    """The only sequential label state: [T] median stage and [T] stage knowledge."""
    a, valid = _inputs(controls, valid)
    intensity = frame_terms(a, config)[0]
    labeler = CausalLabeler(config)
    stages, known = [0] * len(a), [False] * len(a)
    for t, (x, ok) in enumerate(zip(intensity.tolist(), valid.tolist())):
        if not ok:
            # The invalid frame itself is masked; history restarts after it.
            labeler.reset()
            continue
        stages[t], known[t] = labeler.stage_step(x)
    return torch.tensor(stages), torch.tensor(known)


def causal_flags(controls, config, valid=None):
    """[T,12] hysteresis flags and knowledge: the ``on`` value at the last
    decisive frame since the latest reset, unknown before any decisive frame."""
    a, valid = _inputs(controls, valid)
    c = config["labels"]
    group = group_activation(a)
    on = group >= c["group_on"]
    decisive = (on | (group < c["group_off"])) & valid[:, None]
    index = torch.arange(len(a))
    reset = torch.where(valid, -1, index).cummax(0).values
    last = torch.where(decisive, index[:, None], -1).cummax(0).values
    known = last > reset[:, None]
    return known & on.gather(0, last.clamp_min(0)), known


def causal_states(controls, config, valid=None, stages=None):
    """[T,25] causal states and per-field validity, equal to stepping CausalLabeler."""
    a, valid = _inputs(controls, valid)
    stage, stage_known = stages if stages is not None else stage_track(a, config, valid)
    stage, stage_known = stage.long(), stage_known.bool() & valid
    _, similarity, asymmetry = frame_terms(a, config)
    active, flags_known = causal_flags(a, config, valid)
    state = assemble_state(
        stage, emotions(stage, similarity, config["labels"]), active, asymmetry
    )
    fields = torch.ones(len(a), 25, dtype=torch.bool)
    fields[:, STAGE] = fields[:, EMOTION] = stage_known[:, None]
    fields[:, FLAGS] = flags_known
    state[~valid] = 0
    fields[~valid] = False
    return state, fields


def _run_end(mask):
    """Exclusive end of the run of True values starting at each index (t if False)."""
    n = len(mask)
    index = torch.arange(n)
    stops = torch.where(mask, torch.full_like(index, n), index)
    return stops.flip(0).cummin(0).values.flip(0)


def forecast_targets(controls, valid, state, state_valid, config):
    """Vectorized future targets; never crosses an invalid frame or episode end."""
    a, valid = _inputs(controls, valid)
    n = len(a)
    hz = config["plant"]["hz"]
    index = torch.arange(n)
    valid_end = _run_end(valid)
    forecast = torch.zeros(n, 217)
    mask = torch.zeros_like(forecast, dtype=torch.bool)
    for h, offset in enumerate(config["labels"]["horizons"]):
        ok = (index + offset < n) & (valid_end > index + offset)
        rows = index[ok]
        forecast[rows, h * 51 : (h + 1) * 51] = a[rows + offset]
        mask[rows, h * 51 : (h + 1) * 51] = True
    # Time to apex needs known stages from t through the apex or horizon.
    known = valid & state_valid[:, STAGE.start]
    known_end = _run_end(known)
    apex = (state[:, STAGE].argmax(-1) == 2) & known
    next_apex = torch.where(apex, index, torch.full_like(index, n))
    next_apex = next_apex.flip(0).cummin(0).values.flip(0)
    full = index + hz + 1 <= n
    found = valid & (next_apex <= index + hz) & (next_apex < known_end)
    censored = valid & ~found & full & (known_end >= index + hz + 1)
    forecast[found, 204] = (next_apex[found] - index[found]).float() / hz
    forecast[censored, 204] = 1
    mask[:, 204] = found | censored
    peaks = valid & full & (valid_end >= index + hz + 1)
    if peaks.any():
        group = group_activation(a)
        windows = group.unfold(0, hz + 1, 1).amax(-1)
        rows = index[peaks]
        forecast[rows, 205:] = windows[rows]
        mask[rows, 205:] = True
    return {"forecast": forecast, "forecast_valid": mask, "apex_censored": censored}
