"""Compile paired reflex and mask supervision from existing 60 Hz trajectories."""

from dataclasses import dataclass
import json
import math
import os
from pathlib import Path

import numpy as np
import torch

from .config import CONTROLS
from .reflex import (
    GROUP_NAMES,
    GROUP_OF,
    GROUP_REGION,
    INTENT_WIDTH,
    REGION_OF,
    TRAITS,
    affect_step,
    blink_pulse,
    group_levels,
)

FAMILIES = (
    "accusation",
    "bad_news",
    "bluff",
    "polite_disappointment",
    "suppressed_anger",
    "suppressed_laughter",
    "innocent_confusion",
    "reassurance",
    "replay",
)
TIERS = {
    "none": (0, 0, 1),
    "success": (1, 0.20, 0.9),
    "partial": (0.75, 0.50, 1.1),
    "failure": (0.40, 0.85, 1.35),
}
PRESS = [CONTROLS.index("mouthPressLeft"), CONTROLS.index("mouthPressRight")]
BLINK = [CONTROLS.index("eyeBlinkLeft"), CONTROLS.index("eyeBlinkRight")]
JAW = CONTROLS.index("jawOpen")


@dataclass
class Target:
    felt: torch.Tensor
    shown: torch.Tensor
    display_policy: torch.Tensor
    ramp: torch.Tensor
    weights: torch.Tensor
    leak: torch.Tensor
    decision: int
    release: int
    transition_end: int
    valid: torch.Tensor


def read_clip(path):
    with np.load(path, allow_pickle=False) as arrays:
        x = torch.from_numpy(arrays["realized"].copy()).float()
        valid = (
            torch.from_numpy(arrays["valid"].copy()).bool()
            if "valid" in arrays
            else None
        )
        t = np.asarray(arrays["time"])
    if (
        x.ndim != 2
        or x.shape[1] != len(CONTROLS)
        or len(x) < 2
        or not torch.isfinite(x).all()
        or x.min() < 0
        or x.max() > 1
        or t.shape != (len(x),)
        or not np.allclose(np.diff(t), 1 / 60, atol=1e-5)
        or (valid is not None and valid.shape != (len(x),))
    ):
        raise ValueError(f"Expected canonical 60 Hz realized controls in {path}")
    return x, torch.ones(len(x), dtype=torch.bool) if valid is None else valid


def validate_row(row):
    required = {
        "id",
        "split",
        "family",
        "profile",
        "persona",
        "event",
        "felt",
        "calm",
        "tier",
    }
    if not required <= row.keys():
        raise ValueError(f"Episode is missing fields {sorted(required - row.keys())}")
    if row["family"] not in FAMILIES or row["tier"] not in TIERS:
        raise ValueError("Unknown scenario family or success tier")
    for field in ("id", "split", "profile", "event", "felt", "calm"):
        if not isinstance(row[field], str) or (
            field != "profile" and not row[field].strip()
        ):
            raise ValueError(f"Invalid episode {field}")
    for field in ("trace", "reply", "reflex_type", "display_target"):
        if field in row and not isinstance(row[field], str):
            raise ValueError(f"Invalid episode {field}")
    if set(row["persona"]) != set(TRAITS) or not all(
        0 <= row["persona"][key] <= 1 for key in TRAITS
    ):
        raise ValueError("Specify the four persona traits in [0,1]")
    for key in (
        "frames",
        "key_token",
        "event_tick",
        "felt_start",
        "calm_start",
        "onset_tick",
        "peak_tick",
        "release_tick",
    ):
        if key in row and (type(row[key]) is not int or row[key] < 0):
            raise ValueError(f"{key} must be a nonnegative integer")
    if "decision_ticks" in row and (
        not isinstance(row["decision_ticks"], list)
        or not row["decision_ticks"]
        or any(type(t) is not int or t < 0 for t in row["decision_ticks"])
    ):
        raise ValueError(
            "decision_ticks must be a nonempty array of nonnegative integers"
        )
    for key, bounds in (
        ("leak", (0, 1)),
        ("lip_press", (0, 1)),
        ("effort_seconds", (0, 10)),
        ("afterglow_seconds", (0.1, 10)),
    ):
        if key in row and (
            not math.isfinite(row[key]) or not bounds[0] <= row[key] <= bounds[1]
        ):
            raise ValueError(f"Invalid {key}")
    if "amplitudes" in row and (
        set(row["amplitudes"]) - set(GROUP_NAMES)
        or any(not 0 <= v <= 1 for v in row["amplitudes"].values())
    ):
        raise ValueError(
            "amplitudes must map known expression groups to values in [0,1]"
        )
    for label in row.get("sentence_targets", []):
        if (
            type(label.get("after_reply_token")) is not int
            or label["after_reply_token"] < 1
            or len(label.get("delta", ())) != INTENT_WIDTH
            or any(not -0.1 <= value <= 0.1 for value in label["delta"])
            or not -0.1 <= label.get("arousal", 1) <= 0.1
        ):
            raise ValueError(
                "Sentence targets require a token count and 115 deltas plus arousal in [-0.1,0.1]"
            )


def load_rows(path, split):
    path = Path(path)
    rows = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]
    seen, source_splits, scenario_splits = set(), {}, {}
    result = []
    for row in rows:
        validate_row(row)
        if row["id"] in seen:
            raise ValueError(f"Duplicate reflex episode ID {row['id']}")
        seen.add(row["id"])
        for key in ("felt", "calm"):
            source = str((path.parent / row[key]).resolve())
            if source_splits.setdefault(source, row["split"]) != row["split"]:
                raise ValueError(f"Motion source crosses splits: {source}")
            row[key] = source
        scenario = row.get("scenario")
        if (
            scenario
            and scenario_splits.setdefault(scenario, row["split"]) != row["split"]
        ):
            raise ValueError(f"Scenario crosses splits: {scenario}")
        if row["split"] == split:
            result.append(row)
    if not result:
        raise ValueError(f"No reflex episodes in split {split}")
    return result


def replay_rows(path, split):
    path = Path(path)
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if (split is not None and row["split"] != split) or not row.get("text"):
            continue
        clip = str((path.parent / row["arrays"]).resolve())
        yield {
            "id": row["id"],
            "split": row["split"],
            "family": "replay",
            "profile": "",
            "persona": dict.fromkeys(TRAITS, 0.5),
            "event": row["text"][0]["text"],
            "felt": clip,
            "calm": clip,
            "tier": "none",
            "onset_tick": 0,
            "frames": min(120, row.get("frames", 120)),
        }


def prepare_reflex(source, out, limit_per_split=None):
    """Build the Stage 0 manifest without copying captured motion arrays."""
    if limit_per_split is not None and limit_per_split < 1:
        raise ValueError("The per-split limit must be positive")
    out = Path(out).resolve()
    counts = {}
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf-8") as stream:
        for row in replay_rows(source, None):
            split = row["split"]
            if limit_per_split is not None and counts.get(split, 0) >= limit_per_split:
                continue
            for key in ("felt", "calm"):
                clip = Path(row[key])
                if clip.drive == out.drive:
                    row[key] = os.path.relpath(clip, out.parent)
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            counts[split] = counts.get(split, 0) + 1
    return {"manifest": str(out), "splits": counts}


def compile_target(row, model, rng, *, jitter=True):
    """Shift measured motion, substitute a calm clip, and synthesize mask effort."""
    device = model.neutral_film.device
    p, train = model.params["regulator"], model.params["training"]
    hz = model.config["plant"]["hz"]
    felt, felt_valid = read_clip(row["felt"])
    calm, calm_valid = read_clip(row["calm"])
    frames = row.get("frames", model.config["training"]["regulation_ticks"])
    if not 2 <= frames <= 480:
        raise ValueError("Reflex episodes must contain 2–480 ticks")
    event = row.get("event_tick", 0)
    onset = row.get(
        "onset_tick", round(hz * (0.30 - 0.15 * row["persona"]["reactivity"]))
    )
    onset += event
    tier, kappa, pace = TIERS[row["tier"]]
    default_decisions = [round(hz * seconds) for seconds in (0.7, 0.9, 1.1)]
    decision = event + rng.choice(row.get("decision_ticks", default_decisions))
    decision = min(decision, frames - 1) if not tier else decision
    release = row.get("release_tick", frames)
    if event >= frames or onset >= frames or not event <= decision <= release <= frames:
        raise ValueError("Event, decision and release must fit the episode")
    if tier and decision <= onset:
        raise ValueError("A mask decision must follow the reflex onset")
    t = torch.arange(frames, device=device)

    def shifted(clip, valid, start, tick):
        if start >= len(clip):
            raise ValueError("Clip start is beyond its source trajectory")
        source = (start + t.cpu() - tick).clamp(start, len(clip) - 1)
        return clip[source].to(device), valid[source].to(device)

    felt, valid = shifted(felt, felt_valid, row.get("felt_start", 0), onset)
    calm, display_valid = shifted(calm, calm_valid, row.get("calm_start", 0), decision)
    felt = torch.where(t[:, None] >= onset, felt, 0)
    if "peak_tick" in row:
        peak = event + row["peak_tick"]
        if not onset < peak < frames:
            raise ValueError("peak_tick must follow onset inside the episode")
        source_peak = group_levels(felt[onset:]).amax(-1).argmax().item() + onset
        source_index = (
            torch.where(
                t <= peak,
                onset + (t - onset) * (source_peak - onset) / (peak - onset),
                source_peak + t - peak,
            )
            .round()
            .long()
            .clamp(0, frames - 1)
        )
        felt, valid = felt[source_index], valid[source_index]
    if "amplitudes" in row:
        desired = felt.new_tensor([row["amplitudes"].get(g, -1) for g in GROUP_NAMES])
        peak = group_levels(felt).amax(0).clamp_min(1e-6)
        gain = torch.where(desired >= 0, desired / peak, 1)
        felt = (felt * gain[list(GROUP_OF)]).clamp(0, 1)

    persona = felt.new_tensor([[row["persona"][name] for name in TRAITS]])
    with torch.no_grad():
        delay, length = model.timing_values(persona, speed=pace, learned=False)
    if jitter:
        delta = train["ramp_jitter"]
        delay = delay * felt.new_tensor(
            [rng.uniform(1 - delta, 1 + delta) for _ in range(4)]
        )
        length = length * felt.new_tensor(
            [rng.uniform(1 - delta, 1 + delta) for _ in range(4)]
        )
    ramp = ((t[:, None] - decision) / hz - delay).div(length).clamp(0, tier)
    if release < frames:
        afterglow = row.get("afterglow_seconds", p["relaxation"])
        decay = (t[:, None] - release).clamp_min(0) / (hz * afterglow)
        should_blink = ramp[release].max() >= p["afterglow_blink_threshold"]
        ramp = torch.where(
            t[:, None] >= release, (ramp[release] - decay).clamp_min(0), ramp
        )
        pulse = blink_pulse(
            (t - release) / hz - afterglow, p["afterglow_blink_duration"]
        )
        pulse = pulse * should_blink
        ramp[:, 0] = torch.maximum(ramp[:, 0], pulse)
        calm[:, BLINK] = torch.where(pulse[:, None] > 0, 0.7, calm[:, BLINK])

    effort = (
        (t >= decision)
        & (t < min(release, decision + round(hz * row.get("effort_seconds", 1.5))))
    ).float()
    if tier:
        calm[:, PRESS] = (
            calm[:, PRESS] + effort[:, None] * row.get("lip_press", 0.4)
        ).clamp(0, 1)
        calm[:, JAW] = (calm[:, JAW] + effort * 0.04).clamp(0, 1)
        calm[:, BLINK] *= 1 - 0.9 * effort[:, None]
        calm[:, 10:18] *= 1 - 0.7 * effort[:, None]
    kappa = felt.new_tensor([[row.get("leak", kappa)]])
    affect = felt.new_zeros((len(GROUP_NAMES),))
    fatigue = felt.new_zeros((1,))
    trace = []
    for f, r in zip(group_levels(felt), ramp, strict=True):
        affect = affect_step(affect, f, 1 / hz, p)
        rise = r.mean() / p["fatigue_rise"]
        decay = 1 / p["fatigue_decay"]
        fatigue = torch.lerp(
            fatigue, rise / (rise + decay), -torch.expm1(-(rise + decay) / hz)
        )
        trace.append((affect * model.leakage(persona, kappa, fatigue)).squeeze(0))
    regional = ramp[:, list(REGION_OF)]
    shown = torch.lerp(
        felt, calm + torch.stack(trace)[:, list(GROUP_OF)] * felt, regional
    )
    transition_end = min(
        frames, decision + math.ceil(float((delay + length).amax() + 0.3) * hz)
    )
    weights = torch.where(
        (t >= decision) & (t < transition_end), train["transition_weight"], 1
    )
    valid = valid & ((regional.amax(-1) == 0) | display_valid)
    return Target(
        felt,
        shown.clamp(0, 1),
        calm,
        ramp,
        weights,
        kappa,
        decision,
        release,
        transition_end,
        valid,
    )
