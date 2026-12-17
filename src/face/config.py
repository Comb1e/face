"""Shared, versioned conventions. No call site owns its own channel ordering."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import copy
import hashlib
import json
import tomllib
import math
import re

CONTROLS = tuple(
    """browDownLeft browDownRight browInnerUp browOuterUpLeft browOuterUpRight
cheekPuff cheekSquintLeft cheekSquintRight eyeBlinkLeft eyeBlinkRight
eyeLookDownLeft eyeLookDownRight eyeLookInLeft eyeLookInRight eyeLookOutLeft eyeLookOutRight
eyeLookUpLeft eyeLookUpRight eyeSquintLeft eyeSquintRight eyeWideLeft eyeWideRight
jawForward jawLeft jawOpen jawRight mouthClose mouthDimpleLeft mouthDimpleRight
mouthFrownLeft mouthFrownRight mouthFunnel mouthLeft mouthLowerDownLeft mouthLowerDownRight
mouthPressLeft mouthPressRight mouthPucker mouthRight mouthRollLower mouthRollUpper
mouthShrugLower mouthShrugUpper mouthSmileLeft mouthSmileRight mouthStretchLeft mouthStretchRight
mouthUpperUpLeft mouthUpperUpRight noseSneerLeft noseSneerRight""".split()
)
GROUPS = (
    (2, 3, 4),
    (0, 1),
    (8, 9, 18, 19, 20, 21),
    (6, 7),
    tuple(range(10, 18)),
    (49, 50),
    (27, 28, 43, 44),
    (29, 30, 35, 36, 45, 46),
    (22, 23, 24, 25, 26, 33, 34, 47, 48),
    (31, 32, 37, 38),
    (39, 40, 41, 42),
    (5,),
)
GROUP_INDEX = tuple(
    next(g for g, ids in enumerate(GROUPS) if i in ids) for i in range(51)
)
ASYMMETRY_PAIRS = (
    (0, 1),
    (3, 4),
    (6, 7),
    (8, 9),
    (18, 19),
    (20, 21),
    (27, 28),
    (29, 30),
    (33, 34),
    (35, 36),
    (43, 44),
    (45, 46),
    (47, 48),
    (49, 50),
)
# Controls that oppose each other; strong joint activation flags an inverse-fit
# artefact rather than a plausible expression.
ANTAGONISTS = tuple(
    (CONTROLS.index(a), CONTROLS.index(b))
    for a, b in (
        ("jawLeft", "jawRight"),
        ("mouthLeft", "mouthRight"),
        ("eyeBlinkLeft", "eyeWideLeft"),
        ("eyeBlinkRight", "eyeWideRight"),
        ("mouthSmileLeft", "mouthFrownLeft"),
        ("mouthSmileRight", "mouthFrownRight"),
        ("mouthPucker", "mouthStretchLeft"),
        ("mouthPucker", "mouthStretchRight"),
        ("mouthLowerDownLeft", "mouthShrugLower"),
        ("mouthLowerDownRight", "mouthShrugLower"),
    )
)
GAZE = tuple(range(10, 18))
EXPRESSION = tuple(i for i in range(51) if i not in (*GAZE, 8, 9))
PATCHES = (
    "foreheadLeft",
    "foreheadRight",
    "browLeft",
    "browRight",
    "eyeLeft",
    "eyeRight",
    "cheekLeft",
    "cheekRight",
    "nose",
    "nasolabialLeft",
    "nasolabialRight",
    "upperLip",
    "lowerLip",
    "mouthCornerLeft",
    "mouthCornerRight",
    "chin",
)
STAGES = ("neutral", "onset", "apex", "offset")
EMOTIONS = (
    "neutral",
    "happiness",
    "sadness",
    "anger",
    "fear",
    "surprise",
    "disgust",
    "mixed/other",
)


@dataclass(frozen=True)
class Dimensions:
    controls: int = 51
    state: int = 201
    pca: int = 32
    strain: int = 16
    state_head: int = 25
    forecast: int = 217
    next_state: int = 99
    intent: int = 109


DIMS = Dimensions()


def fingerprint(value) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, default=str).encode()
    ).hexdigest()


def file_fingerprint(path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_config(path: str | Path | None = None) -> dict:
    with Path(__file__).with_name("defaults.toml").open("rb") as f:
        config = tomllib.load(f)
    if path:
        with Path(path).open("rb") as f:
            overrides = tomllib.load(f)
        for section, values in overrides.items():
            if section not in config or set(values) - set(config[section]):
                raise ValueError(f"Unknown configuration keys in {section}")
            config[section].update(values)
    if (
        config["model"]["checkpoint"] != "Qwen/Qwen3-0.6B"
        or config["model"]["tap_depth"] != 6
    ):
        raise ValueError("V1 requires Qwen/Qwen3-0.6B and tap_depth=6")
    required = {
        "width": 512,
        "layers": 6,
        "heads": 8,
        "ffn": 2048,
        "summary_tokens": 8,
        "summary_layers": 2,
        "lora_rank": 16,
    }
    if any(config["model"][k] != v for k, v in required.items()):
        raise ValueError(
            "V1 requires the specified 512-wide six-layer trunk and rank-16 LoRA"
        )
    if not re.fullmatch(r"[0-9a-f]{40}", config["model"]["revision"]):
        raise ValueError("Qwen revision must be a pinned 40-character commit hash")
    if config["plant"]["hz"] != 60 or len(config["plant"]["patch_frequency_hz"]) != 16:
        raise ValueError("V1 labels require 60 Hz and exactly 16 patch frequencies")
    if (
        not 0 < config["plant"]["damping"] < 1
        or not 0 < config["plant"]["patch_damping"] < 1
    ):
        raise ValueError("The exact underdamped integrator requires 0 < damping < 1")
    frequencies = [
        config["plant"]["frequency_hz"],
        *config["plant"]["patch_frequency_hz"],
    ]
    if any(not math.isfinite(f) or f <= 0 for f in frequencies):
        raise ValueError("All oscillator frequencies must be finite positive Hz")
    r = config["runtime"]
    if not 0 < r["summary_hz"] <= 60 or r["brain_delay"] < 0 or r["intent_tau"] <= 0:
        raise ValueError("Invalid runtime clock, brain delay or intent time constant")
    if not 1 <= config["model"]["max_new_tokens"] <= 64:
        raise ValueError("Self-report output must be limited to 1–64 tokens")
    return copy.deepcopy(config)
