"""Shared-weight felt/display controller, regional regulator and dual plant state."""

from collections import deque
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
import math
import tomllib

import torch
from torch import nn
from torch.nn import functional as F

from .config import GROUPS, GROUP_INDEX
from .dynamics import ActuationPlant
from .model import ExpressionModel
from .reflex_qwen import WIDTH
from .types import Intent

REGIONS = ("upper", "mid", "gaze", "lower")
GROUP_NAMES = (
    "brow_raise",
    "brow_lower",
    "lid_widen",
    "blink",
    "squint",
    "cheeks",
    "gaze_vertical",
    "gaze_horizontal",
    "nose",
    "smile",
    "frown",
    "lip_press",
    "mouth_stretch",
    "jaw_open",
    "closure_lips",
    "pucker_funnel",
    "lip_roll_shrug",
    "cheek_puff",
)
GROUPS_V2 = (
    GROUPS[0],
    GROUPS[1],
    (20, 21),
    (8, 9),
    (18, 19),
    GROUPS[3],
    (10, 11, 16, 17),
    (12, 13, 14, 15),
    GROUPS[5],
    GROUPS[6],
    (29, 30),
    (35, 36),
    (45, 46),
    (22, 23, 24, 25),
    (26, 33, 34, 47, 48),
    GROUPS[9],
    GROUPS[10],
    GROUPS[11],
)
GROUP_REGION = (0, 0, 0, 0, 0, 1, 2, 2, 1, 3, 3, 3, 3, 3, 3, 3, 3, 3)
GROUP_OF = tuple(
    next(g for g, ids in enumerate(GROUPS_V2) if j in ids) for j in range(51)
)
REGION_OF = tuple(GROUP_REGION[g] for g in GROUP_OF)
PARENT = tuple(GROUP_INDEX[ids[0]] for ids in GROUPS_V2)
INTENT_WIDTH = 97 + len(GROUPS_V2)
TRAITS = ("reactivity", "guilt_sensitivity", "self_control", "deception_skill")
TIMER_FREQUENCIES = (1, 2, 4, 8)
TIMER_WIDTH = 3 * (1 + 2 * len(TIMER_FREQUENCIES))


class FacePhase(IntEnum):
    LISTEN = 0
    REFLEX = 1
    THINK = 2
    REGULATE = 3
    SPEAK = 4
    AFTERGLOW = 5


def settings(path=None):
    with Path(__file__).with_name("reflex.toml").open("rb") as stream:
        result = tomllib.load(stream)
    if path is not None:
        with Path(path).open("rb") as stream:
            overrides = tomllib.load(stream)
        for section, values in overrides.items():
            if section not in result or values.keys() - result[section].keys():
                raise ValueError(f"Unknown reflex configuration keys in {section}")
            result[section].update(values)
    r = result["regulator"]
    for key in ("delay", "ramp", "leak"):
        if len(r[key]) != len(REGIONS) or any(
            not math.isfinite(v) or v < 0 for v in r[key]
        ):
            raise ValueError(f"{key} must have four finite nonnegative values")
    positive = (
        "affect_rise",
        "affect_decay",
        "fatigue_rise",
        "fatigue_decay",
        "relaxation",
        "thinking_seconds",
        "fast_summary",
        "slow_summary",
    )
    if min(r["ramp"]) <= 0 or any(
        not math.isfinite(r[key]) or r[key] <= 0 for key in positive
    ):
        raise ValueError("Reflex time constants and ramp lengths must be positive")
    for key in ("thinking_tokens", "stream_interval"):
        if type(r[key]) is not int or not 1 <= r[key] <= 1024:
            raise ValueError(f"{key} must be an integer in [1,1024]")
    sampling = result["sampling"]
    if (
        sampling["temperature"] <= 0
        or not 0 < sampling["top_p"] <= 1
        or type(sampling["top_k"]) is not int
        or not 1 <= sampling["top_k"] <= 248320
        or not 0 <= sampling["presence_penalty"] <= 2
        or r["afterglow_blink_duration"] <= 0
        or r["reflex_peak_window"] < r["reflex_guard"]
        or not 0 <= r["afterglow_blink_threshold"] <= 1
    ):
        raise ValueError("Invalid reflex timing or sampling configuration")
    return result


def zero(module):
    for weight in module.parameters():
        nn.init.zeros_(weight)
    return module


def timers(now, event, peak, commit, reference):
    elapsed = reference.new_tensor(
        [
            -1 if timestamp is None else now - timestamp
            for timestamp in (event, peak, commit)
        ]
    )
    valid = elapsed >= 0
    angle = torch.log1p(elapsed.clamp_min(0))[:, None] * reference.new_tensor(
        TIMER_FREQUENCIES
    )
    return (
        torch.cat((valid[:, None], angle.sin(), angle.cos()), -1)
        .mul(valid[:, None])
        .flatten()
    )


def group_levels(command):
    return torch.stack([command[..., list(ids)].mean(-1) for ids in GROUPS_V2], -1)


def affect_step(affect, levels, dt, params):
    tau = torch.where(levels > affect, params["affect_rise"], params["affect_decay"])
    return torch.lerp(affect, levels, -torch.expm1(-dt / tau))


def mix(felt, displayed, rho, gain, affect, leak):
    ramp = rho[..., list(REGION_OF)]
    gain = gain[..., list(GROUP_OF)]
    residue = (affect * leak)[..., list(GROUP_OF)] * felt
    return torch.lerp(felt, gain * displayed + residue, ramp).clamp(0, 1)


def blink_pulse(elapsed, duration):
    return (
        (1 - abs(2 * elapsed / duration - 1)).clip(0, 1)
        if isinstance(elapsed, torch.Tensor)
        else max(0, 1 - abs(2 * elapsed / duration - 1))
    )


@dataclass
class Readout:
    intent: Intent
    ramp: torch.Tensor
    leak: torch.Tensor
    confidence: torch.Tensor


def decode_intent(raw):
    return Intent(
        raw[..., :96], raw[..., 96:97].sigmoid(), 1.5 * raw[..., 97:].sigmoid()
    )


class ReflexModel(nn.Module):
    def __init__(self, config, qwen, rig, *, overrides=None):
        super().__init__()
        self.config = config
        self.params = settings(overrides)
        self.expression = ExpressionModel(config, text_width=WIDTH)
        # A fresh controller starts near rest while it learns from captured motion.
        nn.init.constant_(self.expression.expression_head.bias, math.log(0.05 / 0.95))
        self.plant = ActuationPlant(config, rig)
        width = config["model"]["width"]
        self.late_tap = nn.Sequential(
            nn.LayerNorm(WIDTH), zero(nn.Linear(WIDTH, width))
        )
        self.persona = nn.Linear(WIDTH, len(TRAITS))
        zero(self.persona)
        self.traits = zero(nn.Linear(len(TRAITS), width, bias=False))
        self.phase = zero(nn.Embedding(len(FacePhase), width))
        self.clock = zero(nn.Linear(TIMER_WIDTH, width, bias=False))
        self.ramp_input = zero(nn.Linear(len(REGIONS), width, bias=False))
        self.neutral_film = nn.Parameter(torch.zeros(96))
        self.feedback = zero(nn.Linear(6 * width + TIMER_WIDTH, WIDTH, bias=False))
        self.face_types = zero(nn.Embedding(2, width))
        self.intent_head = nn.Sequential(
            nn.Linear(WIDTH, width), nn.GELU(), nn.Linear(width, INTENT_WIDTH)
        )
        self.initialize_intent()
        self.reg_head = nn.Sequential(nn.Linear(WIDTH, 64), nn.GELU(), nn.Linear(64, 6))
        nn.init.normal_(self.reg_head[-1].weight, std=0.01)
        nn.init.zeros_(self.reg_head[-1].bias)
        self.sentence_head = zero(nn.Linear(WIDTH, INTENT_WIDTH + 1))
        self.awareness = nn.Linear(WIDTH, 51)
        self.timing = nn.Parameter(torch.zeros(2, len(REGIONS)))
        self.completed_stages = set()
        self.controller_trained = False
        self.teacher_trained = False
        self.feedback_aligned = False
        self.sentence_trained = False
        self.to(qwen.markers.device)
        # The quantized decoder is already placed by Accelerate.
        self.qwen = qwen

    @torch.no_grad()
    def initialize_intent(self):
        old = self.expression.intent_head
        self.intent_head[0].load_state_dict(old[0].state_dict())
        rows = [*range(97), *(97 + i for i in PARENT)]
        self.intent_head[-1].weight.copy_(old[-1].weight[rows])
        self.intent_head[-1].bias.copy_(old[-1].bias[rows])

    def run_metadata(self):
        untrained = []
        if not self.controller_trained:
            untrained.append("expression_controller")
        if "C" not in self.completed_stages:
            untrained.append("reflex_regulation_heads")
        if not self.feedback_aligned:
            untrained.append("summary_language_alignment")
        return {
            "architecture": "reflex-regulation-v2",
            "qwen": self.qwen.identity,
            "completed_stages": sorted(self.completed_stages),
            "untrained_components": untrained,
            "quality_evaluated": False,
        }

    def neutral(self):
        z = self.neutral_film[None]
        return Intent(z, z.new_ones((1, 1)), z.new_ones((1, len(GROUPS_V2))))

    def read(self, hidden):
        raw = self.reg_head(hidden.float())
        return Readout(
            decode_intent(self.intent_head(hidden.float())),
            raw[..., :4].sigmoid(),
            raw[..., 4:5].sigmoid(),
            raw[..., 5:6].sigmoid(),
        )

    def end_intent(self, hidden):
        raw = self.expression.intent_head(hidden.float())
        return decode_intent(
            torch.cat((raw[..., :97], raw[..., 97:][..., list(PARENT)]), -1)
        )

    def sentence(self, hidden):
        raw = self.sentence_head(hidden.float())
        return (
            raw[..., :INTENT_WIDTH].tanh() * 0.1,
            raw[..., INTENT_WIDTH:].tanh() * 0.1,
        )

    def summarize(self, frame):
        shown = frame.hidden[1:2]
        felt = frame.hidden[:1]
        extra = torch.cat(
            (
                felt + self.face_types.weight[:1],
                shown - felt,
                frame.fast.flatten()[None],
                frame.slow.flatten()[None],
                frame.clock[None],
            ),
            -1,
        )
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=shown.is_cuda):
            return self.expression._summarize(
                (shown + self.face_types.weight[1:]).unsqueeze(1),
                self.feedback(extra)[:, None],
            )

    def timing_values(self, persona, speed=1, *, learned=True):
        p = self.params["regulator"]
        control, skill = persona[..., 2:3], persona[..., 3:4]
        speedup = 1 - p["skill_speed"] * skill
        delay, ramp = (1 + 0.5 * self.timing.tanh()).unbind(0) if learned else (1, 1)
        return (
            delay * speedup * persona.new_tensor(p["delay"]) * speed,
            ramp
            * speedup
            * (1 + p["low_control_slowdown"] * (1 - control))
            * persona.new_tensor(p["ramp"])
            * speed,
        )

    def leakage(self, persona, kappa, fatigue):
        p = self.params["regulator"]
        control, skill = persona[..., 2:3], persona[..., 3:4]
        scale = kappa * (1 - 0.6 * skill) * (1 + 0.6 * (1 - control))
        return (
            scale
            * (1 + p["fatigue_leak"] * fatigue)
            * persona.new_tensor(p["leak"])[..., list(GROUP_REGION)]
        )


class Regulator:
    def __init__(self, model):
        self.model = model
        self.p = model.params["regulator"]
        self.dt = 1 / model.config["plant"]["hz"]
        self.intent = self.target_intent = model.neutral()
        device = self.intent.z.device
        self.rho = self.target = torch.zeros(1, 4, device=device)
        self.kappa = self.rho[:, :1]
        self.affect = torch.zeros(1, len(GROUPS_V2), device=device)
        self.fatigue = self.kappa
        self.delays = deque()
        self.release = False
        self.blink_at = None
        self.committed = False
        self.confident_reads = 0
        self.last_target = self.target

    def begin(self):
        self.committed = False
        self.confident_reads = 0

    def accept(self, readout, now, persona, *, commit=False):
        if self.committed:
            return False
        self.confident_reads = (
            self.confident_reads + 1
            if readout.confidence.item() > self.p["confidence"]
            else 0
        )
        if not commit and self.confident_reads < 2:
            return False
        self.committed = commit
        if commit:
            self.delays.clear()
        self.retarget(readout, now, persona)
        return True

    def sentence(self, delta, arousal):
        previous = self.target_intent
        self.target_intent = Intent(
            previous.z + delta[..., :96],
            (previous.language + delta[..., 96:97]).clamp(0, 1),
            (previous.gains + delta[..., 97:]).clamp(0, 1.5),
        )
        self.affect = (self.affect + arousal).clamp(0, 1)

    def retarget(self, readout, now, persona):
        self.release = False
        self.blink_at = None
        self.target_intent = readout.intent
        self.kappa = readout.leak
        delay, _ = self.model.timing_values(persona)
        due = now + delay.detach()
        self.delays.append((due, readout.ramp))
        self.last_target = readout.ramp

    def relax(self, intent=None, *, now=None):
        self.release = True
        self.blink_at = (
            now + self.p["relaxation"]
            if now is not None
            and self.rho.max().item() >= self.p["afterglow_blink_threshold"]
            else None
        )
        self.delays.clear()
        self.target_intent = self.model.neutral() if intent is None else intent
        self.target = torch.zeros_like(self.rho)
        self.last_target = self.target

    def step(self, now, persona):
        waiting = deque()
        while self.delays:
            due, target = self.delays.popleft()
            ready = now + 1e-8 >= due
            self.target = torch.where(ready, target, self.target)
            if not ready.all():
                waiting.append((due, target))
        self.delays = waiting
        _, length = self.model.timing_values(persona)
        speed = self.dt / (self.p["relaxation"] if self.release else length)
        self.rho = self.rho + torch.clamp(self.target - self.rho, -speed, speed)
        self.intent = self.intent.filtered(
            self.target_intent,
            -math.expm1(-self.dt / self.model.config["runtime"]["intent_tau"]),
        )
        return self.rho

    def afterglow(self, now):
        if self.blink_at is None:
            return self.rho
        duration = self.p["afterglow_blink_duration"]
        elapsed = now - self.blink_at
        if elapsed >= duration:
            self.blink_at = None
            return self.rho
        if elapsed > 0:
            pulse = self.rho.new_tensor([[blink_pulse(elapsed, duration), 0, 0, 0]])
            return torch.maximum(self.rho, pulse)
        return self.rho

    def combine(self, commands, persona, rho=None):
        felt, displayed = commands[:1], commands[1:]
        rho = self.rho if rho is None else rho
        self.affect = affect_step(self.affect, group_levels(felt), self.dt, self.p)
        rise = self.rho.mean(-1, keepdim=True) / self.p["fatigue_rise"]
        decay = 1 / self.p["fatigue_decay"]
        equilibrium = rise / (rise + decay)
        self.fatigue = torch.lerp(
            self.fatigue, equilibrium, -torch.expm1(-self.dt * (rise + decay))
        )
        shown = mix(
            felt,
            displayed,
            rho,
            self.intent.gains,
            self.affect,
            self.model.leakage(persona, self.kappa, self.fatigue),
        )
        return torch.cat((felt, shown), 0)


@dataclass
class FaceFrame:
    tick: int
    hidden: torch.Tensor
    fast: torch.Tensor
    slow: torch.Tensor
    clock: torch.Tensor


class DualFace:
    """Two independent simulator states batched with one shared expression trunk."""

    def __init__(self, model):
        self.model = model
        self.hz = model.config["plant"]["hz"]
        window = model.config["model"]["window"]
        self.regulator = Regulator(model)
        self.plant_state = model.plant.reset(batch=2)
        rig = model.plant.geometry
        pca, strain = rig.features(rig.neutral[None])
        initial = torch.cat((pca.new_zeros((1, 153)), pca, strain), -1)
        self.features = deque([initial.expand(2, -1)], maxlen=window)
        self.conditions = deque(maxlen=window)
        self.intents = deque(maxlen=window)
        self.text_hidden = self.text_times = None
        self.late_hidden = self.late_times = None
        self.thought = None
        self.persona = pca.new_full((1, len(TRAITS)), 0.5)
        self.event = self.peak = self.commit = None
        self.peak_level = 0.0
        self.frame = None
        self.last_displayed = None
        self.last_residue = None
        self.last_ramp = None

    @property
    def now(self):
        return self.plant_state.tick / self.hz

    def begin(self, *, event=None):
        self.event, self.peak, self.commit = (
            self.now if event is None else event,
            None,
            None,
        )
        self.peak_level = 0.0
        self.thought = None
        self.regulator.begin()
        # A previous mask may still be relaxing between turns. The new reflex
        # starts visible, while the underlying affect, fatigue and intent persist.
        self.regulator.relax(self.regulator.target_intent)
        self.regulator.rho = torch.zeros_like(self.regulator.rho)

    def add_thought(self, early, late):
        count = 0 if self.thought is None else self.thought[0].shape[1]
        arrival = early.new_full(
            (1, early.shape[1] - count), self.now, dtype=torch.float32
        )
        if count:
            arrival = torch.cat((self.thought[2], arrival), 1)
        self.thought = early, late, arrival

    def tick(self, phase, *, ramp=None, observe_noise=True):
        model, reg = self.model, self.regulator
        now = self.now
        rho = reg.step(now, self.persona)
        if ramp is not None:
            rho = reg.rho = ramp
        else:
            rho = reg.afterglow(now)
        self.last_ramp = rho
        reference = self.features[-1]
        past_reflex = (
            self.event is not None and now - self.event >= reg.p["reflex_guard"]
        )
        clock_r = timers(
            now, self.event, self.peak, self.commit if past_reflex else None, reference
        )
        clock_d = timers(now, self.event, self.peak, self.commit, reference)
        if self.event is None or now < self.event:
            phase_r = FacePhase.LISTEN
        elif now - self.event < reg.p["reflex_guard"]:
            phase_r = FacePhase.REFLEX
        else:
            phase_r = (
                FacePhase.AFTERGLOW if phase == FacePhase.AFTERGLOW else FacePhase.THINK
            )
        condition = model.traits(self.persona) + model.clock(
            torch.stack((clock_r, clock_d))
        )
        condition = condition + model.phase(
            torch.tensor([phase_r, phase], device=reference.device)
        )
        condition = condition + model.ramp_input(
            torch.cat((torch.zeros_like(rho), rho), 0)
        )
        self.conditions.append(condition)
        neutral = model.neutral()
        fastest = rho.amax(-1, keepdim=True)
        displayed = neutral.filtered(reg.intent, fastest)
        self.intents.append(
            Intent(
                *(
                    torch.cat((a, b), 0)
                    for a, b in zip(neutral.values(), displayed.values(), strict=True)
                )
            )
        )
        intent = Intent(
            *(
                torch.stack(values, 1)
                for values in zip(
                    *(value.values() for value in self.intents), strict=True
                )
            )
        )
        history = torch.stack(tuple(self.features), 1)
        times = (
            torch.arange(history.shape[1], device=history.device)
            + self.plant_state.tick
            - history.shape[1]
            + 1
        )[None] / self.hz
        limit = model.config["model"]["max_text_tokens"]

        def tail(tensor):
            if tensor is None or tensor.shape[1] <= limit + 1:
                return tensor
            return torch.cat((tensor[:, :1], tensor[:, -limit:]), 1)

        text = tail(self.text_hidden)
        late = tail(self.late_hidden)
        text_times, late_times = tail(self.text_times), tail(self.late_times)
        if text is not None:
            text = text.expand(2, -1, -1)
        if late is not None:
            late = late.expand(2, -1, -1)
        if self.thought is not None:
            early, late_thought, arrivals = self.thought
            padded_times = torch.cat(
                (arrivals, torch.full_like(arrivals, torch.inf)), 0
            )
            text = torch.cat((text, early.expand(2, -1, -1)), 1)
            late = torch.cat((late, late_thought.expand(2, -1, -1)), 1)
            text_times = torch.cat((text_times.expand(2, -1), padded_times), 1)
            late_times = torch.cat((late_times.expand(2, -1), padded_times), 1)
        if late is not None:
            late = model.late_tap(late.float())
        controls, hidden = model.expression(
            history,
            text,
            intent=intent,
            times=times.expand(2, -1),
            text_times=text_times,
            conditioning=torch.stack(tuple(self.conditions), 1),
            text_residual=late,
            text_residual_times=late_times,
            controls_only=True,
        )
        raw = controls.float()
        command = reg.combine(raw, self.persona, rho)
        self.last_displayed = reg.intent.gains[..., list(GROUP_OF)] * raw[1:]
        self.last_residue = (
            reg.affect * model.leakage(self.persona, reg.kappa, reg.fatigue)
        )[..., list(GROUP_OF)] * raw[:1]
        # Shared noise draws keep the two plants numerically identical whenever
        # their inputs and states match, while keeping observations noisy.
        self.plant_state, observation = model.plant.step(
            command,
            self.plant_state,
            observation_noise=observe_noise,
            shared_noise=True,
        )
        self.features.append(observation.features)
        hidden = hidden.float()
        if (
            self.event is not None
            and 0 <= now - self.event <= reg.p["reflex_peak_window"]
        ):
            with torch.no_grad():
                level = group_levels(raw[0]).amax().item()
                if level > self.peak_level:
                    self.peak_level, self.peak = level, now
        if self.frame is None:
            fast = slow = hidden
        else:
            fast, slow = (
                torch.lerp(prev, hidden, -math.expm1(-reg.dt / reg.p[key]))
                for prev, key in (
                    (self.frame.fast, "fast_summary"),
                    (self.frame.slow, "slow_summary"),
                )
            )
        self.frame = FaceFrame(self.plant_state.tick - 1, hidden, fast, slow, clock_d)
        return observation, command
