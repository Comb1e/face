"""Five explicit training modes. Importing or checking the package never trains it."""

from __future__ import annotations
from enum import Enum
from pathlib import Path
import random
import numpy as np
import torch
from torch import nn
from .config import fingerprint
from .data import features_from_episode
from .dynamics import ActuationPlant
from .types import Intent, OscillatorState
from .model import ExpressionModel
from .labels import labels_for_episode
from .losses import sensing_losses, trajectory_loss, intent_priors, masked_mean


class TrainMode(str, Enum):
    SENSING = "sensing"
    CONTROL = "control"
    ALIGNMENT = "alignment"
    REGULATION = "regulation"
    JOINT = "joint"


def text_at(episode, time):
    text = ""
    for event in episode.text:
        if event["time"] > time:
            break
        text = event["text"] if event.get("revision", False) else text + event["text"]
    return text


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def gradient_scale(value, scale):
    return value.detach() + (value - value.detach()) * scale


class ResearchSystem(nn.Module):
    def __init__(self, config, qwen=None, rig=None):
        super().__init__()
        self.config = config
        self.expression = ExpressionModel(config)
        self.qwen = qwen
        self.plant = ActuationPlant(config, rig)
        self.mode = TrainMode.SENSING
        self.trained = False
        self.trained_modes = set()
        self.optimizer_steps = 0
        self.configure_mode(self.mode)

    def configure_mode(self, mode):
        self.mode = TrainMode(mode)
        self.requires_grad_(False)
        m = self.mode
        e = self.expression
        trunk = (e.state_stem, e.blocks, e.norm)
        if m in (
            TrainMode.SENSING,
            TrainMode.CONTROL,
            TrainMode.ALIGNMENT,
            TrainMode.REGULATION,
            TrainMode.JOINT,
        ):
            for module in trunk:
                module.requires_grad_(True)
        if m in (TrainMode.SENSING, TrainMode.JOINT):
            for module in (e.state_head, e.forecast_head, e.next_state_head):
                module.requires_grad_(True)
        if m in (TrainMode.CONTROL, TrainMode.REGULATION, TrainMode.JOINT):
            e.expression_head.requires_grad_(True)
        if m != TrainMode.SENSING:
            e.tap_adapter.requires_grad_(True)
        if m in (TrainMode.ALIGNMENT, TrainMode.REGULATION, TrainMode.JOINT):
            e.queries.requires_grad_(True)
            for module in (e.summary_blocks, e.projector):
                module.requires_grad_(True)
            if m in (TrainMode.REGULATION, TrainMode.JOINT):
                e.intent_head.requires_grad_(True)
            if self.qwen:
                for name, param in self.qwen.named_parameters():
                    if name == "markers" or "lora_" in name:
                        param.requires_grad_(True)
        # Configuration can freeze LoRA but never unfreeze original Qwen weights.
        if self.qwen:
            for name, param in self.qwen.named_parameters():
                if name != "markers" and "lora_" not in name:
                    param.requires_grad_(False)

    def context(self, text, *, chat=False):
        if self.qwen is None:
            if self.mode == TrainMode.SENSING:
                return None, None
            raise RuntimeError(
                "This training mode requires the real Qwen/Qwen3-0.6B checkpoint"
            )
        tokens = self.qwen.tokenize(text, chat=chat)
        return tokens, self.qwen.front(
            tokens["input_ids"], tokens.get("attention_mask"), cached=not chat
        )

    def loss_for_window(self, episode, start, end, features=None, all_labels=None):
        device = next(self.expression.parameters()).device
        a = {k: v.to(device) for k, v in episode.arrays.items()}
        if features is None:
            with torch.no_grad():
                features = features_from_episode(
                    episode, self.plant.geometry, self.config
                )
        f = features[start:end].to(device).float()[None]
        if len(f[0]) == 0:
            raise ValueError("Empty training window")
        valid = a["valid"][start:end]
        time = a["time"][start:end].float()[None]
        text = text_at(episode, float(a["time"][start]))
        tokens, hidden = (
            (None, None) if self.mode == TrainMode.SENSING else self.context(text)
        )
        neutral = self.expression(f, hidden, times=time)
        losses = {}
        if self.mode in (TrainMode.SENSING, TrainMode.JOINT):
            labels = all_labels or labels_for_episode(
                episode.arrays["realized"], self.config, episode.arrays["valid"]
            )
            sliced = {k: v[start:end][None].to(device) for k, v in labels.items()}
            target = f.new_zeros(1, end - start, 99)
            next_valid = torch.zeros(1, end - start, device=device, dtype=torch.bool)
            last = min(end, len(features) - 1)
            if last > start:
                target[0, : last - start] = torch.cat(
                    (
                        a["realized"][start + 1 : last + 1],
                        features[start + 1 : last + 1, 153:].to(device),
                    ),
                    -1,
                )
                next_valid[0, : last - start] = (
                    a["valid"][start:last] & a["valid"][start + 1 : last + 1]
                )
            losses.update(
                sensing_losses(
                    neutral,
                    sliced,
                    target,
                    next_valid,
                    self.config,
                    getattr(self, "positive_weight", None),
                )
            )
        prediction = neutral
        intent = None
        if self.mode in (TrainMode.REGULATION, TrainMode.JOINT):
            if self.qwen is None:
                raise RuntimeError("Regulation requires real Qwen")
            # A request sees only observations available at its request tick.
            summary = self.expression.summarize(neutral.hidden[:, :1])
            prompt = self.qwen.tokenize(text, chat=True)
            brain, index = self.qwen.body_forward(prompt["input_ids"], summary)
            intent = self.expression.decode_intent(brain[:, index])
            delay = round(self.config["runtime"]["brain_delay"] * 60)
            if "brain_response" in a:
                responses = torch.nonzero(a["brain_response"][start:end]).flatten()
                if len(responses):
                    delay = int(responses[0])
            t = torch.arange(end - start, device=device)
            alpha = torch.where(
                t >= delay,
                1
                - torch.exp(
                    -(t - delay + 1) / (60 * self.config["runtime"]["intent_tau"])
                ),
                0.0,
            )[None, :, None]
            profile = Intent(
                intent.z[:, None] * alpha,
                1 + (intent.language[:, None] - 1) * alpha,
                1 + (intent.gains[:, None] - 1) * alpha,
            )
            prediction = self.expression(f, hidden, times=time, intent=profile)
            commands = profile.command(prediction.expression)[0]
            losses["intent_prior"] = intent_priors(intent, self.config)
            if "gain_targets" in a:
                losses["gain_profile"] = masked_mean(
                    (profile.gains[0] - a["gain_targets"][start:end]).square(),
                    valid & a.get("gain_valid", a["valid"])[start:end].bool(),
                )
        else:
            commands = prediction.expression[0]
        if self.mode in (TrainMode.CONTROL, TrainMode.REGULATION, TrainMode.JOINT):
            target = a.get("display_targets")
            if target is not None:
                state = OscillatorState(
                    a["realized"][start : start + 1], f[0, :1, 51:102].detach()
                )
                realized = []
                for tick, command in enumerate(commands):
                    if tick and not valid[tick - 1]:
                        state = OscillatorState(
                            a["realized"][start + tick : start + tick + 1],
                            torch.zeros_like(state.velocity),
                        )
                    state = self.plant.actuator_step_only(command[None], state)
                    realized.append(state.position[0])
                realized = torch.stack(realized)
                regulation = self.mode in (TrainMode.REGULATION, TrainMode.JOINT)
                # command at t advances the plant to t+1. Never compare it to t.
                display = target.new_zeros(end - start, 51)
                reg_valid = torch.zeros(end - start, device=device, dtype=torch.bool)
                available = min(end, len(target) - 1) - start
                if available > 0:
                    display[:available] = target[start + 1 : start + 1 + available]
                    display_valid = a.get("display_valid", a["valid"])
                    reg_valid[:available] = (
                        valid[:available]
                        & a["valid"][start + 1 : start + 1 + available]
                        & display_valid[start + 1 : start + 1 + available].bool()
                    )
                if regulation:
                    # Exactly the two seconds following a brain response are supervised.
                    reg_valid[:delay] = False
                    reg_valid[delay + self.config["training"]["regulation_ticks"] :] = (
                        False
                    )
                trigger = a.get("trigger")
                if reg_valid.any():
                    losses["regulation" if regulation else "expression"] = (
                        trajectory_loss(
                            realized,
                            display,
                            reg_valid,
                            self.config,
                            trigger=trigger[start:end] if trigger is not None else None,
                            regulation=regulation,
                        )
                    )
        if self.mode in (TrainMode.ALIGNMENT, TrainMode.JOINT):
            reports = [
                r
                for r in episode.self_reports
                if float(a["time"][start]) <= r["time"] <= float(a["time"][end - 1])
            ]
            if reports:
                if self.qwen is None:
                    raise RuntimeError("Alignment requires real Qwen")
                terms = []
                for report in reports:
                    tick = (
                        int(
                            torch.searchsorted(
                                a["time"],
                                torch.tensor(
                                    report["time"], device=device, dtype=a["time"].dtype
                                ),
                                right=True,
                            )
                        )
                        - start
                    )
                    if tick <= 0:
                        continue
                    causal_hidden = gradient_scale(
                        neutral.hidden[:, :tick],
                        self.config["training"]["language_gradient_scale"],
                    )
                    summary = self.expression.summarize(causal_hidden)
                    prompt = self.qwen.tokenize(
                        text_at(episode, report["time"]), chat=True
                    )
                    ids = self.qwen.tokenizer(
                        report["text"] + self.qwen.tokenizer.eos_token,
                        return_tensors="pt",
                        add_special_tokens=False,
                        truncation=True,
                        max_length=self.config["model"]["max_new_tokens"],
                    )["input_ids"].to(device)
                    terms.append(
                        self.qwen.language_loss(prompt["input_ids"], summary, ids)
                    )
                if terms:
                    losses["language"] = torch.stack(terms).mean()
        if self.mode == TrainMode.ALIGNMENT and "language" not in losses:
            return {}, neutral
        if self.mode == TrainMode.CONTROL and "expression" not in losses:
            return {}, prediction
        if self.mode == TrainMode.REGULATION and "regulation" not in losses:
            return {}, prediction
        return losses, prediction

    def trainable_state(self):
        return {
            k: v.detach().cpu()
            for k, v in self.state_dict().items()
            if k.startswith("expression.") or k == "qwen.markers" or "lora_" in k
        }

    def run_metadata(self):
        learned = self.trained_modes
        routes = {
            "expression_controller": {"control", "regulation", "joint"},
            "sensing_forecasting_heads": {"sensing", "joint"},
            "summary_language_alignment": {"alignment", "joint"},
            "intent_head": {"regulation", "joint"},
            "brain_lora": {"alignment", "regulation", "joint"},
        }
        return {
            "trained": self.trained,
            "trained_modes": sorted(learned),
            "untrained_components": [
                name for name, modes in routes.items() if not (learned & modes)
            ],
            "quality_evaluated": False,
        }


def save_checkpoint(
    path, system, optimizer=None, *, scheduler=None, progress=None, dataset_hash=None
):
    state = np.random.get_state()
    rng = {
        "python": random.getstate(),
        "numpy_name": state[0],
        "numpy_keys": torch.tensor(state[1].astype(np.int64)),
        "numpy_position": state[2],
        "numpy_gauss": state[3],
        "numpy_cached": state[4],
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }
    rig = system.plant.geometry
    payload = {
        "version": 1,
        "config": system.config,
        "config_hash": fingerprint(system.config),
        "rig_hash": rig.rig_hash if rig is not None else None,
        "dataset_hash": dataset_hash,
        "weights": system.trainable_state(),
        "mode": system.mode.value,
        "trained": system.trained,
        "trained_modes": sorted(system.trained_modes),
        "optimizer_steps": system.optimizer_steps,
        "optimizer": optimizer.state_dict() if optimizer is not None else None,
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
        "rng": rng,
        "progress": progress or {},
        "qwen_identity": system.qwen.identity if system.qwen is not None else None,
        "normalization": {"mean": rig.feature_mean.cpu(), "std": rig.feature_std.cpu()}
        if rig is not None
        else None,
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def load_checkpoint(
    path,
    system,
    optimizer=None,
    *,
    scheduler=None,
    dataset_hash=None,
    restore_rng=False,
):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload["version"] != 1 or payload["config_hash"] != fingerprint(system.config):
        raise ValueError("Checkpoint configuration mismatch")
    if optimizer is not None and payload["mode"] != system.mode.value:
        raise ValueError("Optimizer resume requires the saved training mode")
    rig = system.plant.geometry
    if payload["rig_hash"] != (rig.rig_hash if rig is not None else None):
        raise ValueError("Checkpoint rig fingerprint mismatch")
    if dataset_hash is not None and payload["dataset_hash"] != dataset_hash:
        raise ValueError("Checkpoint dataset fingerprint mismatch")
    if payload["qwen_identity"] != (
        system.qwen.identity if system.qwen is not None else None
    ):
        raise ValueError("Checkpoint Qwen/tokenizer fingerprint mismatch")
    expected = set(system.trainable_state())
    if set(payload["weights"]) != expected:
        raise ValueError("Checkpoint weight layout mismatch")
    system.load_state_dict(payload["weights"], strict=False)
    system.configure_mode(payload["mode"])
    system.trained = payload["trained"]
    system.trained_modes = set(payload.get("trained_modes", []))
    system.optimizer_steps = payload["optimizer_steps"]
    if optimizer is not None:
        if payload["optimizer"] is None:
            raise ValueError("Checkpoint has no optimizer state")
        optimizer.load_state_dict(payload["optimizer"])
    if scheduler is not None:
        if payload.get("scheduler") is None:
            raise ValueError("Checkpoint has no scheduler state")
        scheduler.load_state_dict(payload["scheduler"])
    if restore_rng:
        rng = payload["rng"]
        random.setstate(rng["python"])
        np.random.set_state(
            (
                rng["numpy_name"],
                rng["numpy_keys"].numpy().astype(np.uint32),
                rng["numpy_position"],
                rng["numpy_gauss"],
                rng["numpy_cached"],
            )
        )
        torch.set_rng_state(rng["torch"])
        if rng["cuda"] and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(rng["cuda"])
    return payload


def initialize_stage(path, system):
    """Transfer learned modules to a new stage without resuming its optimizer/RNG."""
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload["version"] != 1 or payload["config_hash"] != fingerprint(system.config):
        raise ValueError("Stage initialization configuration mismatch")
    rig = system.plant.geometry
    if payload["rig_hash"] != (rig.rig_hash if rig is not None else None):
        raise ValueError("Stage initialization rig mismatch")
    if payload["qwen_identity"] is not None and payload["qwen_identity"] != (
        system.qwen.identity if system.qwen else None
    ):
        raise ValueError("Stage initialization Qwen mismatch")
    destination = system.trainable_state()
    if set(payload["weights"]) - set(destination):
        raise ValueError("Source checkpoint contains incompatible modules")
    system.load_state_dict(payload["weights"], strict=False)
    system.trained = payload["trained"]
    system.trained_modes = set(payload.get("trained_modes", []))
    return payload


@torch.no_grad()
def calibrate_language_projector(system, dataset, token_budget=10000):
    """Training-split-only RMS calibration, separate from gradient-based training."""
    if system.qwen is None:
        raise ValueError("Projector calibration requires real Qwen")
    e = system.expression
    device = next(e.parameters()).device
    text_sum = torch.zeros(1024, device=device)
    summary_sum = text_sum.clone()
    tokens = count = 0
    was_training = system.training
    system.eval()
    try:
        for episode in dataset:
            features = features_from_episode(
                episode, system.plant.geometry, system.config
            ).to(device)
            for start, end in windows(episode, system.config, TrainMode.ALIGNMENT):
                _, hidden = system.context(
                    text_at(episode, float(episode.arrays["time"][start]))
                )
                usable = hidden[:, 1:, :][:, : max(0, token_budget - tokens)]
                if not usable.numel():
                    # With no instruction, use training targets only as an
                    # ordinary-text RMS reference. They never enter the trunk's
                    # conditioning stream (hidden stays empty), or held-out data.
                    reference = " ".join(
                        r["text"]
                        for r in episode.self_reports
                        if float(episode.arrays["time"][start])
                        <= r["time"]
                        <= float(episode.arrays["time"][end - 1])
                    )
                    if not reference:
                        continue
                    _, reference_hidden = system.context(reference)
                    usable = reference_hidden[:, 1:, :][
                        :, : max(0, token_budget - tokens)
                    ]
                    if not usable.numel():
                        continue
                pred = e(
                    features[start:end][None],
                    hidden,
                    times=episode.arrays["time"][start:end].to(device).float()[None],
                )
                output = e.summarize(pred.hidden) / e.projector_scale
                text_sum += usable.float().square().sum((0, 1))
                tokens += usable.shape[1]
                summary_sum += output.float().square().sum((0, 1))
                count += output.shape[1]
                if tokens >= token_budget:
                    break
            if tokens >= token_budget:
                break
        if tokens == 0 or count == 0:
            raise ValueError("No training text available for projector calibration")
        e.projector_scale.copy_(
            (text_sum / tokens).sqrt().clamp_min(1e-6)
            / (summary_sum / count).sqrt().clamp_min(1e-6)
        )
        e.projector_calibrated.fill_(True)
        e.projector_calibration_tokens.fill_(tokens)
    finally:
        system.train(was_training)
    return tokens


def windows(episode, config, mode):
    n = len(episode.arrays["time"])
    size = config["model"]["window"]
    if mode in (TrainMode.REGULATION, TrainMode.JOINT):
        size = config["training"]["regulation_ticks"] + round(
            config["runtime"]["brain_delay"] * 60
        )
    # No window receives text which arrived after its first tick.
    boundaries = {0, n}
    time = episode.arrays["time"]
    for e in episode.text:
        boundaries.add(min(n, int(torch.searchsorted(time, torch.tensor(e["time"])))))
    valid = episode.arrays["valid"]
    for i in range(1, n):
        if valid[i] != valid[i - 1]:
            boundaries.add(i)
    boundaries = sorted(boundaries)
    for begin, end in zip(boundaries, boundaries[1:]):
        if not valid[begin]:
            continue
        for start in range(begin, end, size):
            yield start, min(start + size, end)


def fit(system, dataset, out, *, epochs=1, max_steps=None, resume=None):
    config = system.config
    mode = system.mode
    if len(dataset) == 0:
        raise ValueError("No episodes in the requested split")
    if config["training"]["microbatch"] != 1:
        raise ValueError("V1 supports microbatch=1; use gradient accumulation")
    optimizer = torch.optim.AdamW(
        [p for p in system.parameters() if p.requires_grad],
        lr=config["training"]["lr"],
        weight_decay=config["training"]["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
    progress = {"epoch": 0, "episode": 0, "window": 0}
    if resume:
        # Optimizer parameter order must match the saved mode before construction.
        payload = load_checkpoint(
            resume,
            system,
            optimizer,
            scheduler=scheduler,
            dataset_hash=dataset.fingerprint,
            restore_rng=True,
        )
        if system.mode != mode:
            raise ValueError("Resume mode differs from requested training mode")
        progress = payload["progress"]
        if progress["epoch"] >= epochs or (
            max_steps is not None and system.optimizer_steps >= max_steps
        ):
            return []
    if (
        mode in (TrainMode.ALIGNMENT, TrainMode.REGULATION, TrainMode.JOINT)
        and not system.expression.projector_calibrated
    ):
        calibrate_language_projector(system, dataset)
    positives = torch.zeros(12)
    count = torch.zeros(12)
    for episode in dataset:
        labels = labels_for_episode(
            episode.arrays["realized"], config, episode.arrays["valid"]
        )
        known = labels["state_valid"][:, 12:24]
        positives += (labels["state"][:, 12:24] * known).sum(0)
        count += known.sum(0)
    probability = (positives / count.clamp_min(1)).clamp_min(1e-6)
    system.positive_weight = (
        ((1 - probability) / probability)
        .clamp_max(10)
        .to(next(system.parameters()).device)
    )
    system.train()
    optimizer.zero_grad(set_to_none=True)
    pending = 0
    records = []
    accum = config["training"]["accumulation"]

    def update():
        nonlocal pending
        if pending < accum:
            for param in system.parameters():
                if param.grad is not None:
                    param.grad.mul_(accum / pending)
        torch.nn.utils.clip_grad_norm_(
            [p for p in system.parameters() if p.requires_grad],
            config["training"]["clip_grad"],
        )
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        pending = 0
        system.optimizer_steps += 1
        system.trained = True
        system.trained_modes.add(mode.value)
        save_checkpoint(
            out,
            system,
            optimizer,
            scheduler=scheduler,
            progress=progress,
            dataset_hash=dataset.fingerprint,
        )

    for epoch in range(progress["epoch"], epochs):
        first = progress["episode"] if epoch == progress["epoch"] else 0
        for index in range(first, len(dataset)):
            episode = dataset[index]
            with torch.no_grad():
                features = features_from_episode(episode, system.plant.geometry, config)
            labels = labels_for_episode(
                episode.arrays["realized"], config, episode.arrays["valid"]
            )
            chunks = list(windows(episode, config, mode))
            first_window = (
                progress["window"]
                if index == first and epoch == progress["epoch"]
                else 0
            )
            for window, (start, end) in enumerate(chunks):
                if window < first_window:
                    continue
                losses, _ = system.loss_for_window(
                    episode, start, end, features, labels
                )
                progress = {"epoch": epoch, "episode": index, "window": window + 1}
                if not losses:
                    continue
                loss = sum(losses.values())
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite loss in {episode.identifier}")
                (loss / accum).backward()
                pending += 1
                records.append({k: float(v.detach()) for k, v in losses.items()})
                if pending == accum:
                    update()
                    if max_steps is not None and system.optimizer_steps >= max_steps:
                        return records
            progress = {"epoch": epoch, "episode": index + 1, "window": 0}
        progress = {"epoch": epoch + 1, "episode": 0, "window": 0}
    if pending:
        update()
    elif records:
        save_checkpoint(
            out,
            system,
            optimizer,
            scheduler=scheduler,
            progress=progress,
            dataset_hash=dataset.fingerprint,
        )
    if not records:
        raise ValueError(
            f"No usable supervision for mode {mode.value}; check display targets, self-reports and validity masks"
        )
    return records
