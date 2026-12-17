"""Five explicit training modes. Importing or checking the package never trains it."""

from __future__ import annotations
from pathlib import Path
import json
import random
import sys
import time as clock
import numpy as np
import torch
from torch import nn
from .batches import (
    CONTROL_MODES,
    INTENT_MODES,
    LABEL_KEYS,
    REPORT_MODES,
    SENSING_MODES,
    collate,
    load_settings,
    prepare_dataset,
    prepare_window,
    text_at,
    window_stream,
    windows,
)
from .config import fingerprint
from .data import features_from_episode
from .dynamics import ActuationPlant
from .types import Intent, OscillatorState, TrainMode
from .model import ExpressionModel
from .labels import labels_for_episode
from .losses import sensing_losses, trajectory_loss, intent_priors, masked_mean

__all__ = ["TrainMode", "text_at", "windows"]


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def gradient_scale(value, scale):
    return value.detach() + (value - value.detach()) * scale


def window_totals(losses):
    """Per-window [B] sums of the loss terms each window actually has."""
    return sum(torch.where(present, value, 0) for value, present in losses.values())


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

    def batch_context(self, texts):
        """Right-padded text streams [B,L,1024] and their [B,L] validity."""
        if self.qwen is None:
            raise RuntimeError(
                "This training mode requires the real Qwen/Qwen3-0.6B checkpoint"
            )
        tokens = self.qwen.tokenize(texts, padding_side="right")
        mask = tokens["attention_mask"]
        # Batches are not cached: the cache key covers the whole padded batch.
        return self.qwen.front(tokens["input_ids"], mask), mask.bool()

    def loss_for_window(self, episode, start, end, features=None, all_labels=None):
        """One window through the batched path; ({}, prediction) when unsupervised."""
        device = next(self.expression.parameters()).device
        if features is None:
            with torch.no_grad():
                features = features_from_episode(
                    episode, self.plant.geometry, self.config
                )
        labels = all_labels
        if labels is None and self.mode in SENSING_MODES:
            labels = labels_for_episode(
                episode.arrays["realized"], self.config, episode.arrays["valid"]
            )
        if labels is not None:
            labels = {k: v.cpu() for k, v in labels.items()}
        w = prepare_window(
            episode, features.detach().cpu(), labels, start, end, self.mode, self.config
        )
        losses, prediction = self.loss_for_batch(collate([w], device))
        if not w["usable"]:
            return {}, prediction
        return {k: v[0] for k, (v, present) in losses.items() if present[0]}, prediction

    def loss_for_batch(self, batch):
        """Per-window losses {name: ([B] values, [B] presence)} from one padded pass.

        Each window's terms equal those of single-window training; padded ticks
        carry no supervision because every target mask is False there.
        """
        m = self.mode
        f, time, valid = batch["f"], batch["time"], batch["valid"]
        b, n = valid.shape
        device = f.device
        everyone = torch.ones(b, dtype=torch.bool, device=device)
        hidden = text_valid = None
        if m != TrainMode.SENSING:
            hidden, text_valid = self.batch_context(batch["texts"])
        neutral = self.expression(f, hidden, times=time, text_valid=text_valid)
        losses = {}
        if m in SENSING_MODES:
            terms = sensing_losses(
                neutral,
                {k: batch[k] for k in LABEL_KEYS},
                batch["next_target"],
                batch["next_valid"],
                self.config,
                getattr(self, "positive_weight", None),
                per_row=True,
            )
            losses.update({k: (v, everyone) for k, v in terms.items()})
        prediction = neutral
        if m in INTENT_MODES:
            if self.qwen is None:
                raise RuntimeError("Regulation requires real Qwen")
            # A request sees only observations available at its request tick.
            summary = self.expression.summarize(neutral.hidden[:, :1])
            prompt = self.qwen.tokenize(batch["texts"], chat=True, padding_side="left")
            brain, index = self.qwen.body_forward(
                prompt["input_ids"], summary, attention_mask=prompt["attention_mask"]
            )
            intent = self.expression.decode_intent(brain[:, index])
            t = torch.arange(n, device=device)[None]
            delay = batch["delay"][:, None]
            alpha = torch.where(
                t >= delay,
                1
                - torch.exp(
                    -(t - delay + 1) / (60 * self.config["runtime"]["intent_tau"])
                ),
                0.0,
            )[..., None]
            profile = Intent(
                intent.z[:, None] * alpha,
                1 + (intent.language[:, None] - 1) * alpha,
                1 + (intent.gains[:, None] - 1) * alpha,
            )
            prediction = self.expression(
                f, hidden, times=time, intent=profile, text_valid=text_valid
            )
            commands = profile.command(prediction.expression)
            losses["intent_prior"] = (
                intent_priors(intent, self.config, per_row=True),
                everyone,
            )
            if "gain_targets" in batch:
                losses["gain_profile"] = (
                    masked_mean(
                        (profile.gains - batch["gain_targets"]).square(),
                        batch["gain_mask"],
                        per_row=True,
                    ),
                    batch["has_gain"],
                )
        else:
            commands = prediction.expression
        if m in CONTROL_MODES and "display" in batch:
            start = batch["realized"]
            state = OscillatorState(start[:, 0], batch["velocity"].detach())
            realized = []
            for tick in range(n):
                if tick:
                    # Each window's actuator restarts from data after an invalid tick.
                    restart = ~valid[:, tick - 1, None]
                    state = OscillatorState(
                        torch.where(restart, start[:, tick], state.position),
                        torch.where(restart, 0, state.velocity),
                    )
                state = self.plant.actuator_step_only(commands[:, tick], state)
                realized.append(state.position)
            realized = torch.stack(realized, 1)
            regulation = m in INTENT_MODES
            reg_valid = batch["reg_valid"]
            losses["regulation" if regulation else "expression"] = (
                trajectory_loss(
                    realized,
                    batch["display"],
                    reg_valid,
                    self.config,
                    trigger=batch.get("trigger"),
                    regulation=regulation,
                ),
                batch["has_display"] & reg_valid.any(1),
            )
        if m in REPORT_MODES and batch["report_count"]:
            if self.qwen is None:
                raise RuntimeError("Alignment requires real Qwen")
            values, present = [], []
            for row, reports in enumerate(batch["reports"]):
                terms = []
                for tick, prompt_text, report in reports:
                    causal_hidden = gradient_scale(
                        neutral.hidden[row : row + 1, :tick],
                        self.config["training"]["language_gradient_scale"],
                    )
                    summary = self.expression.summarize(causal_hidden)
                    prompt = self.qwen.tokenize(prompt_text, chat=True)
                    ids = self.qwen.tokenizer(
                        report + self.qwen.tokenizer.eos_token,
                        return_tensors="pt",
                        add_special_tokens=False,
                        truncation=True,
                        max_length=self.config["model"]["max_new_tokens"],
                    )["input_ids"].to(device)
                    terms.append(
                        self.qwen.language_loss(prompt["input_ids"], summary, ids)
                    )
                values.append(torch.stack(terms).mean() if terms else f.new_zeros(()))
                present.append(bool(terms))
            losses["language"] = (
                torch.stack(values),
                torch.tensor(present, device=device),
            )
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


def apply_settings(system, settings):
    """Recomputation flags change speed and memory only, never results."""
    t = settings["throughput"]
    system.expression.checkpointing = t["trunk_checkpointing"]
    if system.qwen is not None:
        system.qwen.checkpoint_brain = t["brain_checkpointing"]


def stderr_log(message):
    print(message, file=sys.stderr, flush=True)


def epoch_order(n, seed, epoch, shuffle):
    if not shuffle:
        return list(range(n))
    generator = torch.Generator().manual_seed(seed * 1000003 + epoch)
    return torch.randperm(n, generator=generator).tolist()


def prepared_windows(dataset, order, system, labels_needed, workers):
    """(k, window index, prepared window) for every window of ``order[k]``."""
    rig = system.plant.geometry
    for k, index, (episode, features, labels, start, end) in window_stream(
        dataset,
        order,
        system.config,
        system.mode,
        rig.rig_hash if rig is not None else None,
        labels_needed,
        workers,
    ):
        yield (
            k,
            index,
            prepare_window(
                episode, features, labels, start, end, system.mode, system.config
            ),
        )


def fit(
    system,
    dataset,
    out,
    *,
    epochs=1,
    max_steps=None,
    resume=None,
    settings=None,
    log=stderr_log,
):
    """One optimizer step per ``accumulation`` usable windows, as one padded batch.

    The step loss is the mean of per-window losses, exactly the accumulated
    single-window objective; a final partial step averages its own windows.
    """
    config = system.config
    mode = system.mode
    settings = settings or load_settings()
    if len(dataset) == 0:
        raise ValueError("No episodes in the requested split")
    if config["training"]["microbatch"] != 1:
        raise ValueError("V1 supports microbatch=1; use gradient accumulation")
    device = next(system.parameters()).device
    parameters = [p for p in system.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        parameters,
        lr=config["training"]["lr"],
        weight_decay=config["training"]["weight_decay"],
        fused=device.type == "cuda",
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
    apply_settings(system, settings)
    store = prepare_dataset(dataset, system, settings, log)
    if (
        mode in REPORT_MODES + INTENT_MODES
        and not system.expression.projector_calibrated
    ):
        calibrate_language_projector(system, dataset)
    positives, count = store.flag_rates(dataset)
    probability = (positives.float() / count.float().clamp_min(1)).clamp_min(1e-6)
    system.positive_weight = ((1 - probability) / probability).clamp_max(10).to(device)
    system.train()
    optimizer.zero_grad(set_to_none=True)
    accum = config["training"]["accumulation"]
    schedule = settings["schedule"]
    metrics = Path(out).with_suffix(".metrics.jsonl")
    records = []
    saved_at = reported_at = clock.monotonic()
    window_count = 0
    interval = {}

    def checkpoint():
        nonlocal saved_at
        save_checkpoint(
            out,
            system,
            optimizer,
            scheduler=scheduler,
            progress={**progress, "settings": settings},
            dataset_hash=dataset.fingerprint,
        )
        saved_at = clock.monotonic()

    def report(force=False):
        nonlocal reported_at, window_count
        now = clock.monotonic()
        if not interval or (not force and now - reported_at < schedule["log_seconds"]):
            return
        line = {
            "step": system.optimizer_steps,
            "epoch": progress["epoch"],
            "episode": progress["episode"],
            "windows_per_second": window_count / max(now - reported_at, 1e-9),
            "losses": {k: s / n for k, (s, n) in interval.items()},
        }
        metrics.parent.mkdir(parents=True, exist_ok=True)
        with metrics.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(line) + "\n")
        log(json.dumps(line))
        interval.clear()
        reported_at, window_count = now, 0

    def step(batch_windows):
        nonlocal window_count
        losses, _ = system.loss_for_batch(collate(batch_windows, device))
        totals = window_totals(losses)
        (totals.sum() / len(batch_windows)).backward()
        names = list(losses)
        # One host read per step: finiteness, per-term sums and window counts.
        summary = torch.stack(
            [torch.isfinite(totals).all().float()]
            + [torch.where(p, v.detach(), 0).sum().float() for v, p in losses.values()]
            + [p.sum().float() for _, p in losses.values()]
        ).tolist()
        if not summary[0]:
            finite = torch.isfinite(totals).tolist()
            bad = [w["id"] for w, ok in zip(batch_windows, finite) if not ok]
            raise FloatingPointError(f"Non-finite loss in {bad}")
        torch.nn.utils.clip_grad_norm_(parameters, config["training"]["clip_grad"])
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        system.optimizer_steps += 1
        system.trained = True
        system.trained_modes.add(mode.value)
        record = {}
        sums, counts = summary[1 : 1 + len(names)], summary[1 + len(names) :]
        for name, total, n in zip(names, sums, counts):
            if n:
                record[name] = total / n
                s, c = interval.get(name, (0.0, 0))
                interval[name] = (s + total, c + int(n))
        records.append(record)
        window_count += len(batch_windows)

    pending = []
    stopped = False
    for epoch in range(progress["epoch"], epochs):
        order = epoch_order(
            len(dataset), config["training"]["seed"], epoch, schedule["shuffle"]
        )
        first = progress["episode"] if epoch == progress["epoch"] else 0
        skip = progress["window"] if epoch == progress["epoch"] else 0
        stream = prepared_windows(
            dataset,
            order[first:],
            system,
            mode in SENSING_MODES,
            settings["throughput"]["workers"],
        )
        for k, index, window in stream:
            if k == 0 and index < skip:
                continue
            # Progress names the next unconsumed window of the shuffled order.
            progress = {"epoch": epoch, "episode": first + k, "window": index + 1}
            if not window["usable"]:
                continue
            pending.append(window)
            if len(pending) < accum:
                continue
            step(pending)
            pending = []
            report()
            if max_steps is not None and system.optimizer_steps >= max_steps:
                stopped = True
                break
            if clock.monotonic() - saved_at >= schedule["checkpoint_minutes"] * 60:
                checkpoint()
        if stopped:
            break
        progress = {"epoch": epoch + 1, "episode": 0, "window": 0}
    if pending:
        step(pending)
    report(force=True)
    if records:
        checkpoint()
    else:
        raise ValueError(
            f"No usable supervision for mode {mode.value}; check display targets, self-reports and validity masks"
        )
    return records
