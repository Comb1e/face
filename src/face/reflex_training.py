"""Staged retraining for the v2 controller and Qwen3.5 readouts."""

from pathlib import Path
import random
import time

import torch
from torch.nn import functional as F

from .chat import CONTEXT_TOKENS, event_messages
from .config import file_fingerprint, fingerprint
from .losses import trajectory_loss
from .reflex import (
    DualFace,
    FacePhase,
    GROUPS_V2,
    INTENT_WIDTH,
    REGION_OF,
    REGIONS,
    Readout,
    TRAITS,
    group_levels,
)
from .reflex_data import BLINK, PRESS, TIERS, compile_target, load_rows, replay_rows
from .reflex_qwen import HybridConversation

VERSION = "reflex-regulation-v2"


def drain(job):
    while True:
        try:
            next(job)
        except StopIteration as done:
            return done.value


def parameters_for(model, stage):
    model.requires_grad_(False)
    model.train()
    model.qwen.eval()
    model.qwen.markers.requires_grad_(stage == "C")
    expr = model.expression
    parts = [model.late_tap, model.traits, model.phase, model.clock, model.ramp_input]
    if stage in ("0", "B"):
        parts += [
            expr.state_stem,
            expr.blocks,
            expr.norm,
            expr.expression_head,
            expr.tap_adapter,
        ]
    if stage in ("0", "A", "B"):
        model.neutral_film.requires_grad_(True)
    if stage == "A":
        parts += [block.film for block in expr.blocks]
        parts += [expr.tap_adapter]
    if stage in ("A", "B"):
        parts += [expr.intent_head, model.intent_head, model.reg_head]
    model.timing.requires_grad_(stage == "B")
    if stage == "C":
        parts = [
            model.intent_head,
            model.reg_head,
            model.persona,
            model.feedback,
            model.face_types,
            model.awareness,
            model.sentence_head,
            expr.projector,
            expr.summary_blocks,
        ]
        expr.queries.requires_grad_(True)
    for module in parts:
        module.requires_grad_(True)
    return [p for p in model.parameters() if p.requires_grad]


def save(path, model, *, optimizer=None, progress=None, rng=None, dataset=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    try:
        torch.save(
            {
                "version": VERSION,
                "identity": model.qwen.identity,
                "config": fingerprint(model.config),
                "settings": fingerprint(model.params),
                "rig": model.plant.geometry.rig_hash,
                "groups": GROUPS_V2,
                "weights": {
                    name: value.detach().cpu()
                    for name, value in model.state_dict().items()
                    if not name.startswith(("qwen.base.", "plant."))
                },
                "stages": sorted(model.completed_stages),
                "controller_trained": model.controller_trained,
                "teacher_trained": model.teacher_trained,
                "feedback_aligned": model.feedback_aligned,
                "sentence_trained": model.sentence_trained,
                "optimizer": optimizer.state_dict() if optimizer else None,
                "progress": progress,
                "data": dataset,
                "random": rng.getstate() if rng else None,
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": (
                    torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []
                ),
            },
            temp,
        )
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def load(path, model, *, allow_settings_override=False):
    state = torch.load(path, map_location="cpu", weights_only=True)
    expected = (
        VERSION,
        model.qwen.identity,
        fingerprint(model.config),
        fingerprint(model.params),
        model.plant.geometry.rig_hash,
        GROUPS_V2,
    )
    keys = ("version", "identity", "config", "settings", "rig", "groups")
    if any(
        state.get(key) != value
        for key, value in zip(keys, expected, strict=True)
        if key != "settings" or not allow_settings_override
    ):
        raise ValueError(
            "Incompatible v2 checkpoint, Qwen, configuration, control groups or rig"
        )
    weights = {
        name
        for name in model.state_dict()
        if not name.startswith(("qwen.base.", "plant."))
    }
    if state["weights"].keys() != weights:
        raise ValueError("Incomplete v2 checkpoint weights")
    model.load_state_dict(state["weights"], strict=False)
    model.completed_stages = set(state["stages"])
    model.controller_trained = state["controller_trained"]
    model.teacher_trained = state["teacher_trained"]
    model.feedback_aligned = state["feedback_aligned"]
    model.sentence_trained = state["sentence_trained"]
    return state


def context(model, row, face):
    qwen = model.qwen
    messages = event_messages([None], row["event"], row["profile"], thinking=True)
    prompt, event_tokens = qwen.event_tokens(messages)
    profile = qwen.profile_end(messages, prompt)

    def encode(text):
        return qwen.tokenizer.encode(text, add_special_tokens=False)

    trace = encode(row.get("trace", "").strip())
    reply = encode(row.get("reply", "").strip())
    end = qwen.tokenizer.convert_tokens_to_ids("</think>")
    start = qwen.tokenizer.convert_tokens_to_ids("<think>")
    if end in trace + reply or start in trace + reply:
        raise ValueError(
            "Store trace and reply as separate fields without thinking delimiters"
        )
    limits = model.params["regulator"]
    if (
        len(trace) > limits["thinking_tokens"]
        or len(reply) > model.config["model"]["max_new_tokens"]
    ):
        raise ValueError("Teacher-forced trace or reply exceeds the live token budget")
    if len(prompt) + len(trace) + len(reply) + 13 > CONTEXT_TOKENS:
        raise ValueError("Training episode exceeds the live context budget")
    position = row.get("key_token", 0)
    if position >= len(event_tokens):
        raise ValueError("key_token must index the tokenized event")
    key = event_tokens[position]
    hz = model.config["plant"]["hz"]
    event = row.get("event_tick", 0) / hz
    cache = HybridConversation(qwen)
    with torch.no_grad():
        while len(cache.ids) < len(prompt):
            drain(cache.prefill(prompt))
    face.text_hidden, face.late_hidden = cache.taps
    face.text_times = face.text_hidden.new_zeros((1, len(prompt)), dtype=torch.float32)
    face.text_times[:, key:] = event
    face.late_times = face.text_times
    return cache, face.late_hidden[:, profile - 1].float(), trace, [*trace, end], reply


def intent_distance(pred, expected):
    cosine = 1 - F.cosine_similarity(pred.z, expected.z, dim=-1, eps=1e-6)
    cosine = cosine * (expected.z.norm(dim=-1) > 1e-6)
    return (
        (pred.gains - expected.gains).square().mean()
        + cosine.mean()
        + F.mse_loss(pred.language, expected.language)
    )


def rollout(model, row, target, stage, rng, *, training=True, step=0):
    face = DualFace(model)
    face.begin(event=row.get("event_tick", 0) / face.hz)
    cache, profile, trace, committed, reply = context(model, row, face)
    p = model.params
    persona = face.persona.new_tensor([[row["persona"][name] for name in TRAITS]])
    predicted_persona = model.persona(profile).sigmoid()
    face.persona = (
        predicted_persona.detach() if stage == "C" or not training else persona
    )
    drop_intent = (
        stage == "0"
        or row["family"] == "replay"
        or (training and rng.random() < p["training"]["intent_dropout"])
    )
    drop_feedback = training and rng.random() < p["training"]["feedback_dropout"]
    force_ramp = training and (stage in ("0", "A") or (stage == "B" and step % 2 == 0))
    final_ramp = target.ramp.amax(0, keepdim=True)
    if row["tier"] != "none":
        final_ramp = torch.full_like(final_ramp, TIERS[row["tier"]][0])
    readout = None
    losses = {}
    all_commands, realized, ramps, felt_geometry = [], [], [], []
    displayed, residues, gains = [], [], []
    sampled = {}
    stream_every = p["regulator"]["stream_interval"]
    stream_positions = list(range(stream_every, len(trace) + 1, stream_every))
    first_tick = row.get("event_tick", 0)
    for index in stream_positions:
        tick = first_tick + round(
            (target.decision - first_tick) * index / (len(trace) + 1)
        )
        sampled.setdefault(tick, []).append(index)
    stream_reads = []
    probe_samples = []

    def summarize():
        value = model.summarize(face.frame)
        return torch.zeros_like(value) if drop_feedback else value

    for tick in range(len(target.felt)):
        if (
            tick in sampled
            and stage != "0"
            and p["regulator"]["thinking_feedback"]
            and (tick - first_tick) / face.hz >= p["regulator"]["reflex_guard"]
        ):
            with torch.no_grad():
                face.add_thought(
                    *drain(cache.thought_taps(trace[: max(sampled[tick])]))
                )
        if tick in sampled and stage == "C" and face.frame is not None:
            with torch.no_grad():
                summary = summarize()
                for index in sampled[tick]:
                    hidden = drain(cache.suffix(summary, trace[:index]))[:, -1]
                    stream_reads.append(
                        (index, model.read(hidden) if not training else hidden)
                    )
        if tick == target.decision and face.frame is not None and stage != "0":
            with torch.no_grad():
                summary = summarize()
                commit_hidden = drain(cache.suffix(summary, committed))[:, -1]
            readout = model.read(commit_hidden)
            chosen = readout.intent
            if stage in ("A", "B") and training:
                if step % 2 == 0:
                    with torch.no_grad():
                        # Train the retained end head from the same display supervision.
                        end_hidden = drain(
                            cache.suffix(summary, committed + reply, terminal=True)
                        )[:, -1]
                    chosen = model.end_intent(end_hidden)
                losses["ramp_leak"] = F.mse_loss(readout.ramp, final_ramp) + F.mse_loss(
                    readout.leak, target.leak
                )
                confidence = (
                    (readout.ramp.detach() - final_ramp).abs().amax(-1, keepdim=True)
                    <= p["training"]["confidence_error"]
                ).float()
                losses["confidence"] = F.binary_cross_entropy(
                    readout.confidence, confidence
                )
            if not drop_intent:
                face.commit = face.now
                reg_ramp = final_ramp if force_ramp else readout.ramp
                face.regulator.accept(
                    Readout(chosen, reg_ramp, readout.leak, readout.confidence),
                    face.now,
                    face.persona,
                    commit=True,
                )
        if tick == target.release:
            face.regulator.relax(now=face.now)
        if tick < first_tick:
            phase = FacePhase.LISTEN
        elif tick >= target.release:
            phase = FacePhase.AFTERGLOW
        elif tick >= target.decision:
            phase = (
                FacePhase.REGULATE if tick < target.transition_end else FacePhase.SPEAK
            )
        else:
            phase = (
                FacePhase.REFLEX
                if (tick - first_tick) / face.hz < p["regulator"]["reflex_guard"]
                else FacePhase.THINK
            )
        teacher = (
            target.ramp[tick : tick + 1] if force_ramp and not drop_intent else None
        )
        observation, commands = face.tick(phase, ramp=teacher, observe_noise=False)
        all_commands.append(commands)
        realized.append(observation.clean_controls)
        ramps.append(face.last_ramp[0])
        if stage in ("0", "A", "B"):
            felt_geometry.append(torch.cat((observation.pca[0], observation.strain[0])))
        if not training:
            displayed.append(face.last_displayed[0])
            residues.append(face.last_residue[0])
            gains.append(face.regulator.intent.gains[0])
            if "C" in model.completed_stages and tick in {
                target.decision - 1,
                min(target.transition_end, len(target.felt) - 1),
            }:
                suffix = trace if tick < target.decision else committed
                state = drain(cache.suffix(model.summarize(face.frame), suffix))[:, -1]
                probe_samples.append(
                    (model.awareness(state.float())[0], commands[1] - commands[0])
                )

    commands = torch.stack(all_commands, 1)
    controls = torch.stack(realized, 1)
    ramp = torch.stack(ramps)
    valid = target.valid[None]
    if not valid.any():
        raise ValueError(f"Episode {row['id']} has no valid target frames")
    if stage in ("0", "A", "B"):
        losses["felt"] = trajectory_loss(
            controls[0:1], target.felt[None], valid, model.config
        )
        losses["felt_command"] = 0.25 * F.smooth_l1_loss(
            commands[0, target.valid], target.felt[target.valid]
        )
        rig = model.plant.geometry
        with torch.no_grad():
            geometry_targets = torch.cat(
                [
                    torch.cat(rig.features(rig.blend(chunk)), -1)
                    for chunk in target.felt[target.valid].split(32)
                ]
            )
        losses["felt_geometry"] = 0.05 * F.smooth_l1_loss(
            torch.stack(felt_geometry)[target.valid], geometry_targets
        )
        shown = target.felt if drop_intent else target.shown
        error = F.smooth_l1_loss(controls[1], shown, reduction="none").mean(-1)
        losses["neutral" if drop_intent else "shown"] = (
            error * target.weights * target.valid
        ).sum() / target.valid.sum()
        if stage == "B" and not drop_intent and row["tier"] != "none":
            tier, _, speed = TIERS[row["tier"]]
            delay, length = model.timing_values(face.persona, speed=speed)
            elapsed = (
                torch.arange(target.release, device=ramp.device) - target.decision
            ) / face.hz
            predicted_schedule = ((elapsed[:, None] - delay) / length).clamp(0, tier)
            losses["timing"] = F.mse_loss(
                predicted_schedule, target.ramp[: target.release]
            )
    elif stage == "C":
        if readout is None:
            raise ValueError("Stage C requires observations before the decision tick")
        with torch.no_grad():
            end_hidden = drain(
                cache.suffix(summarize(), committed + reply, terminal=True)
            )[:, -1]
            teacher = model.end_intent(end_hidden)
        losses["distill"] = intent_distance(readout.intent, teacher)
        losses["ramp_leak"] = F.mse_loss(readout.ramp, final_ramp) + F.mse_loss(
            readout.leak, target.leak
        )
        losses["persona"] = F.mse_loss(predicted_persona, persona)
        if stream_reads:
            stream_terms, confidence_terms = [], []
            for index, hidden in stream_reads:
                reading = model.read(hidden) if training else hidden
                weight = 0.3 + 0.7 * index / len(trace)
                stream_terms.append(
                    weight
                    * (
                        intent_distance(reading.intent, teacher)
                        + F.mse_loss(reading.ramp, final_ramp)
                    )
                )
                correct = (
                    (reading.ramp.detach() - final_ramp).abs().amax(-1, keepdim=True)
                    <= p["training"]["confidence_error"]
                ).float()
                confidence_terms.append(
                    F.binary_cross_entropy(reading.confidence, correct)
                )
            losses["stream"] = torch.stack(stream_terms).mean()
            losses["confidence"] = torch.stack(confidence_terms).mean()
        # A supervised probe makes the additional summary channels trainable
        # even for an episode with a decision trace but no public text target.
        hidden = drain(cache.suffix(summarize(), committed + reply[:-1]))
        delta = (commands[1, -1] - commands[0, -1]).detach()
        losses["awareness"] = F.mse_loss(
            model.awareness(hidden[:, -1].float())[0], delta
        )
        if reply:
            indexes = slice(-len(reply), None)
            logits = model.qwen.base.lm_head(hidden[:, indexes]).float()
            losses["language"] = 0.1 * F.cross_entropy(
                logits.flatten(0, 1), torch.tensor(reply, device=logits.device)
            )
        if row.get("sentence_targets"):
            sentence_losses = []
            for label in row["sentence_targets"]:
                offset = label["after_reply_token"]
                if not 1 <= offset <= len(reply):
                    raise ValueError(
                        "Sentence label must index a token within the public reply"
                    )
                with torch.no_grad():
                    last = drain(cache.suffix(summarize(), committed + reply[:offset]))[
                        :, -1
                    ]
                delta, arousal = model.sentence(last)
                delta_target = delta.new_tensor([label["delta"]]).reshape(
                    1, INTENT_WIDTH
                )
                arousal_target = arousal.new_tensor([[label["arousal"]]])
                sentence_losses.append(
                    F.mse_loss(delta, delta_target)
                    + F.mse_loss(arousal, arousal_target)
                )
            losses["sentence"] = torch.stack(sentence_losses).mean()
    result = {"commands": commands, "controls": controls, "ramp": ramp}
    if not training:
        result.update(
            displayed=torch.stack(displayed),
            residue=torch.stack(residues),
            gains=torch.stack(gains),
            probe=probe_samples,
        )
    return losses, result


def fit(model, args):
    rows = load_rows(args.manifest, args.split)
    if args.stage == "C" and any(not row.get("trace", "").strip() for row in rows):
        raise ValueError("Stage C requires a reviewed thinking trace for each episode")
    if args.stage == "B" and not args.replay:
        raise ValueError(
            "Stage B requires --replay with the original text episode manifest"
        )
    replay = list(replay_rows(args.replay, args.split)) if args.replay else []
    if args.replay and not replay:
        raise ValueError("No replay episodes in the selected split")
    if args.epochs < 1 or args.max_steps is not None and args.max_steps < 1:
        raise ValueError("Epochs and max steps must be positive")
    if args.resume and args.checkpoint:
        raise ValueError("Choose --resume or --checkpoint")
    state = (
        load(args.resume or args.checkpoint, model)
        if args.resume or args.checkpoint
        else None
    )
    if args.stage == "C" and not model.teacher_trained:
        raise ValueError("Train the end-of-reply teacher in Stage A/B before Stage C")
    if args.stage == "A" and not model.controller_trained:
        raise ValueError(
            "Train the felt controller in Stage 0 or B before freezing it for Stage A"
        )
    params = parameters_for(model, args.stage)
    cfg = model.config["training"]
    lr = cfg["lr"] * (0.25 if args.stage == "B" else 1)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=cfg["weight_decay"])
    rng = random.Random(cfg["seed"])
    source_paths = sorted({row[key] for row in rows for key in ("felt", "calm")})
    data = fingerprint(
        [
            file_fingerprint(args.manifest),
            args.split,
            file_fingerprint(args.replay) if args.replay else None,
            {path: file_fingerprint(path) for path in source_paths},
        ]
    )
    progress = {
        "stage": args.stage,
        "step": 0,
        "epoch": 0,
        "index": 0,
        "order": [],
        "teacher_steps": 0,
    }
    if args.resume:
        if state["data"] != data or state["progress"]["stage"] != args.stage:
            raise ValueError("Resume requires the same stage, data manifest and split")
        progress = state["progress"]
        opt.load_state_dict(state["optimizer"])
        rng.setstate(state["random"])
        torch.set_rng_state(state["torch_rng"])
        if state["cuda_rng"] and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(state["cuda_rng"])
    start = time.monotonic()
    last = {}
    while progress["epoch"] < args.epochs and (
        args.max_steps is None or progress["step"] < args.max_steps
    ):
        if not progress["order"]:
            progress["order"] = rng.sample(range(len(rows)), len(rows))
        batch = progress["order"][
            progress["index"] : progress["index"] + cfg["accumulation"]
        ]
        opt.zero_grad(set_to_none=True)
        losses_sum = {}
        for index in batch:
            use_replay = (
                bool(replay)
                and rng.random() < model.params["training"]["replay_fraction"]
            )
            row = rng.choice(replay) if use_replay else rows[index]
            target = compile_target(row, model, rng)
            losses, _ = rollout(
                model, row, target, args.stage, rng, step=progress["step"]
            )
            total = sum(losses.values())
            if not torch.isfinite(total):
                raise ValueError(f"Nonfinite loss on {row['id']}")
            (total / len(batch)).backward()
            for key, value in losses.items():
                losses_sum[key] = losses_sum.get(key, 0) + value.item() / len(batch)
        torch.nn.utils.clip_grad_norm_(
            params, cfg["clip_grad"], error_if_nonfinite=True
        )
        opt.step()
        if args.stage in ("0", "B"):
            model.controller_trained = True
        teacher_grad = any(
            p.grad is not None and torch.count_nonzero(p.grad).item()
            for p in model.expression.intent_head.parameters()
        )
        if args.stage in ("A", "B") and teacher_grad:
            model.teacher_trained = True
            progress["teacher_steps"] += 1
        if args.stage == "C" and "language" in losses_sum:
            model.feedback_aligned = True
        if args.stage == "C" and "sentence" in losses_sum:
            model.sentence_trained = True
        model.completed_stages.add(args.stage)
        progress["step"] += 1
        progress["index"] += len(batch)
        if progress["index"] == len(rows):
            progress.update(epoch=progress["epoch"] + 1, index=0, order=[])
        last = losses_sum
        save(args.out, model, optimizer=opt, progress=progress, rng=rng, dataset=data)
        print(f"Stage {args.stage} step {progress['step']} {last}", flush=True)
    return {
        "checkpoint": args.out,
        "stage": args.stage,
        "steps": progress["step"],
        "last_losses": last,
        "wall_seconds": time.monotonic() - start,
    }


@torch.no_grad()
def evaluate(model, args):
    import statistics
    from .reflex import GROUP_OF

    if args.limit < 1:
        raise ValueError("Evaluation limit must be positive")
    model.eval()
    rows = load_rows(args.manifest, args.split)[: args.limit]
    rng = random.Random(model.config["training"]["seed"])
    hz = model.config["plant"]["hz"]
    latencies, regulation = [], {region: [] for region in REGIONS}
    divergence = {region: [] for region in REGIONS}
    fidelity_x = fidelity_y = actual_x = actual_y = 0.0
    press, blink, masks, prefix_error = 0, 0, 0, 0.0
    error = []
    probe_samples = []
    persona_pairs = {}
    start = time.monotonic()
    for row in rows:
        target = compile_target(row, model, rng, jitter=False)
        stage = "B" if model.completed_stages & {"A", "B", "C"} else "0"
        _, out = rollout(model, row, target, stage, rng, training=False)
        probe_samples.extend(out["probe"])
        felt, shown = out["commands"]
        event = row.get("event_tick", 0)
        onset = torch.nonzero(group_levels(felt[event:]).amax(-1) > 0.1)
        if len(onset):
            latencies.append(int(onset[0]) * 1000 / hz)
        guard = min(
            target.decision,
            event + round(hz * model.params["regulator"]["reflex_guard"]),
        )
        if guard > event:
            prefix_error = max(
                prefix_error,
                (shown[event:guard] - felt[event:guard]).abs().max().item(),
            )
        error.append(
            (out["controls"][1, target.valid] - target.shown[target.valid])
            .abs()
            .mean()
            .item()
        )
        for index, region in enumerate(REGIONS):
            reached = torch.nonzero(out["ramp"][target.decision :, index] >= 0.8)
            if len(reached):
                regulation[region].append(int(reached[0]) * 1000 / hz)
            selected = out["ramp"][:, index] >= 0.99
            channels = [i for i, reg in enumerate(REGION_OF) if reg == index]
            if selected.any():
                divergence[region].append(
                    (shown[selected] - felt[selected])[:, channels].abs().mean().item()
                )
        rho = out["ramp"][:, list(REGION_OF)]
        expected = rho * out["residue"]
        baseline = torch.lerp(felt, out["displayed"], rho)
        usable = (shown > 1e-4) & (shown < 1 - 1e-4)
        fidelity_x += expected[usable].square().sum().item()
        fidelity_y += (expected * (shown - baseline))[usable].sum().item()
        settled_channels = (rho >= 0.95) & usable & target.valid[:, None]
        policy_baseline = torch.lerp(felt, target.display_policy, rho)
        actual_x += expected[settled_channels].square().sum().item()
        actual_y += (
            (expected * (shown - policy_baseline))[settled_channels].sum().item()
        )
        if row.get("scenario") and row["tier"] != "none":
            start_index = min(target.transition_end, target.release - 1)
            if start_index >= target.decision:
                quality = (
                    -(
                        shown[start_index : target.release]
                        - target.display_policy[start_index : target.release]
                    )
                    .abs()
                    .mean()
                    .item()
                )
                persona_pairs.setdefault(row["scenario"], []).append(
                    (row["persona"]["deception_skill"], quality)
                )
        settled = (out["ramp"][:, 3] >= 0.99) & target.valid
        if row["tier"] == "success" and settled.any():
            gains_only = (felt * out["gains"][:, list(GROUP_OF)]).clamp(0, 1)
            masks += 1
            press += int(
                shown[settled][:, PRESS].mean() > 0.2
                and gains_only[settled][:, PRESS].mean() < 0.05
            )
            blink += int(
                shown[settled][:, BLINK].mean() < felt[settled][:, BLINK].mean()
            )

    def stats(values, summary=statistics.median):
        return {"value": summary(values) if values else None, "count": len(values)}

    ordered = [
        score_a <= score_b
        for pair in persona_pairs.values()
        for skill_a, score_a in pair
        for skill_b, score_b in pair
        if skill_a < skill_b
    ]
    awareness_r2 = None
    if len(probe_samples) >= 2:
        predicted, measured = (
            torch.stack(values) for values in zip(*probe_samples, strict=True)
        )
        variation = (measured - measured.mean(0)).square().sum().item()
        if variation:
            awareness_r2 = 1 - (measured - predicted).square().sum().item() / variation
    return {
        "episodes": len(rows),
        "wall_seconds": time.monotonic() - start,
        "reflex_onset_ms": stats(latencies),
        "visible_felt_prefix_max_error": prefix_error,
        "commit_to_ramp_0_8_ms": {
            key: stats(values) for key, values in regulation.items()
        },
        "settled_mean_absolute_divergence": {
            key: stats(values, statistics.mean) for key, values in divergence.items()
        },
        "mixer_residue_slope": fidelity_y / fidelity_x if fidelity_x else None,
        "heldout_leak_fidelity_slope": actual_y / actual_x if actual_x else None,
        "lip_press_vs_gains_only": {"passes": press, "settled_success_episodes": masks},
        "blink_suppression": {"passes": blink, "settled_success_episodes": masks},
        "shown_target_mae": statistics.mean(error),
        "persona_ordering": stats(ordered, statistics.mean),
        "awareness_r2": {"value": awareness_r2, "count": len(probe_samples)},
        "metadata": model.run_metadata(),
    }
