import math
import json
import random
import numpy as np
import pytest
import torch
from scipy.linalg import expm
from face.config import load_config
from face.dynamics import oscillator_step, ActuationPlant
from face.types import OscillatorState, Intent
from face.labels import CausalLabeler, labels_for_episode, prototypes
from face.model import ExpressionModel
from face.scheduler import BrainScheduler, BrainPhase
from face.losses import masked_mean
from face.training import ResearchSystem, save_checkpoint, load_checkpoint
from face.training import fit, prepared_windows, window_totals
from face.batches import collate, load_settings, prepare_dataset
from face.data import EpisodeDataset, features_from_episode


def test_exact_dynamics_independent_control_boundaries_and_gradients():
    c = load_config()
    for frequency in (6, 10, 20):
        z = 0.75
        w = 2 * math.pi * frequency
        dt = 1 / 60
        # Independent augmented state-space matrix exponential (position, velocity, input).
        matrix = np.array([[0, 1, 0], [-w * w, -2 * z * w, w * w], [0, 0, 0]])
        expected = expm(matrix * dt) @ np.array([0.2, -0.1, 0.8])
        target = torch.tensor([0.8], dtype=torch.float64, requires_grad=True)
        actual = oscillator_step(
            OscillatorState(
                torch.tensor([0.2], dtype=torch.float64),
                torch.tensor([-0.1], dtype=torch.float64),
            ),
            target,
            frequency,
            z,
            dt,
        )
        np.testing.assert_allclose(
            [actual.position.item(), actual.velocity.item()], expected[:2], rtol=1e-10
        )
        actual.position.sum().backward()
        assert torch.isfinite(target.grad).all() and target.grad.abs().sum() > 0
    plant = ActuationPlant(c)
    initial = OscillatorState(torch.zeros(1, 51), torch.zeros(1, 51))
    state = initial
    for t in range(180):
        command = torch.full((1, 51), 2.0 if t < 90 else -1.0)
        state = plant.actuator_step_only(command, state)
        assert (
            torch.isfinite(state.position).all()
            and (state.position >= 0).all()
            and (state.position <= 1).all()
        )
    assert state.position.max() < 1e-6
    zero = plant.actuator_step_only(torch.zeros(1, 51), initial)
    assert torch.equal(zero.position, initial.position)


def test_causal_labels_hysteresis_and_forecast_censoring():
    c = load_config()
    a = torch.zeros(90, 51)
    a[10:20] = prototypes()[0] * torch.linspace(0, 1, 10)[:, None]
    a[20:45] = prototypes()[0]
    a[45:65] = prototypes()[0] * torch.linspace(1, 0, 20)[:, None]
    labels = labels_for_episode(a, c)
    changed = a.clone()
    changed[50:] = torch.rand_like(changed[50:])
    assert torch.equal(
        labels["state"][:50], labels_for_episode(changed, c)["state"][:50]
    )
    stages = labels["state"][:, :4].argmax(-1)
    # Neutral raw stages need no derivative; the median window needs no
    # pre-reset stages, so a neutral start is known from its third frame.
    known = labels["state_valid"][:, 0]
    assert not known[:2].any() and known[2:].all()
    assert set(stages[known].tolist()) == {0, 1, 2, 3}
    assert (labels["state"][25:40, 4:12].argmax(-1) == 1).all()
    assert not labels["forecast_valid"][-1, :204].any()
    assert (
        labels["forecast_valid"][0, 205:].all()
        and not labels["forecast_valid"][-60:, 205:].any()
    )
    assert torch.allclose(labels["forecast"][0, 51:102], a[12])
    neutral = labels_for_episode(torch.zeros(90, 51), c)
    # Frames 0-1 may continue an unseen apex, so "no apex" starts at frame 2.
    assert not neutral["forecast_valid"][:2, 204].any()
    assert neutral["apex_censored"][2] and not neutral["apex_censored"][-1]
    assert not neutral["forecast_valid"][-1, 204]
    valid = torch.ones(90, dtype=torch.bool)
    valid[6] = False
    gaps = labels_for_episode(a, c, valid)
    assert not gaps["forecast_valid"][0, :51].any()
    # Blink/gaze alone do not change expression intensity/emotion.
    a = torch.zeros(1, 51)
    a[:, 8:18] = 1
    assert CausalLabeler(c).step(a[0])[0][:4].argmax() == 0
    labeler = CausalLabeler(c)
    active = []
    for value in (0.21, 0.15, 0.119):
        frame = torch.zeros(51)
        frame[43] = value
        state, known = labeler.step(frame)
        active.append((bool(state[18]), bool(known[18])))
    assert active == [(True, True), (True, True), (False, True)]
    # A flag starting inside its hysteresis band is unknown until it leaves it.
    labeler = CausalLabeler(c)
    frame = torch.zeros(51)
    frame[43] = 0.15
    assert not labeler.step(frame)[1][18]


def test_labels_are_censored_until_history_exists_after_each_reset():
    c = load_config()
    # Active stages need n derivative differences (n + 1 frames), then a median
    # window of known raw stages: the first known frame is n + median_frames.
    warmup = round(c["labels"]["smoothing_seconds"] * c["plant"]["hz"])
    warmup += c["labels"]["median_frames"]
    smile = prototypes()[0]
    # Counterexample: a smile held from the first frame has no observed onset.
    held = labels_for_episode(smile.expand(40, 51).clone(), c)
    stages = held["state"][:, :4].argmax(-1)
    known = held["state_valid"][:, 0]
    assert not known[: warmup - 1].any() and known[warmup - 1 :].all()
    assert not ((stages == 1) & known).any()
    assert (stages[known] == 2).all() and (held["state"][known, 5] == 1).all()
    # Emotion follows stage; asymmetry needs no history.
    assert torch.equal(held["state_valid"][:, 4], known)
    assert held["state_valid"][:, 24].all()
    # Time to apex never counts unknown stages: frames whose window starts
    # before the warm-up ends see the apex only where it is known.
    assert (held["forecast"][held["forecast_valid"][:, 204], 204] == 0).all()
    # Gap restart: the frame after a gap is unknown again, then recovers.
    valid = torch.ones(40, dtype=torch.bool)
    valid[20] = False
    gap = labels_for_episode(smile.expand(40, 51).clone(), c, valid)
    after = gap["state_valid"][:, 0]
    assert not gap["state_valid"][20].any()
    assert not after[21 : 21 + warmup - 1].any() and after[21 + warmup - 1 :].all()
    # Boundary: shorter than the warm-up yields masked stages without failing.
    short = labels_for_episode(smile.expand(warmup - 1, 51).clone(), c)
    assert not short["state_valid"][:, :12].any()
    assert not short["forecast_valid"][:, 204].any()
    # Intensity inside the neutral hysteresis band leaves the branch unknown.
    # Once it exits, the median still holds two band-time stages for 2 frames.
    band = torch.zeros(30, 51)
    band[:, 43] = 0.12
    band[25:, 43] = 0.5
    edge = labels_for_episode(band, c)
    assert not edge["state_valid"][:27, 0].any() and edge["state_valid"][27:, 0].all()


def test_scheduler_coalescing_revision_reset_and_trigger_edges():
    c = load_config()
    s = BrainScheduler(c)
    request = s.poll(0)
    assert s.phase == BrainPhase.PENDING
    assert s.poll(0.1, ["stage"]) is None and "stage" in s.coalesced
    assert s.complete(request, "result") and s.take_ready(0.59) is None
    assert s.take_ready(0.6) == "result" and s.phase == BrainPhase.IDLE
    second = s.poll(0.6)
    assert "stage" in second.reasons
    s.revise()
    assert not s.complete(second, "stale")
    state = torch.tensor([1.0, 0, 0, 0])
    forecast = torch.ones(217)
    command = torch.zeros(51)
    assert s.triggers(state, forecast, command, command) == []
    forecast[204] = 0
    assert s.triggers(state, forecast, command, command) == ["imminent_apex"]
    assert s.triggers(state, forecast, command, command) == []
    neutral = Intent.neutral(1)
    target = Intent(torch.ones(1, 96), torch.zeros(1, 1), torch.zeros(1, 12))
    filtered = s.filter_intent(neutral, target)
    assert 0 < filtered.z.mean() < 1 and 0 < filtered.gains.mean() < 1
    s.reset()
    assert s.poll(0) is not None


def test_trunk_causality_head_ranges_and_missing_loss():
    torch.manual_seed(1)
    c = load_config()
    m = ExpressionModel(c).eval()
    features = torch.randn(1, 6, 201) * 0.1
    features[..., :51] = 0.2
    text = torch.randn(1, 4, 1024)
    text_time = torch.tensor([[0, 0, 0.05, 0.08]])
    with torch.no_grad():
        first = m(features, text, text_times=text_time)
        changed = features.clone()
        changed[:, 3:] = torch.randn_like(changed[:, 3:])
        future_text = text.clone()
        future_text[:, 2:] = torch.randn_like(text[:, 2:]) * 100
        second = m(changed, future_text, text_times=text_time)
    assert torch.allclose(first.expression[:, :3], second.expression[:, :3], atol=1e-6)
    assert (first.forecast >= 0).all() and (first.forecast <= 1).all()
    assert first.next_state.shape[-1] == 99 and first.state.shape[-1] == 25
    neutral = Intent.neutral(1)
    assert torch.equal(neutral.command(first.expression), first.expression)
    value = torch.tensor([1.0, 2.0], requires_grad=True)
    loss = masked_mean(value, torch.zeros(2, dtype=torch.bool))
    loss.backward()
    assert loss == 0 and torch.equal(value.grad, torch.zeros(2))


def test_dataset_validation_and_checkpoint_round_trip(tmp_path):
    c = load_config()
    n = 8
    arrays = {
        "time": np.arange(n) / 60,
        "realized": np.zeros((n, 51), np.float32),
        "commands": np.zeros((n, 51), np.float32),
        "pca": np.zeros((n, 32), np.float32),
        "strain": np.zeros((n, 16), np.float32),
    }
    np.savez(tmp_path / "clip.npz", **arrays)
    row = {
        "id": "clip",
        "split": "train",
        "arrays": "clip.npz",
        "participant_id": "p1",
        "text": [],
    }
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(json.dumps(row))
    dataset = EpisodeDataset(manifest)
    episode = dataset[0]
    features = features_from_episode(episode, None, c)
    assert features.shape == (n, 201)
    system = ResearchSystem(c)
    optimizer = torch.optim.AdamW(
        [p for p in system.parameters() if p.requires_grad], lr=1e-4
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 0.9**step)
    # A single component update exercises nonempty Adam moments, not a training run.
    system.expression.state_head.weight.square().mean().backward()
    optimizer.step()
    scheduler.step()
    optimizer.zero_grad(set_to_none=True)
    path = tmp_path / "checkpoint.pt"
    save_checkpoint(
        path,
        system,
        optimizer,
        scheduler=scheduler,
        progress={"epoch": 0},
        dataset_hash=dataset.fingerprint,
    )
    expected_rng = (random.random(), np.random.rand(), torch.rand(1))
    expected_lr = scheduler.get_last_lr()
    before = system.expression.state_head.weight.detach().clone()
    with torch.no_grad():
        system.expression.state_head.weight.add_(1)
    payload = load_checkpoint(
        path,
        system,
        optimizer,
        scheduler=scheduler,
        dataset_hash=dataset.fingerprint,
        restore_rng=True,
    )
    assert (
        torch.equal(before, system.expression.state_head.weight)
        and not payload["trained"]
    )
    assert (random.random(), np.random.rand()) == expected_rng[:2]
    assert torch.equal(torch.rand(1), expected_rng[2])
    assert scheduler.get_last_lr() == expected_lr and optimizer.state
    manifest.write_text(
        json.dumps(row) + "\n" + json.dumps(row | {"id": "other", "split": "test"})
    )
    with pytest.raises(ValueError, match="crosses dataset splits"):
        EpisodeDataset(manifest)


def test_batched_windows_match_single_windows_and_padding_is_inert(tmp_path):

    torch.manual_seed(2)
    c = load_config()
    n = 14
    valid = np.ones(n, bool)
    valid[5:7] = False  # Two valid runs give windows of 5 and 7 ticks.
    arrays = {
        "time": np.arange(n) / 60,
        "realized": np.random.default_rng(0).uniform(0, 1, (n, 51)).astype(np.float32),
        "pca": np.random.default_rng(1).normal(size=(n, 32)).astype(np.float32),
        "strain": np.random.default_rng(2).normal(size=(n, 16)).astype(np.float32),
        "valid": valid,
    }
    np.savez(tmp_path / "clip.npz", **arrays)
    row = {"id": "clip", "split": "train", "arrays": "clip.npz", "text": []}
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(json.dumps(row))
    settings = load_settings()
    settings["throughput"].update(store=str(tmp_path / "store"), workers=0)
    dataset = EpisodeDataset(manifest)
    system = ResearchSystem(c).eval()
    system.positive_weight = torch.rand(12) + 0.5
    prepare_dataset(dataset, system, settings)
    episode = dataset[0]
    features = features_from_episode(episode, None, c)
    labels = labels_for_episode(episode.arrays["realized"], c, episode.arrays["valid"])
    stream = [w for _, _, w in prepared_windows(dataset, [0], system, True, 0)]
    assert [(w["start"], w["length"]) for w in stream] == [(0, 5), (7, 7)]
    with torch.no_grad():
        single = [
            system.loss_for_window(
                episode, w["start"], w["start"] + w["length"], features, labels
            )[0]
            for w in stream
        ]
        batch = collate(stream, "cpu")
        losses, _ = system.loss_for_batch(batch)
        for row_index, expected in enumerate(single):
            assert set(expected) == set(losses)
            for name, value in expected.items():
                assert torch.allclose(
                    losses[name][0][row_index], value, rtol=1e-5, atol=1e-7
                )
        # Padding after the short window cannot change any loss; a real tick can.
        totals = window_totals(losses)
        assert (totals > 0).all()
        batch["f"][0, 5:] = 100
        assert torch.equal(window_totals(system.loss_for_batch(batch)[0]), totals)
        batch["f"][0, 4] = 100
        changed = window_totals(system.loss_for_batch(batch)[0])
        assert changed[0] != totals[0] and changed[1] == totals[1]
    # Two usable windows make one rescaled partial optimizer step and a checkpoint.
    system.train()
    records = fit(system, dataset, tmp_path / "run.pt", settings=settings)
    assert len(records) == 1 and system.optimizer_steps == 1
    progress = torch.load(tmp_path / "run.pt", weights_only=True)["progress"]
    assert progress["epoch"] == 1 and progress["settings"] == settings
