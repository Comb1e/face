"""Opt-in: one real checkpoint load, bounded gradient checks, no optimizer training."""

import os
import json
import time as wall_time
from pathlib import Path
import pytest
import torch
from unittest.mock import patch
from face.config import load_config
from face.types import Episode
from face.training import ResearchSystem, TrainMode

pytestmark = pytest.mark.qwen


@pytest.fixture(scope="module")
def real_qwen():
    if os.getenv("FACE_TEST_QWEN") != "1":
        pytest.skip("Set FACE_TEST_QWEN=1 for real-weight integration")
    from face.qwen import QwenBridge

    c = load_config()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    bridge = QwenBridge(c, device=device, local_files_only=True).eval()
    yield c, bridge, device
    del bridge
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def test_real_split_decode_injection_and_all_training_modes(real_qwen):
    c, q, device = real_qwen
    assert q.base.lm_head.weight.data_ptr() == q.decoder.embed_tokens.weight.data_ptr()
    tokens = q.tokenize("Describe a smile.", chat=True)
    bounded = q.tokenize("long " * 256, chat=True)
    assert bounded["input_ids"].shape[1] == 128
    assert "</think>" in q.tokenizer.decode(bounded["input_ids"][0])
    with torch.no_grad():
        original = q.base(**tokens, use_cache=False).logits
        split = q.split_logits(tokens["input_ids"], tokens["attention_mask"])
        assert torch.equal(original.argmax(-1), split.argmax(-1))
        assert torch.allclose(original, split, atol=0.02, rtol=0.01)
        expected = q.base.generate(
            **tokens, do_sample=False, max_new_tokens=3, use_cache=False
        )
        assert torch.equal(expected, q.greedy_without_body(tokens["input_ids"], 3))
    q.train()
    body = torch.randn(1, 8, 1024, device=device, requires_grad=True)
    with patch.object(q, "_layers", wraps=q._layers) as layers:
        h, index = q.body_forward(tokens["input_ids"], body)
        front, brain = layers.call_args_list
        p = tokens["input_ids"].shape[1]
        assert front.args[0].shape[1] == p and brain.args[0].shape[1] == p + 11
        assert torch.equal(brain.args[3], torch.arange(p + 11, device=device)[None])
        assert brain.args[4].shape == (1, p + 11) and brain.args[4].all()
    h[:, index].float().square().mean().backward()
    assert body.grad is not None and body.grad.norm() > 0
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0
        for name, p in q.named_parameters()
        if "lora_" in name
    )
    assert all(
        p.grad is None
        for name, p in q.named_parameters()
        if name != "markers" and "lora_" not in name
    )
    del h, body, split, original
    q.zero_grad(set_to_none=True)
    system = ResearchSystem(c, q).to(device)
    n = 42
    time = torch.arange(n) / 60
    controls = torch.zeros(n, 51)
    controls[:, 43:45] = 0.3
    arrays = {
        "time": time,
        "realized": controls,
        "commands": controls.clone(),
        "display_targets": controls * 0.6,
        "pca": torch.zeros(n, 32),
        "strain": torch.zeros(n, 16),
        "valid": torch.ones(n, dtype=torch.bool),
    }
    episode = Episode(
        "gradient-fixture",
        "train",
        arrays,
        [{"time": 0.0, "text": "Give a restrained smile."}],
        [{"time": float(time[-1]), "text": "My mouth corners are raised."}],
        {},
    )
    for mode in TrainMode:
        system.configure_mode(mode)
        system.train()
        system.zero_grad(set_to_none=True)
        losses, _ = system.loss_for_window(episode, 0, n)
        assert losses and all(torch.isfinite(v) for v in losses.values()), mode
        sum(losses.values()).backward()
        assert any(
            p.grad is not None and p.grad.abs().sum() > 0
            for p in system.expression.parameters()
            if p.requires_grad
        ), mode
        if mode in (TrainMode.ALIGNMENT, TrainMode.REGULATION, TrainMode.JOINT):
            assert system.expression.projector[-1].weight.grad is not None
            assert torch.isfinite(system.expression.projector[-1].weight.grad).all()
            assert system.expression.projector[-1].weight.grad.abs().sum() > 0
            assert any(
                p.grad is not None and p.grad.abs().sum() > 0
                for name, p in q.named_parameters()
                if "lora_" in name
            ), mode
        if mode in (TrainMode.REGULATION, TrainMode.JOINT):
            assert system.expression.intent_head[-1].weight.grad.abs().sum() > 0
        assert all(
            not p.requires_grad
            for name, p in q.named_parameters()
            if name != "markers" and "lora_" not in name
        )
    if device == "cuda":
        assert torch.cuda.max_memory_allocated() < 8 * 1024**3


def test_empty_instruction_and_float64_report_timestamp(real_qwen):
    c, q, device = real_qwen
    empty = q.tokenize("")
    assert q.front(empty["input_ids"]).shape == (1, 0, 1024)
    system = ResearchSystem(c, q).to(device)
    system.configure_mode(TrainMode.ALIGNMENT)
    system.train()
    system.zero_grad(set_to_none=True)
    time = torch.arange(300, dtype=torch.float64) / 60
    report_time = float(time[-1])
    # This timestamp rounds DOWN in float32: an implicit float32 search key
    # previously dropped the current observation from the report's summary.
    assert float(torch.tensor(report_time, dtype=torch.float32)) < report_time
    episode = Episode(
        "empty-instruction-boundary-fixture",
        "train",
        {
            "time": time,
            "realized": torch.zeros(300, 51),
            "valid": torch.ones(300, dtype=torch.bool),
            "pca": torch.zeros(300, 32),
            "strain": torch.zeros(300, 16),
        },
        [],
        [{"time": report_time, "text": "Implementation gradient check."}],
        {},
    )
    from face.training import calibrate_language_projector

    reference_tokens = calibrate_language_projector(system, [episode], token_budget=100)
    assert 0 < reference_tokens < 100 and system.expression.projector_calibrated
    with patch.object(
        system.expression, "summarize", wraps=system.expression.summarize
    ) as summarize:
        losses, _ = system.loss_for_window(
            episode, 240, 300, features=torch.zeros(300, 201)
        )
        assert summarize.call_args.args[0].shape[1] == 60
    assert set(losses) == {"language"} and torch.isfinite(losses["language"])
    losses["language"].backward()
    assert system.expression.projector[-1].weight.grad.abs().sum() > 0
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0
        for n, p in q.named_parameters()
        if "lora_" in n
    )
    system.zero_grad(set_to_none=True)


def test_real_flame_runtime_and_full_regulation_window(real_qwen):
    path = os.getenv("FACE_TEST_RIG")
    if not path:
        pytest.skip("Set FACE_TEST_RIG to check the real face and brain together")
    from face.geometry import RigGeometry
    from face.runtime import ClosedLoopRuntime

    c, q, device = real_qwen
    system = ResearchSystem(c, q, RigGeometry(path).to(device)).to(device)
    runtime = ClosedLoopRuntime(system)
    runtime.update_text("Describe visible face movement.")
    began = wall_time.perf_counter()
    for _ in range(40):
        observation, _, _ = runtime.tick()
    runtime_seconds = wall_time.perf_counter() - began
    assert runtime.summary_updates == 7 and observation.features.shape == (1, 201)
    assert runtime.reports[0]["applied_at"] == 0.6
    assert (
        runtime.reports[0]["untrained_components"] and not runtime.reports[0]["trained"]
    )
    timing = {
        "runtime_ticks": 40,
        "summary_updates": runtime.summary_updates,
        "brain_wall_seconds": runtime.latencies.copy(),
        "runtime_wall_seconds": runtime_seconds,
        "report_applied_at": runtime.reports[0]["applied_at"],
    }
    previous_request = runtime.scheduler.request
    runtime.update_text("Replacement instruction.", revision=True)
    assert not runtime.scheduler.complete(previous_request, "stale")
    runtime.reset()
    assert runtime.plant_state.tick == 0 and not runtime.reports
    # One extra target frame makes all 120 post-delay transitions available.
    frames = 36 + 120 + 1
    state = system.plant.reset()
    features, realized = [], []
    command = torch.zeros(1, 51, device=device)
    command[:, 43:45] = 0.3
    with torch.no_grad():
        for _ in range(frames):
            state, obs = system.plant.step(command, state)
            features.append(obs.features[0].cpu())
            realized.append(obs.clean_controls[0].cpu())
    f, a = torch.stack(features), torch.stack(realized)
    arrays = {
        "time": torch.arange(frames) / 60,
        "realized": a,
        "observed": f[:, :51],
        "commands": command.cpu().expand(frames, -1),
        "pca": f[:, 153:185],
        "strain": f[:, 185:],
        "display_targets": a * 0.6,
        "valid": torch.ones(frames, dtype=torch.bool),
    }
    episode = Episode(
        "real-plant-gradient-fixture",
        "train",
        arrays,
        [{"time": 0.0, "text": "Give a restrained smile."}],
        [],
        {},
    )
    system.configure_mode(TrainMode.REGULATION)
    system.train()
    system.zero_grad(set_to_none=True)
    losses, _ = system.loss_for_window(episode, 0, frames - 1)
    sum(losses.values()).backward()
    assert all(torch.isfinite(value) for value in losses.values())
    assert system.expression.intent_head[-1].weight.grad.abs().sum() > 0
    if device == "cuda":
        assert torch.cuda.max_memory_allocated() < 8 * 1024**3
    report_path = os.getenv("FACE_TEST_REPORT")
    if report_path:
        from face.config import fingerprint
        from face.validation import validate_rig

        report = {
            **timing,
            "status": system.run_metadata(),
            "qwen_identity": q.identity,
            "config_hash": fingerprint(c),
            "rig_hash": system.plant.geometry.rig_hash,
            "regulation_ticks": 120,
            "delay_ticks": 36,
            "gradient_losses": {k: float(v.detach()) for k, v in losses.items()},
            "gpu_peak_mib": torch.cuda.max_memory_allocated() / 1024**2
            if device == "cuda"
            else None,
            "geometry": validate_rig(path, c),
        }
        destination = Path(report_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(report, indent=2), encoding="utf-8")
