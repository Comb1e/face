"""Independent controls for v2's masks, causality and learned readout path."""

import os
from pathlib import Path
from random import Random

import numpy as np
import pytest
import torch
from torch import nn

from face.config import GROUP_INDEX, load_config
from face.geometry import RigGeometry
from face.reflex import (
    DualFace,
    FacePhase,
    GROUPS_V2,
    GROUP_OF,
    PARENT,
    REGION_OF,
    TRAITS,
    Readout,
    ReflexModel,
    Regulator,
    mix,
    timers,
)
from face.reflex_data import compile_target
from face.reflex_qwen import HybridConversation, ReflexQwen, fork_cache
from face.reflex_training import drain, parameters_for, rollout
from face.types import Intent


def test_mixer_matches_independent_control_and_preserves_neutral():
    assert sorted(j for group in GROUPS_V2 for j in group) == list(range(51))
    assert all(GROUP_INDEX[j] == PARENT[GROUP_OF[j]] for j in range(51))
    felt, shown = torch.linspace(0, 1, 51), torch.linspace(1, 0, 51)
    rho = torch.tensor([0, 0.3, 0.7, 1])
    gain, affect, leak = (
        torch.linspace(a, b, 18) for a, b in ((0.6, 1.4), (0, 1), (0.05, 0.3))
    )
    actual = mix(felt, shown, rho, gain, affect, leak)
    expected = []
    for j, (r, g) in enumerate(zip(REGION_OF, GROUP_OF, strict=True)):
        expected.append(
            (1 - rho[r]) * felt[j]
            + rho[r] * (gain[g] * shown[j] + leak[g] * affect[g] * felt[j])
        )
    torch.testing.assert_close(actual, torch.stack(expected).clamp(0, 1))
    assert torch.equal(mix(felt, shown, rho * 0, gain, affect, leak), felt)
    clock = timers(2.0, 2.0, None, 3.0, felt)
    assert clock[0] == 1 and clock[9:].count_nonzero() == 0


@pytest.fixture
def rig():
    path = Path(os.getenv("FACE_TEST_RIG", "assets/rig_v2.npz"))
    if not path.is_file():
        pytest.skip("Requires a calibrated local FLAME rig")
    return RigGeometry(path)


def model_without_decoder(rig):
    qwen = nn.Module()
    qwen.register_parameter("markers", nn.Parameter(torch.zeros(3, 2048)))
    return ReflexModel(load_config(), qwen, rig).eval()


@torch.no_grad()
def test_regulator_hysteresis_delay_and_felt_independence(rig):
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    model = model_without_decoder(rig)
    model.ramp_input.weight.fill_(0.1)
    model.clock.weight.normal_(std=0.01)
    model.phase.weight.normal_(std=0.01)
    parent = model.expression.intent_head[-1]
    child = model.intent_head[-1]
    assert torch.equal(child.weight[97:], parent.weight[[97 + i for i in PARENT]])
    assert torch.equal(child.bias[97:], parent.bias[[97 + i for i in PARENT]])
    control = torch.ones(1, 4)
    reg = Regulator(model)
    desired = Intent(torch.ones(1, 96), torch.zeros(1, 1), torch.full((1, 18), 0.2))
    readout = Readout(
        desired, torch.ones(1, 4), torch.ones(1, 1), torch.full((1, 1), 0.7)
    )
    weak = Readout(desired, readout.ramp, readout.leak, torch.full((1, 1), 0.5))
    assert not reg.accept(readout, 0, control)
    assert not reg.accept(weak, 0, control)
    assert not reg.accept(readout, 0, control)
    assert reg.accept(readout, 0, control)
    assert reg.accept(weak, 0, control, commit=True)
    assert not reg.accept(readout, 0, control)
    starts = [None] * 4
    for tick in range(60):
        rho = reg.step(tick / 60, control)[0]
        for i, value in enumerate(rho):
            if value > 0 and starts[i] is None:
                starts[i] = tick
    assert starts[3] < starts[1] < starts[2] < starts[0]
    assert torch.equal(reg.rho, torch.ones_like(reg.rho))
    for _ in range(360):
        reg.combine(torch.ones(2, 51), control)
    assert reg.fatigue.item() > 0
    reg.relax(now=1)
    for tick in range(181):
        reg.step(1 + tick / 60, control)
    assert reg.rho.abs().max().item() < 1e-5
    torch.testing.assert_close(reg.afterglow(4.1), torch.tensor([[1.0, 0, 0, 0]]))
    assert reg.fatigue.item() > 0

    a, b = DualFace(model), DualFace(model)
    a.begin()
    b.begin()
    for tick in range(16):
        if tick == 4:
            b.commit = b.now
            b.regulator.accept(readout, b.now, b.persona, commit=True)
        _, ref = a.tick(FacePhase.REFLEX, observe_noise=False)
        _, other = b.tick(FacePhase.REGULATE, observe_noise=False)
        torch.testing.assert_close(ref[0], other[0], rtol=0, atol=1e-6)
        torch.testing.assert_close(
            a.features[-1][0], b.features[-1][0], rtol=0, atol=1e-6
        )
        earliest = 4 / 60 + 0.10 * (1 - 0.4 * 0.5)
        if tick / 60 < earliest:
            assert torch.equal(other[0], other[1])
    assert (other[0] - other[1]).abs().max().item() > 1e-3


def test_synthetic_targets_have_substitution_and_causal_ramp(rig, tmp_path):
    model = model_without_decoder(rig)
    clip = np.zeros((150, 51), dtype=np.float32)
    clip[1:, 2] = 0.8
    clip[1:, 8] = 0.5
    times = np.arange(len(clip)) / 60
    np.savez(tmp_path / "felt.npz", time=times, realized=clip)
    np.savez(tmp_path / "calm.npz", time=times, realized=np.zeros_like(clip))
    row = dict(
        id="fixture",
        persona=dict.fromkeys(TRAITS, 0.5),
        tier="success",
        felt=str(tmp_path / "felt.npz"),
        calm=str(tmp_path / "calm.npz"),
        frames=110,
        onset_tick=10,
        decision_ticks=[36],
    )
    target = compile_target(row, model, Random(0), jitter=False)
    assert torch.equal(target.shown[:36], target.felt[:36])
    assert target.ramp[-1].min().item() == 1
    assert target.shown[89, 35].item() > 0.2 and target.felt[89, 35].item() == 0
    assert 0 < target.shown[89, 2] < target.felt[89, 2]
    assert target.shown[89, 8] < target.felt[89, 8]


@torch.inference_mode()
def test_fp32_hybrid_fork_matches_uncached_suffix_and_rewinds():
    from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

    torch.set_num_threads(4)
    torch.manual_seed(42)
    # A small FP32 instance of the actual hybrid decoder isolates cache
    # correctness from the shape-dependent quantization of the real weights.
    qwen = ReflexQwen.__new__(ReflexQwen)
    nn.Module.__init__(qwen)
    qwen.base = Qwen3_5ForCausalLM(
        Qwen3_5TextConfig(
            hidden_size=64,
            intermediate_size=96,
            vocab_size=256,
            num_hidden_layers=24,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            linear_num_key_heads=2,
            linear_num_value_heads=4,
            linear_key_head_dim=16,
            linear_value_head_dim=16,
        )
    ).eval()
    qwen.markers = nn.Parameter(torch.randn(3, 64) * 0.02)
    cache = HybridConversation(qwen)
    first, old, new = [1, 2, 3], [1, 2, 3, 4, 5], [1, 2, 3, 4, 6, 7]
    drain(cache.prefill(first))
    cache.save()
    drain(cache.prefill(old))
    cache.save()
    assert cache.align(new) == len(first)
    interrupted = cache.prefill(new)
    next(interrupted)
    interrupted.close()
    assert cache.ids == first
    drain(cache.prefill(new))
    vectors = torch.randn(1, 8, 64) * 0.02
    response = [8, 9]
    for frame in (vectors, -vectors):
        actual = drain(cache.suffix(frame, response))
        tail = torch.cat((qwen.body_tokens(frame), qwen.embed(response)), 1)
        full = torch.cat((qwen.embed(new), tail), 1)
        reference = qwen.decoder(inputs_embeds=full, use_cache=False).last_hidden_state
        torch.testing.assert_close(
            actual, reference[:, -tail.shape[1] :], atol=2e-5, rtol=2e-5
        )
    assert cache.align(old) == len(old)


@pytest.mark.qwen
def test_real_int8_hybrid_cache_and_stage_gradients(rig, tmp_path):
    if os.getenv("FACE_TEST_REFLEX") != "1" or not torch.cuda.is_available():
        pytest.skip("Set FACE_TEST_REFLEX=1 with cached Qwen3.5-2B and CUDA")
    torch.set_num_threads(4)
    torch.manual_seed(42)
    qwen = ReflexQwen(offline=True)
    model = ReflexModel(load_config(), qwen, rig.to("cuda"))
    clip = np.zeros((32, 51), dtype=np.float32)
    clip[1:, 2] = 0.8
    times = np.arange(len(clip)) / 60
    np.savez(tmp_path / "felt.npz", time=times, realized=clip)
    np.savez(tmp_path / "calm.npz", time=times, realized=np.zeros_like(clip))
    row = dict(
        id="fixture",
        family="accusation",
        persona=dict.fromkeys(TRAITS, 0.5),
        profile="You are trying to stay calm.",
        event="They found the evidence.",
        trace="I am surprised but I will try to remain calm.",
        reply="I see.",
        felt=str(tmp_path / "felt.npz"),
        calm=str(tmp_path / "calm.npz"),
        tier="success",
        frames=15,
        onset_tick=2,
        decision_ticks=[4],
        sentence_targets=[
            {"after_reply_token": 2, "delta": [0.01] * 115, "arousal": 0.04}
        ],
    )
    target = compile_target(row, model, Random(0), jitter=False)
    for stage in ("0", "A", "B", "C"):
        model.zero_grad(set_to_none=True)
        params = parameters_for(model, stage)
        terms, _ = rollout(model, row, target, stage, Random(0), step=1)
        loss = sum(terms.values())
        loss.backward()
        assert torch.isfinite(loss)
        assert all(torch.isfinite(p.grad).all() for p in params if p.grad is not None)
        assert any(torch.count_nonzero(p.grad) for p in params if p.grad is not None)
        assert all(p.grad is None for p in qwen.base.parameters())
        if stage == "C":
            assert model.feedback.weight.grad is not None
            assert torch.count_nonzero(model.feedback.weight.grad)
            assert torch.count_nonzero(model.sentence_head.weight.grad)
        del terms, loss

    with torch.inference_mode():
        cache = HybridConversation(qwen)
        ids = qwen.render([{"role": "user", "content": "First event."}], generate=True)
        drain(cache.prefill(ids))
        cache.save()
        retained = fork_cache(cache.cache)
        vectors = torch.randn(1, 8, 2048, device="cuda") * 0.02
        response = qwen.tokenizer.encode(" I see.")
        first = drain(cache.suffix(vectors, response))
        second = drain(cache.suffix(-vectors, response))
        assert torch.isfinite(first).all() and (first - second).abs().max() > 0.1
        past = qwen.decoder(
            inputs_embeds=qwen.embed(ids), use_cache=True
        ).past_key_values
        inputs = torch.cat((qwen.body_tokens(vectors), qwen.embed(response)), 1)
        reference = qwen.decoder(
            inputs_embeds=inputs, use_cache=True, past_key_values=past
        ).last_hidden_state
        torch.testing.assert_close(first, reference, atol=0.01, rtol=0.01)
        for before, after in zip(retained.layers, cache.cache.layers, strict=True):
            if hasattr(before, "conv_states"):
                assert torch.equal(before.conv_states[0], after.conv_states[0])
                assert torch.equal(
                    before.recurrent_states[0], after.recurrent_states[0]
                )
            else:
                assert before.keys is after.keys and before.values is after.values
