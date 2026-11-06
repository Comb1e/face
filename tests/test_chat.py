"""Focused cache and stream regression tests for live chat."""

import os

import pytest
import torch

from face.chat import ConversationCache
from face.chat_server import Stream
from face.config import load_config
from face.qwen import REPORT_SYSTEM, QwenBridge


def test_stream_preserves_tokens_and_first_frame_while_dropping_stale_frames():
    stream = Stream()
    stream.publish({"kind": "frame", "keyframe": True, "tick": 1})
    stream.publish({"kind": "frame", "keyframe": False, "tick": 2})
    stream.publish({"kind": "token", "token": 100})
    stream.publish({"kind": "frame", "keyframe": False, "tick": 4})
    stream.publish({"kind": "token", "token": 101})
    assert [stream.read() for _ in range(4)] == [
        {"kind": "frame", "keyframe": True, "tick": 1},
        {"kind": "token", "token": 100},
        {"kind": "frame", "keyframe": False, "tick": 4},
        {"kind": "token", "token": 101},
    ]
    stream.close()
    assert stream.read() is None


@pytest.mark.qwen
@pytest.mark.parametrize("device", ["cpu", "cuda"])
@torch.inference_mode()
def test_real_chat_cache_matches_recompute_across_body_and_turns(device):
    if os.getenv("FACE_TEST_QWEN") != "1":
        pytest.skip("Set FACE_TEST_QWEN=1 for real-weight integration")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    torch.manual_seed(42)
    qwen = QwenBridge(load_config(), device=device, local_files_only=True).eval()
    cache = ConversationCache(qwen)
    messages = [{"role": "system", "content": REPORT_SYSTEM}]
    messages.append({"role": "user", "content": "Raise your eyebrows slightly."})

    def finish(work):
        while True:
            try:
                next(work)
            except StopIteration as done:
                return done.value

    def render(generate):
        return qwen.tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            return_dict=True,
            add_generation_prompt=generate,
            enable_thinking=False,
        )["input_ids"]

    def prefill(ids):
        reused = cache.align(ids)
        while cache.front_length < len(ids):
            finish(cache.prefill_front(ids))
        tap = cache.front_hidden
        assert cache.cache.get_seq_length(0) == len(ids)
        assert cache.cache.get_seq_length(6) == reused
        if device == "cpu":
            full = qwen.front(torch.tensor([ids], device=device))
            torch.testing.assert_close(tap, full, atol=0.0001, rtol=0.0001)
        while len(cache.plain_ids) < len(ids):
            finish(cache.prefill(ids))
        assert cache.front_hidden is tap
        return reused

    def report(ids, body, *, near_tie=False):
        response = torch.empty((1, 0), dtype=torch.long, device=device)
        input_ids = torch.tensor([ids], device=device)
        cached = finish(cache.inject(body))
        for step in range(2):
            expected, _ = qwen.body_forward(input_ids, body, response_ids=response)
            a = qwen.base.lm_head(cached).float()
            b = qwen.base.lm_head(expected[:, -1]).float()
            if device == "cpu":
                torch.testing.assert_close(a, b, atol=0.001, rtol=0.0001)
            if device == "cuda" and near_tie and step == 0:
                # Cached and full SDPA use different BF16 kernel shapes here.
                # The boundary fixture can swap two close leading candidates.
                assert set(a.topk(2).indices[0].tolist()) == set(
                    b.topk(2).indices[0].tolist()
                )
                assert (b.max() - b[0, a.argmax()]).item() <= 1.0
            else:
                assert a.argmax(-1).item() == b.argmax(-1).item()
            token = b.argmax(-1, keepdim=True)
            response = torch.cat((response, token), 1)
            cached = finish(cache.decode(token.item()))
        assert cache.cache.get_seq_length(0) == len(ids) + 2
        assert cache.cache.get_seq_length(6) == len(ids) + 13

    ids = render(True)
    assert prefill(ids) == 0
    body = torch.zeros(1, 8, 1024, device=device)
    report(ids, body)
    messages.append({"role": "assistant", "content": "My eyebrows rise."})
    completed = render(False)
    assert prefill(completed) > 0
    assert all(cache.cache.get_seq_length(i) == len(completed) for i in range(28))
    messages.append({"role": "user", "content": "Now add a small smile."})
    second = render(True)
    # The template can retokenize the end of the previous turn.
    prefix = next(
        (i for i, (a, b) in enumerate(zip(completed, second)) if a != b), len(completed)
    )
    assert prefill(second) == prefix > 0
    prompt = qwen.tokenizer.decode(second)
    assert all(
        text in prompt
        for text in ("Raise your eyebrows", "My eyebrows rise", "add a small smile")
    )
    report(second, body + 0.02, near_tie=True)
    pending = cache.inject(body)
    cache.align(second)
    next(pending)
    pending.close()
    assert cache.align(completed) == prefix
    assert cache.front_length == prefix
    assert all(cache.cache.get_seq_length(i) == prefix for i in range(28))
    pending = cache.prefill_front(second)
    next(pending)
    pending.close()
    assert cache.align(completed) == prefix
    assert cache.front_length == prefix
    assert cache.cache.get_seq_length(0) == prefix
