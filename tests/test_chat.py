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
def test_real_chat_text_cache_matches_uncached_live_face_passes(device):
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

    def embed(ids):
        return qwen.decoder.embed_tokens(
            torch.tensor([ids], device=device, dtype=torch.long)
        )

    def logits(ids, body, reply):
        hidden = finish(cache.next_hidden(body, reply))
        actual = qwen.base.lm_head(hidden).float()
        full = torch.cat((embed(ids), qwen.body_tokens(body), embed(reply)), dim=1)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            expected = qwen.base(inputs_embeds=full, use_cache=False, logits_to_keep=1)
            expected = expected.logits[:, -1].float()
        if device == "cpu":
            torch.testing.assert_close(actual, expected, atol=0.001, rtol=0.0001)
        assert actual.argmax(-1).item() == expected.argmax(-1).item()
        return actual

    ids = render(True)
    assert prefill(ids) == 0
    body = torch.randn(1, 8, 1024).to(device) * 0.02
    first_token = logits(ids, body, []).argmax(-1).item()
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
    retained = [
        (layer.keys, layer.values, layer.keys.clone(), layer.values.clone())
        for layer in cache.cache.layers
    ]
    reply = [first_token, *qwen.tokenizer.encode(" I feel")]
    first = logits(second, body, reply)
    changed = logits(second, -body, reply)
    assert (first - changed).abs().max().item() > 0.1
    pending = cache.next_hidden(body, reply)
    next(pending)
    pending.close()
    for layer, (key, value, original_key, original_value) in zip(
        cache.cache.layers, retained, strict=True
    ):
        assert layer.keys is key and layer.values is value
        assert torch.equal(layer.keys, original_key)
        assert torch.equal(layer.values, original_value)
        assert layer.get_seq_length() == len(second)
    assert cache.align(completed) == prefix
    assert cache.front_length == prefix
    assert all(cache.cache.get_seq_length(i) == prefix for i in range(28))
    pending = cache.prefill_front(second)
    next(pending)
    pending.close()
    assert cache.align(completed) == prefix
    assert cache.front_length == prefix
    assert cache.cache.get_seq_length(0) == prefix
