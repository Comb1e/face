"""Pinned text-only Qwen3.5 with forkable hybrid text-prefix state."""

from copy import copy
from functools import cache, wraps
import hashlib
from inspect import signature, unwrap

import torch
from torch import nn
from transformers.cache_utils import Cache, DynamicCache, LinearAttentionLayer

from .chat import CONTEXT_TOKENS, matching_prefix

MODEL = "Qwen/Qwen3.5-2B"
REVISION = "15852e8c16360a2fea060d615a32b45270f8a8fc"
WIDTH = 2048
LAYERS = 24
TAPS = (6, 14)
CHUNK = 64


@cache
def _enable_cpu_kernels():
    from transformers.models.qwen3_5 import modeling_qwen3_5

    def dispatch(kernel):
        reference = unwrap(kernel)
        input_name = next(iter(signature(reference).parameters))

        @wraps(kernel)
        def call(*args, **kwargs):
            inputs = args[0] if args else kwargs[input_name]
            implementation = reference if inputs.device.type == "cpu" else kernel
            return implementation(*args, **kwargs)

        return call

    # Transformers 5.22 selects these optional GPU kernels at import time.
    for name in (
        "causal_conv1d_fn",
        "causal_conv1d_update",
        "torch_chunk_gated_delta_rule",
        "torch_recurrent_gated_delta_rule",
    ):
        setattr(modeling_qwen3_5, name, dispatch(getattr(modeling_qwen3_5, name)))


class ReflexQwen(nn.Module):
    def __init__(self, device="cuda", *, offline=False):
        super().__init__()
        from transformers import AutoConfig, AutoTokenizer, BitsAndBytesConfig
        from transformers import Qwen3_5ForCausalLM

        if torch.device(device).type == "cpu":
            _enable_cpu_kernels()
        self.tokenizer = AutoTokenizer.from_pretrained(
            MODEL, revision=REVISION, local_files_only=offline
        )
        config = AutoConfig.from_pretrained(
            MODEL, revision=REVISION, local_files_only=offline
        ).text_config
        expected_layers = ["linear_attention"] * 3 + ["full_attention"]
        if (
            config.hidden_size != WIDTH
            or config.num_hidden_layers != LAYERS
            or config.layer_types != expected_layers * 6
            or not config.tie_word_embeddings
            or config.vocab_size != 248320
        ):
            raise ValueError("Unexpected Qwen3.5-2B text decoder configuration")
        self.base, info = Qwen3_5ForCausalLM.from_pretrained(
            MODEL,
            config=config,
            revision=REVISION,
            local_files_only=offline,
            device_map={"": str(device)},
            dtype=torch.float16,
            attn_implementation="sdpa",
            quantization_config=BitsAndBytesConfig(load_in_8bit=True),
            output_loading_info=True,
        )
        if info["missing_keys"] or info["mismatched_keys"]:
            raise ValueError("Missing or mismatched Qwen3.5 text decoder weights")
        if not self.base.is_loaded_in_8bit:
            raise RuntimeError("Qwen3.5 must load with 8-bit linear weights")
        self.base.requires_grad_(False).eval()
        self.markers = nn.Parameter(torch.randn(3, WIDTH, device=device) * 0.02)
        self.identity = {
            "model": MODEL,
            "revision": REVISION,
            "precision": "llm.int8",
            "taps": list(TAPS),
            "template": hashlib.sha256(
                self.tokenizer.chat_template.encode()
            ).hexdigest(),
        }

    @property
    def decoder(self):
        return self.base.model

    def embed(self, ids):
        ids = torch.as_tensor(ids, dtype=torch.long, device=self.markers.device)
        return self.decoder.embed_tokens(ids[None])

    def render(self, messages, *, generate=False):
        return self.tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            return_dict=True,
            add_generation_prompt=generate,
            enable_thinking=True,
        )["input_ids"]

    def profile_end(self, messages, prompt):
        prefix = self.tokenizer.encode(
            "<|im_start|>system\n" + messages[0]["content"].strip() + "<|im_end|>\n",
            add_special_tokens=False,
        )
        end = matching_prefix(prefix, prompt)
        if end == 0:
            raise ValueError(
                "Unable to locate Qwen system profile in the rendered prompt"
            )
        return end

    def event_tokens(self, messages):
        rendered = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=True
        )
        header = "<|im_start|>user\n"
        start = rendered.rindex(header) + len(header)
        end = start + len(messages[-1]["content"].strip())
        encoded = self.tokenizer(
            rendered, add_special_tokens=False, return_offsets_mapping=True
        )
        return encoded["input_ids"], [
            index
            for index, (a, b) in enumerate(encoded["offset_mapping"])
            if b > start and a < end
        ]

    def body_tokens(self, summaries):
        markers = self.markers[None].expand(len(summaries), -1, -1)
        return torch.cat((markers[:, :1], summaries, markers[:, 1:]), 1).to(
            self.decoder.embed_tokens.weight.dtype
        )

    def layers(self, hidden, start, end, offset, cache=None):
        from transformers.masking_utils import create_causal_mask

        if hidden.device.type == "cpu":
            _enable_cpu_kernels()
        hidden = hidden.to(self.decoder.embed_tokens.weight.dtype)
        positions = torch.arange(
            offset, offset + hidden.shape[1], device=hidden.device
        )[None]
        rotation = self.decoder.rotary_emb(hidden, positions)
        full = next((i for i in range(start, end) if (i + 1) % 4 == 0), None)
        mask = (
            None
            if full is None
            else create_causal_mask(
                config=self.base.config,
                inputs_embeds=hidden,
                attention_mask=None,
                position_ids=positions,
                past_key_values=cache,
                layer_idx=full,
            )
        )
        for index in range(start, end):
            hidden = self.decoder.layers[index](
                hidden,
                position_embeddings=rotation,
                position_ids=positions,
                attention_mask=mask if (index + 1) % 4 == 0 else None,
                past_key_values=cache,
            )
        return hidden


class SuffixCache(Cache):
    def update_recurrent_state(
        self, recurrent_states, layer_idx, state_idx=0, **kwargs
    ):
        # The suffix visits each layer once. Its final recurrent state is never
        # needed. Skipping the copy preserves the initial state saved by autograd.
        return recurrent_states


def fork_cache(cache, *, suffix=False):
    """Full-attention KV is append-only. The recurrent state mutates in place."""
    layers = []
    for source in cache.layers:
        layer = copy(source)
        if isinstance(layer, LinearAttentionLayer):
            for key, value in vars(source).items():
                if isinstance(value, dict):
                    setattr(
                        layer,
                        key,
                        {
                            i: (
                                v.clone()
                                if isinstance(v, torch.Tensor)
                                and not (suffix and key == "recurrent_states")
                                else v
                            )
                            for i, v in value.items()
                        },
                    )
        layers.append(layer)
    return (SuffixCache if suffix else Cache)(layers=layers)


class HybridConversation:
    """Rewind to an exact saved text prefix, then replay any retokenized tail."""

    def __init__(self, qwen):
        self.qwen = qwen
        self.cache = DynamicCache(config=qwen.base.config)
        self.ids = []
        self.taps = (None, None)
        self.checkpoints = []

    def align(self, ids):
        available = [
            saved
            for saved in self.checkpoints
            if matching_prefix(saved[0], ids) == len(saved[0])
        ]
        best = max(available, key=lambda item: len(item[0]), default=None)
        if matching_prefix(self.ids, ids) == len(self.ids) and (
            best is None or len(self.ids) >= len(best[0])
        ):
            return len(self.ids)
        if best is not None:
            prefix, cache, self.taps = best
            self.ids = prefix.copy()
            self.cache = fork_cache(cache)
        else:
            self.cache = DynamicCache(config=self.qwen.base.config)
            self.ids = []
            self.taps = (None, None)
        return len(self.ids)

    def save(self):
        if not self.ids:
            return
        for index, saved in enumerate(self.checkpoints):
            if saved[0] == self.ids:
                self.checkpoints.append(self.checkpoints.pop(index))
                return
        self.checkpoints = [
            *self.checkpoints[-2:],
            (self.ids.copy(), fork_cache(self.cache), self.taps),
        ]

    def prefill(self, ids, end=None, *, on_front=None):
        start = len(self.ids)
        chunk = ids[start : min(end if end is not None else len(ids), start + CHUNK)]
        if not chunk:
            return
        # A partially computed prefill is never visible as a cache checkpoint.
        cache = fork_cache(self.cache)
        hidden = self.qwen.embed(chunk)
        taps = []
        for first, last in ((0, 6), (6, 10), (10, 14), (14, 18), (18, 24)):
            hidden = self.qwen.layers(hidden, first, last, start, cache)
            if last in TAPS:
                previous = self.taps[len(taps)]
                taps.append(
                    hidden if previous is None else torch.cat((previous, hidden), 1)
                )
                if last == TAPS[0] and on_front is not None:
                    on_front(start + len(chunk), taps[-1])
            yield
        self.ids.extend(chunk)
        self.cache, self.taps = cache, tuple(taps)

    def suffix(self, summaries, ids, *, terminal=False):
        """Only this disposable fork sees face embeddings and private thought IDs."""
        cache = fork_cache(self.cache, suffix=True)
        body = self.qwen.body_tokens(summaries)
        hidden = torch.cat((body, self.qwen.embed(ids)), 1)
        if terminal:
            hidden = torch.cat((hidden, body[:, -1:]), 1)
        if len(self.ids) + hidden.shape[1] > CONTEXT_TOKENS:
            raise ValueError("Qwen suffix exceeds the conversation context budget")
        for first in range(0, LAYERS, 2):
            hidden = self.qwen.layers(hidden, first, first + 2, len(self.ids), cache)
            yield
        return self.qwen.decoder.norm(hidden)

    def thought_taps(self, ids):
        """Optional Phase 3 appraisal. Start from the text state without body vectors."""
        cache = fork_cache(self.cache, suffix=True)
        hidden = self.qwen.embed(ids)
        early = None
        for first, end in ((0, 6), (6, 10), (10, 14)):
            hidden = self.qwen.layers(hidden, first, end, len(self.ids), cache)
            if end == 6:
                early = hidden
            yield
        return early, hidden
