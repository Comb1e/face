"""The real Qwen3-0.6B split, without tokenizer extensions or replacement models."""

from __future__ import annotations
import hashlib
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from .data import TextFeatureCache


REPORT_SYSTEM = "Describe only the observed facial movement. Do not infer feelings."


class QwenBridge(nn.Module):
    def __init__(self, config, *, device="cpu", local_files_only=False, cache_dir=None):
        super().__init__()
        from transformers import AutoTokenizer, AutoModelForCausalLM
        from peft import LoraConfig, get_peft_model

        m = config["model"]
        self.config = config
        self.device_name = str(device)
        dtype = torch.bfloat16 if str(device).startswith("cuda") else torch.float32
        self.tokenizer = AutoTokenizer.from_pretrained(
            m["checkpoint"], revision=m["revision"], local_files_only=local_files_only
        )
        # Preserve the non-thinking assistant suffix and the most recent text when
        # bounding a long conversation; right truncation can remove that suffix.
        self.tokenizer.truncation_side = "left"
        pretrained = AutoModelForCausalLM.from_pretrained(
            m["checkpoint"],
            revision=m["revision"],
            dtype=dtype,
            attn_implementation="sdpa",
            local_files_only=local_files_only,
        )
        expected = dict(
            hidden_size=1024,
            num_hidden_layers=28,
            num_attention_heads=16,
            num_key_value_heads=8,
            head_dim=128,
            intermediate_size=3072,
            vocab_size=151936,
            tie_word_embeddings=True,
        )
        for name, value in expected.items():
            if getattr(pretrained.config, name, None) != value:
                raise ValueError(f"Unexpected Qwen config: {name}")
        pretrained.requires_grad_(False)
        lora = LoraConfig(
            r=m["lora_rank"],
            lora_alpha=m["lora_alpha"],
            lora_dropout=0,
            bias="none",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            layers_to_transform=list(range(6, 28)),
            layers_pattern="layers",
            task_type="CAUSAL_LM",
        )
        self.hf = get_peft_model(pretrained, lora).to(device)
        self.markers = nn.Parameter(torch.randn(3, 1024, device=device) * 0.02)
        # Language base remains frozen; the only trainable pretrained-layer weights are LoRA.
        self.checkpoint_brain = True
        self.identity = {
            "checkpoint": m["checkpoint"],
            "revision": m["revision"],
            "tap": 6,
            "truncation_side": "left",
            "tokenizer": hashlib.sha256(
                self.tokenizer.backend_tokenizer.to_str().encode()
            ).hexdigest(),
            "transformers": "5.22.1",
            "template": hashlib.sha256(
                str(self.tokenizer.chat_template).encode()
            ).hexdigest(),
        }
        self.feature_cache = (
            TextFeatureCache(cache_dir, self.identity) if cache_dir else None
        )

    @property
    def base(self):
        return self.hf.get_base_model()

    @property
    def decoder(self):
        return self.base.model

    def tokenize(self, text, *, chat=False, padding_side=None):
        """One text, or a list padded on ``padding_side`` with an attention mask."""
        texts = [text] if isinstance(text, str) else list(text)
        if chat:
            texts = [
                self.tokenizer.apply_chat_template(
                    [
                        {
                            "role": "system",
                            "content": REPORT_SYSTEM,
                        },
                        {"role": "user", "content": t},
                    ],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
                for t in texts
            ]
        padding = {} if isinstance(text, str) else {"padding": True}
        if padding_side:
            padding["padding_side"] = padding_side
        return self.tokenizer(
            texts[0] if isinstance(text, str) else texts,
            return_tensors="pt",
            max_length=self.config["model"]["max_text_tokens"],
            truncation=True,
            **padding,
        ).to(self.markers.device)

    def causal_mask(
        self, hidden, valid=None, positions=None, *, cache=None, layer=None
    ):
        # Match upstream mask selection as well as mask semantics. Explicit additive
        # masks select a different BF16 GQA kernel and can change greedy decoding.
        from transformers.masking_utils import create_causal_mask

        return create_causal_mask(
            config=self.base.config,
            inputs_embeds=hidden,
            attention_mask=valid,
            past_key_values=cache,
            position_ids=positions,
            layer_idx=layer,
        )

    def _layers(self, hidden, start, end, positions, valid=None, *, cache=None):
        hidden = hidden.to(self.decoder.embed_tokens.weight.dtype)
        if hidden.shape[1] == 0:
            # An episode may have no instruction yet. Preserve its empty text
            # stream; the body-injected chat prompt is still processed normally.
            return hidden
        mask = self.causal_mask(hidden, valid, positions, cache=cache, layer=start)
        rotation = self.decoder.rotary_emb(hidden, positions)
        for layer in self.decoder.layers[start:end]:

            def run(x, layer=layer):
                return layer(
                    x,
                    attention_mask=mask,
                    position_ids=positions,
                    position_embeddings=rotation,
                    past_key_values=cache,
                    use_cache=cache is not None,
                )

            if (
                start >= 6
                and self.training
                and self.checkpoint_brain
                and torch.is_grad_enabled()
            ):
                hidden = checkpoint(run, hidden, use_reentrant=False)
            else:
                hidden = run(hidden)
        return hidden

    def front(self, input_ids, attention_mask=None, positions=None, *, cached=False):
        if positions is None:
            positions = torch.arange(input_ids.shape[1], device=input_ids.device)[
                None
            ].expand(len(input_ids), -1)
        valid = (
            attention_mask if attention_mask is not None else torch.ones_like(input_ids)
        )
        key = None
        if cached and self.feature_cache:
            key = self.feature_cache.key(input_ids.cpu(), valid.cpu(), positions.cpu())
            hit = self.feature_cache.get(key)
            if hit is not None:
                return hit.to(
                    self.markers.device, dtype=self.decoder.embed_tokens.weight.dtype
                )
        with torch.no_grad():
            hidden = self._layers(
                self.decoder.embed_tokens(input_ids), 0, 6, positions, valid
            )
        if key:
            hidden = hidden.to(torch.bfloat16).to(
                self.decoder.embed_tokens.weight.dtype
            )
            self.feature_cache.put(key, hidden)
        return hidden

    def finish(self, hidden, positions=None, attention_mask=None):
        if positions is None:
            positions = torch.arange(hidden.shape[1], device=hidden.device)[
                None
            ].expand(len(hidden), -1)
        return self.decoder.norm(self._layers(hidden, 6, 28, positions, attention_mask))

    def split_logits(self, input_ids, attention_mask=None):
        return self.base.lm_head(
            self.finish(
                self.front(input_ids, attention_mask), attention_mask=attention_mask
            )
        )

    def body_forward(
        self, input_ids, summaries, *, response_ids=None, attention_mask=None
    ):
        """Late body tokens precede generated response tokens. Early layers never see body.

        Text rotary positions reserve the inserted slots; this matters during decoding.
        Brain context is recomputed for every call, so changed bodies cannot reuse stale KV.
        A batched prompt is left-padded: each row's positions start at its first token.
        """
        b, p = input_ids.shape
        extra = summaries.shape[1] + 3
        if response_ids is None:
            response_ids = input_ids[:, :0]
        text_ids = torch.cat((input_ids, response_ids), 1)
        if attention_mask is None:
            prompt = torch.arange(p, device=input_ids.device)[None].expand(b, -1)
        else:
            prompt = (attention_mask.long().cumsum(1) - 1).clamp_min(0)
        length = prompt[:, -1:] + 1 if p else prompt.new_zeros(b, 1)
        offsets = torch.arange(extra + response_ids.shape[1], device=input_ids.device)
        positions = torch.cat((prompt, length + offsets[extra:]), 1)
        valid = (
            torch.ones_like(text_ids)
            if attention_mask is None
            else torch.cat((attention_mask, torch.ones_like(response_ids)), 1)
        )
        front = self.front(text_ids, valid, positions)
        body = self.body_tokens(summaries)
        hidden = torch.cat((front[:, :p], body, front[:, p:]), 1)
        brain_valid = torch.cat(
            (
                valid[:, :p],
                torch.ones(b, extra, device=valid.device, dtype=valid.dtype),
                valid[:, p:],
            ),
            1,
        )
        brain_positions = torch.cat((prompt, length + offsets), 1)
        # BF16 compute for the LoRA brain; LoRA and marker weights stay FP32 masters.
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=hidden.is_cuda):
            result = self.finish(hidden, brain_positions, attention_mask=brain_valid)
        intent_index = p + extra - 1
        return result, intent_index

    def body_tokens(self, summaries):
        dtype = self.decoder.embed_tokens.weight.dtype
        markers = self.markers[None].expand(len(summaries), -1, -1).to(dtype)
        return torch.cat((markers[:, :1], summaries.to(dtype), markers[:, 1:]), 1)

    def language_loss(self, input_ids, summaries, response_ids):
        if response_ids.numel() == 0:
            raise ValueError("Self-report target is empty")
        hidden, index = self.body_forward(
            input_ids, summaries, response_ids=response_ids
        )
        logits = self.base.lm_head(hidden[:, index : index + response_ids.shape[1]])
        return nn.functional.cross_entropy(
            logits.float().reshape(-1, logits.shape[-1]), response_ids.reshape(-1)
        )

    @torch.no_grad()
    def generate_report(self, input_ids, summaries, max_new_tokens=None):
        limit = min(64, max_new_tokens or self.config["model"]["max_new_tokens"])
        output = input_ids[:, :0]
        for _ in range(limit):
            hidden, _ = self.body_forward(input_ids, summaries, response_ids=output)
            token = self.base.lm_head(hidden[:, -1]).argmax(-1, keepdim=True)
            output = torch.cat((output, token), 1)
            if (token == self.tokenizer.eos_token_id).all():
                break
        return self.tokenizer.batch_decode(output, skip_special_tokens=True)

    @torch.no_grad()
    def greedy_without_body(self, input_ids, max_new_tokens):
        generated = input_ids
        for _ in range(max_new_tokens):
            token = self.split_logits(generated)[:, -1].argmax(-1, keepdim=True)
            generated = torch.cat((generated, token), 1)
            if (token == self.tokenizer.eos_token_id).all():
                break
        return generated
