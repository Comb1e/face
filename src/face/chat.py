"""Single-session face chat with live face conditioning and a text-only cache."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from time import monotonic

import torch
from transformers.cache_utils import Cache, DynamicCache

from .runtime import FaceLoop
from .scheduler import BrainScheduler
from .types import Intent

CONTEXT_TOKENS = 2048
PREFILL_TOKENS = 64
LAYERS_PER_SLICE = 6
FRAME_INTERVAL = 2


def matching_prefix(previous, current):
    for index, (old, new) in enumerate(zip(previous, current)):
        if old != new:
            return index
    return min(len(previous), len(current))


def event_messages(previous, text, profile, *, thinking=False):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Enter an environment prompt")
    if not isinstance(profile, str):
        raise ValueError("The system prompt must be text")
    reserved = ("<|im_start|>", "<|im_end|>", "<|endoftext|>")
    if thinking:
        reserved += ("<think>", "</think>")
    if any(marker in content for content in (profile, text) for marker in reserved):
        raise ValueError("A prompt contains a reserved Qwen delimiter")
    system = "\n\n".join(
        part
        for part in (
            "The character profile in this message describes you.",
            profile,
            "The user prompt describes events currently happening in the external world around you.",
            "You need to react based on your character setting and the events happening.",
        )
        if part
    )
    return [
        {"role": "system", "content": system},
        *previous[1:],
        {"role": "user", "content": text},
    ]


class TextCacheView(Cache):
    """Supply a layer's full attention inputs without retaining suffix KV."""

    def __init__(self, text_cache):
        super().__init__(layers=text_cache.layers)

    def update(self, key_states, value_states, layer_idx, *args, **kwargs):
        layer = self.layers[layer_idx]
        return (
            torch.cat((layer.keys, key_states), dim=-2),
            torch.cat((layer.values, value_states), dim=-2),
        )


class ConversationCache:
    """Cache the canonical text prefix and its shared block-6 tap."""

    def __init__(self, qwen):
        self.qwen = qwen
        self.cache = DynamicCache(config=qwen.base.config)
        self.plain_ids = []
        self.front_hidden = None

    @property
    def front_length(self):
        return 0 if self.front_hidden is None else self.front_hidden.shape[1]

    def align(self, ids):
        # Only text present in both layer groups can survive an interrupted turn.
        common = matching_prefix(self.plain_ids, ids)
        for i, layer in enumerate(self.cache.layers):
            remove = self.cache.get_seq_length(i) - common
            if remove:
                layer.crop(-remove)
        del self.plain_ids[common:]
        self.front_hidden = self.front_hidden[:, :common] if common else None
        return common

    def _layers(self, hidden, start, end, rotary_start, *, cache):
        length = hidden.shape[1]
        positions = torch.arange(
            rotary_start, rotary_start + length, device=hidden.device
        )[None]
        for first in range(start, end, LAYERS_PER_SLICE):
            physical = cache.get_seq_length(first)
            valid = torch.ones(
                (1, physical + length), dtype=torch.bool, device=hidden.device
            )
            with torch.autocast(
                "cuda", dtype=torch.bfloat16, enabled=first >= 6 and hidden.is_cuda
            ):
                hidden = self.qwen._layers(
                    hidden,
                    first,
                    min(first + LAYERS_PER_SLICE, end),
                    positions,
                    valid,
                    cache=cache,
                )
            yield
        return hidden

    def _embed(self, ids):
        tokens = torch.tensor([ids], device=self.qwen.markers.device, dtype=torch.long)
        return self.qwen.decoder.embed_tokens(tokens)

    def prefill_front(self, ids):
        """Encode one text chunk up to the shared block-6 tap."""
        start = self.front_length
        chunk = ids[start : start + PREFILL_TOKENS]
        tap = yield from self._layers(self._embed(chunk), 0, 6, start, cache=self.cache)
        self.front_hidden = (
            torch.cat((self.front_hidden, tap), dim=1) if start else tap
        )

    def prefill(self, ids):
        """Complete one plain transcript chunk using the shared tap."""
        start = len(self.plain_ids)
        if self.front_length == start:
            yield from self.prefill_front(ids)
        end = min(start + PREFILL_TOKENS, self.front_length)
        tap = self.front_hidden[:, start:end]
        yield from self._layers(tap, 6, 28, start, cache=self.cache)
        self.plain_ids.extend(ids[start:end])

    def next_hidden(self, summary, reply_ids):
        """Rebuild the face-dependent suffix from embeddings for one next token."""
        body = self.qwen.body_tokens(summary)
        suffix = torch.cat((body, self._embed(reply_ids)), dim=1)
        hidden = yield from self._layers(
            suffix, 0, 28, len(self.plain_ids), cache=TextCacheView(self.cache)
        )
        return self.qwen.decoder.norm(hidden[:, -1])


class Phase(str, Enum):
    READY = "ready"
    PREFILLING = "prefilling"
    REACTING = "reacting"
    STREAMING = "streaming"


@dataclass
class Turn:
    identifier: int
    messages: list[dict[str, str]]
    prompt: list[int]
    reused: int
    started: float
    previous_text: tuple
    start_tick: int | None = None
    latest_frame: tuple[int, torch.Tensor] | None = None
    tokens: list[int] = field(default_factory=list)
    visible: str = ""
    commit_ids: list[int] | None = None
    first_frame_ms: float | None = None
    first_token_ms: float | None = None


class LiveChat:
    def __init__(self, system, publish):
        self.system = system
        self.qwen = system.qwen
        self.tokenizer = self.qwen.tokenizer
        self.face = FaceLoop(system)
        self.publish = publish
        self.scheduler = BrainScheduler(system.config)
        self.device = self.qwen.markers.device
        self.hz = system.config["plant"]["hz"]
        self.reply_limit = min(64, system.config["model"]["max_new_tokens"])
        self.body_size = system.config["model"]["summary_tokens"] + len(
            self.qwen.markers
        )
        self.metadata = system.run_metadata()
        self.intent_trained = "intent_head" not in self.metadata["untrained_components"]
        eos = self.qwen.base.generation_config.eos_token_id
        self.stop_ids = set(eos if isinstance(eos, list) else [eos])
        self.stop_ids.add(self.tokenizer.eos_token_id)
        self.stop_ids.add(self.tokenizer.convert_tokens_to_ids("<|im_start|>"))
        self.serial = 0
        self.revision = 0
        self.work = None
        self.reset()

    def emit(self, kind, **data):
        self.publish({"kind": kind, "revision": self.revision, **data})

    def render(self, messages, *, generate=False):
        return self.tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            return_dict=True,
            add_generation_prompt=generate,
            enable_thinking=False,
        )["input_ids"]

    def reset(self):
        self.cancel_work()
        self.revision += 1
        self.turn = None
        self.phase = Phase.READY
        self.running = False
        self.face.reset()
        self.scheduler.reset()
        self.cache = ConversationCache(self.qwen)
        self.messages = [{"role": "system", "content": ""}]
        self.face_ids = []
        self.intent = self.target_intent = Intent.neutral(1, self.device)
        self.pending_intent = None
        self.emit("reset", metadata=self.metadata)

    def submit(self, text, system_prompt=""):
        if self.turn is not None:
            raise ValueError("A reply is already in progress")
        started = monotonic()
        messages = event_messages(self.messages, text, system_prompt)
        ids = self.render(messages, generate=True)
        if len(ids) + self.body_size + self.reply_limit > CONTEXT_TOKENS:
            raise ValueError(
                "Conversation context is full. Shorten the prompts or start a new session."
            )
        previous = self.face_ids, self.face.text_hidden, self.face.text_times
        self.serial += 1
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        self.turn = Turn(
            self.serial, messages, ids, self.cache.align(ids), started, previous
        )
        self.pending_intent = None
        self.target_intent = Intent.neutral(1, self.device)
        self.phase = Phase.PREFILLING
        self.emit(
            "turn",
            turn=self.serial,
            text=text,
            prompt=self.tokenizer.decode(
                ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
            ),
            reused=self.turn.reused,
            prompt_tokens=len(ids),
        )

    def begin_reaction(self, turn):
        turn.start_tick = self.face.plant_state.tick
        # A cached representation keeps its arrival time only with the same causal prefix.
        common = matching_prefix(self.face_ids, turn.prompt)
        arrived = torch.full(
            (1, len(turn.prompt) - common),
            turn.start_tick,
            device=self.device,
            dtype=torch.long,
        ) / self.hz
        if common:
            arrived = torch.cat((self.face.text_times[:, :common], arrived), dim=1)
        self.face_ids = turn.prompt
        self.face.text_times = arrived
        self.face.text_hidden = self.cache.front_hidden
        self.running = True
        self.phase = Phase.REACTING

    def stop(self, error=None):
        if self.turn is None:
            return
        turn = self.turn
        self.cancel_work()
        self.turn = None
        self.phase = Phase.READY
        self.revision += 1
        self.cache.align(self.render(self.messages))
        self.face_ids, self.face.text_hidden, self.face.text_times = (
            turn.previous_text
        )
        self.pending_intent = None
        self.target_intent = Intent.neutral(1, self.device)
        self.emit("stopped", turn=turn.identifier, error=error)

    def cancel_work(self):
        if self.work is not None:
            self.work.close()
            self.work = None

    def tick(self, lag_ms):
        turn = self.turn
        tick = self.face.plant_state.tick
        if self.pending_intent is not None and tick >= self.pending_intent[0]:
            self.target_intent = self.pending_intent[1]
            self.pending_intent = None
        self.intent = self.scheduler.filter_intent(self.intent, self.target_intent)
        pred, _ = self.face.predict(self.intent)
        reacting = turn is not None and turn.start_tick is not None
        if reacting and tick > turn.start_tick and turn.commit_ids is None:
            # The last hidden state describes the observation at tick, before advance.
            turn.latest_frame = tick, pred.hidden[:, -1:].clone()
        observation = self.face.advance(self.intent.command(pred.expression[:, -1]))
        tick += 1
        first = reacting and turn.first_frame_ms is None
        if first or tick % FRAME_INTERVAL == 0:
            vertices = observation.vertices[0].cpu().numpy().astype("<f4", copy=False)
            if first:
                turn.first_frame_ms = (monotonic() - turn.started) * 1000
            self.emit(
                "frame",
                tick=tick,
                lag_ms=lag_ms,
                keyframe=first,
                vertices=vertices.tobytes(),
            )

    def language_step(self):
        """Yield between decoder layer groups so long GPU work can share the clock."""
        if self.work is None:
            self.work = self.language_job()
        try:
            next(self.work)
        except StopIteration as result:
            self.work = None
            return result.value
        return True

    def language_job(self):
        turn = self.turn
        if turn is None:
            return False
        if self.phase is Phase.PREFILLING:
            if self.cache.front_length < len(turn.prompt):
                yield from self.cache.prefill_front(turn.prompt)
            else:
                self.begin_reaction(turn)
            return True
        if turn.commit_ids is not None:
            if len(self.cache.plain_ids) < min(CONTEXT_TOKENS, len(turn.commit_ids)):
                yield from self.cache.prefill(turn.commit_ids[:CONTEXT_TOKENS])
            else:
                self.messages = turn.messages
                self.turn = None
                self.phase = Phase.READY
                self.emit(
                    "done",
                    turn=turn.identifier,
                    text=turn.visible,
                    tokens=len(turn.tokens),
                    first_frame_ms=turn.first_frame_ms,
                    first_token_ms=turn.first_token_ms,
                    elapsed_ms=(monotonic() - turn.started) * 1000,
                    peak_mib=(
                        torch.cuda.max_memory_allocated(self.device) / 2**20
                        if self.device.type == "cuda"
                        else None
                    ),
                )
            return True
        if len(self.cache.plain_ids) < len(turn.prompt):
            yield from self.cache.prefill(turn.prompt)
            return True
        if turn.latest_frame is None:
            return False
        face_tick, face_hidden = turn.latest_frame
        summary = self.system.expression.summarize(face_hidden)
        hidden = yield from self.cache.next_hidden(summary, turn.tokens)
        if self.phase is Phase.REACTING:
            self.phase = Phase.STREAMING
            if self.intent_trained:
                delay = round(self.hz * self.system.config["runtime"]["brain_delay"])
                self.pending_intent = (
                    face_tick + delay,
                    self.system.expression.decode_intent(hidden),
                )
        token = int(self.qwen.base.lm_head(hidden).argmax(-1).item())
        if token not in self.stop_ids:
            turn.tokens.append(token)
            if turn.first_token_ms is None:
                turn.first_token_ms = (monotonic() - turn.started) * 1000
            turn.visible = self.tokenizer.decode(turn.tokens, skip_special_tokens=True)
            self.emit(
                "token",
                turn=turn.identifier,
                token=token,
                face_tick=face_tick,
                text=turn.visible.rstrip("\ufffd"),
            )
        if token in self.stop_ids or len(turn.tokens) >= self.reply_limit:
            turn.messages.append({"role": "assistant", "content": turn.visible})
            turn.commit_ids = self.render(turn.messages)
            self.cache.align(turn.commit_ids)
        return True
