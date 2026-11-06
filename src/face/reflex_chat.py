"""Live Qwen3.5 orchestration for the reflex–regulation model."""

from dataclasses import dataclass, field
import re
from time import monotonic

import torch

from .chat import (
    CONTEXT_TOKENS,
    FRAME_INTERVAL,
    LiveChat,
    Phase,
    event_messages,
    matching_prefix,
)
from .reflex import DualFace, FacePhase
from .reflex_qwen import HybridConversation

SENTENCE_END = re.compile(r"""[.!?。！？]+[”’"')\]]*\s*$""")


@dataclass
class ReflexTurn:
    identifier: int
    messages: list
    prompt: list
    profile_end: int
    stable_end: int
    started: float
    prior_text: tuple
    start_tick: int | None = None
    thinking_started: float | None = None
    thinking: list = field(default_factory=list)
    reply: list = field(default_factory=list)
    visible: str = ""
    commit_reason: str | None = None
    commit_ids: list | None = None
    first_frame_ms: float | None = None
    first_token_ms: float | None = None
    sentence_boundary: int = 0


class ReflexChat(LiveChat):
    def __init__(self, system, publish):
        self.system = system.eval()
        self.qwen = system.qwen
        self.tokenizer = self.qwen.tokenizer
        self.publish = publish
        self.device = self.qwen.markers.device
        self.hz = system.config["plant"]["hz"]
        self.params = system.params["regulator"]
        self.reply_limit = system.config["model"]["max_new_tokens"]
        self.think_end = self.tokenizer.convert_tokens_to_ids("</think>")
        self.think_start = self.tokenizer.convert_tokens_to_ids("<think>")
        self.stop_ids = {
            self.tokenizer.eos_token_id,
            self.qwen.base.config.eos_token_id,
            self.tokenizer.convert_tokens_to_ids("<|im_start|>"),
            self.tokenizer.convert_tokens_to_ids("<|endoftext|>"),
        }
        self.metadata = system.run_metadata()
        self.regulation_trained = (
            system.controller_trained and "C" in system.completed_stages
        )
        self.serial = self.revision = 0
        self.work = None
        self.reset()

    def set_phase(self, phase):
        self.face_phase = phase
        self.emit(
            "phase",
            phase=phase.name.lower(),
            turn=None if self.turn is None else self.turn.identifier,
        )

    def reset(self):
        self.cancel_work()
        self.revision += 1
        self.turn = None
        self.phase = Phase.READY
        self.face_phase = FacePhase.LISTEN
        self.running = False
        self.face = DualFace(self.system)
        self.cache = HybridConversation(self.qwen)
        self.messages = [{"role": "system", "content": ""}]
        self.front_ids, self.late_ids = [], []
        self.profile = None
        self.emit("reset", metadata=self.metadata)

    def submit(self, text, system_prompt=""):
        if self.turn is not None:
            raise ValueError("A reply is already in progress")
        started = monotonic()
        messages = event_messages(self.messages, text, system_prompt, thinking=True)
        ids = self.qwen.render(messages, generate=True)
        reserve = self.params["thinking_tokens"] + self.reply_limit + 13
        if len(ids) + reserve > CONTEXT_TOKENS:
            raise ValueError(
                "Conversation context is full. Shorten the prompts or start a new session."
            )
        profile_end = self.qwen.profile_end(messages, ids)
        stable_end = matching_prefix(ids, self.qwen.render(messages))
        self.cache.save()
        reused = self.cache.align(ids)
        self.serial += 1
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        self.turn = ReflexTurn(
            self.serial,
            messages,
            ids,
            profile_end,
            stable_end,
            started,
            (
                self.front_ids,
                self.late_ids,
                self.face.text_hidden,
                self.face.text_times,
                self.face.late_hidden,
                self.face.late_times,
                self.face.persona,
                self.profile,
            ),
        )
        self.phase = Phase.PREFILLING
        self.set_phase(FacePhase.LISTEN)
        self.emit(
            "turn",
            turn=self.serial,
            text=text,
            reused=reused,
            prompt_tokens=len(ids),
            prompt=self.tokenizer.decode(ids, clean_up_tokenization_spaces=False),
        )

    def stop(self, error=None):
        if self.turn is None:
            return
        turn = self.turn
        self.cancel_work()
        self.turn = None
        self.revision += 1
        self.cache.align(
            self.qwen.render(self.messages) if self.messages[0]["content"] else []
        )
        (
            self.front_ids,
            self.late_ids,
            self.face.text_hidden,
            self.face.text_times,
            self.face.late_hidden,
            self.face.late_times,
            self.face.persona,
            self.profile,
        ) = turn.prior_text
        self.phase = Phase.READY
        self.face.regulator.relax()
        self.face.thought = None
        self.face_phase = FacePhase.AFTERGLOW
        self.emit("stopped", turn=turn.identifier, error=error)

    def update_tap(self, ids, hidden, *, late=False):
        attr = "late" if late else "text"
        previous_ids = self.late_ids if late else self.front_ids
        common = matching_prefix(previous_ids, ids)
        previous_times = getattr(self.face, attr + "_times")
        arrived = torch.full((1, len(ids) - common), self.face.now, device=self.device)
        if common:
            arrived = torch.cat((previous_times[:, :common], arrived), -1)
        # Keep full prefix timestamps so retokenization preserves prior arrivals.
        if late:
            self.late_ids = ids
        else:
            self.front_ids = ids
        setattr(self.face, attr + "_times", arrived)
        setattr(self.face, attr + "_hidden", hidden)

    def update_front(self, turn, end, hidden):
        first = turn.start_tick is None
        if first:
            turn.start_tick = self.face.plant_state.tick
            self.face.begin()
        ids = turn.prompt[:end]
        self.update_tap(ids, hidden)
        # Until layer 14 arrives, pad its missing suffix and mask it out.
        common = matching_prefix(self.late_ids, ids)
        if common:
            self.face.late_hidden = torch.nn.functional.pad(
                self.face.late_hidden[:, :common], (0, 0, 0, len(ids) - common)
            )
            self.face.late_times = torch.nn.functional.pad(
                self.face.late_times[:, :common],
                (0, len(ids) - common),
                value=float("inf"),
            )
        else:
            self.face.late_hidden = self.face.late_times = None
        if first:
            self.running = True
            self.phase = Phase.REACTING
            self.set_phase(FacePhase.REFLEX)

    def tick(self, lag_ms):
        turn = self.turn
        before = self.face.plant_state.tick
        if (
            turn is not None
            and self.face_phase == FacePhase.REFLEX
            and before - turn.start_tick >= self.hz * self.params["reflex_guard"]
        ):
            self.set_phase(FacePhase.THINK)
        observation, _ = self.face.tick(self.face_phase)
        tick = self.face.plant_state.tick
        first = (
            turn is not None
            and turn.start_tick is not None
            and turn.first_frame_ms is None
        )
        if first or tick % FRAME_INTERVAL == 0:
            if first:
                turn.first_frame_ms = (monotonic() - turn.started) * 1000
            vertices = observation.vertices.cpu().numpy().astype("<f4", copy=False)
            self.emit(
                "frame",
                tick=tick,
                lag_ms=lag_ms,
                keyframe=first,
                vertices=vertices[1].tobytes(),
                felt=vertices[0].tobytes(),
                ramp=self.face.last_ramp[0].tolist(),
            )

    def sample(self, hidden):
        sampling = self.system.params["sampling"]
        logits = self.qwen.base.lm_head(hidden[:, -1]).float() / sampling["temperature"]
        previous = list(set(self.turn.thinking + self.turn.reply))
        if previous:
            logits[:, previous] -= sampling["presence_penalty"]
        logits[:, self.think_start] = -torch.inf
        if self.turn.commit_reason is not None:
            logits[:, self.think_end] = -torch.inf
        values, ids = logits.topk(sampling["top_k"], -1)
        weights = values.softmax(-1)
        weights = weights.masked_fill(
            weights.cumsum(-1) - weights > sampling["top_p"], 0
        )
        return int(ids.gather(-1, torch.multinomial(weights, 1)).item())

    def commit(self, turn, hidden, reason):
        if turn.commit_reason is not None:
            return
        turn.commit_reason = reason
        self.face.commit = self.face.now
        if self.regulation_trained:
            now = max(self.face.now, self.face.event + self.params["reflex_guard"])
            self.face.regulator.accept(
                self.system.read(hidden[:, -1]), now, self.face.persona, commit=True
            )
        self.set_phase(FacePhase.REGULATE)
        self.emit(
            "commit",
            turn=turn.identifier,
            tick=self.face.plant_state.tick,
            reason=reason,
        )

    def language_job(self):
        turn = self.turn
        if turn is None:
            return False
        if turn.commit_ids is not None:
            if len(self.cache.ids) < len(turn.commit_ids):
                yield from self.cache.prefill(turn.commit_ids)
                return True
            self.cache.save()
            self.messages, self.turn = turn.messages, None
            self.phase = Phase.READY
            self.emit(
                "done",
                turn=turn.identifier,
                text=turn.visible,
                tokens=len(turn.reply),
                first_frame_ms=turn.first_frame_ms,
                first_token_ms=turn.first_token_ms,
                commit_reason=turn.commit_reason,
                elapsed_ms=(monotonic() - turn.started) * 1000,
                peak_mib=(
                    torch.cuda.max_memory_allocated(self.device) / 2**20
                    if self.device.type == "cuda"
                    else None
                ),
            )
            return True
        if len(self.cache.ids) < len(turn.prompt):
            start = len(self.cache.ids)
            boundary = min(
                x
                for x in (turn.profile_end, turn.stable_end, len(turn.prompt))
                if x > start
            )

            def front(end, hidden):
                if end >= turn.stable_end:
                    self.update_front(turn, end, hidden)

            yield from self.cache.prefill(turn.prompt, boundary, on_front=front)
            if len(self.cache.ids) in (turn.profile_end, turn.stable_end):
                self.cache.save()
            if start < turn.profile_end <= len(self.cache.ids):
                profile = turn.prompt[: turn.profile_end]
                if self.profile != profile:
                    self.face.persona = self.system.persona(
                        self.cache.taps[1][:, turn.profile_end - 1].float()
                    ).sigmoid()
                    self.profile = profile
            return True
        if turn.start_tick is None:
            self.update_front(turn, len(turn.prompt), self.cache.taps[0])
        if self.late_ids != turn.prompt:
            self.update_tap(turn.prompt, self.cache.taps[1], late=True)
        frame = self.face.frame
        if frame is None or frame.tick <= turn.start_tick:
            return False
        if self.face_phase == FacePhase.REGULATE:
            reg = self.face.regulator
            reached = (
                reg.rho + 1e-6 >= reg.last_target * self.params["public_ramp_threshold"]
            )
            if not reached.all():
                return False
            self.set_phase(FacePhase.SPEAK)
        self.phase = Phase.STREAMING
        summary = self.system.summarize(frame)
        if turn.thinking_started is None:
            turn.thinking_started = monotonic()
        thinking = turn.commit_reason is None
        hidden = yield from self.cache.suffix(summary, turn.thinking + turn.reply)
        if thinking:
            timeout = (
                monotonic() - turn.thinking_started >= self.params["thinking_seconds"]
            )
            cap = len(turn.thinking) >= self.params["thinking_tokens"]
            token = None if timeout or cap else self.sample(hidden)
            if timeout or cap or token in self.stop_ids:
                turn.thinking.append(self.think_end)
                reason = "timeout" if timeout else "token_cap" if cap else "early_eos"
                self.commit(turn, hidden, reason)
            else:
                turn.thinking.append(token)
                if token == self.think_end:
                    # The authoritative hidden state is at the delimiter itself.
                    frame = self.face.frame
                    hidden = yield from self.cache.suffix(
                        self.system.summarize(frame), turn.thinking
                    )
                    self.commit(turn, hidden, "think_end")
                elif len(turn.thinking) % self.params["stream_interval"] == 0:
                    if self.regulation_trained:
                        hidden = yield from self.cache.suffix(summary, turn.thinking)
                        now = max(
                            self.face.now, self.face.event + self.params["reflex_guard"]
                        )
                        self.face.regulator.accept(
                            self.system.read(hidden[:, -1]), now, self.face.persona
                        )
                    if (
                        self.params["thinking_feedback"]
                        and self.face.now
                        >= self.face.event + self.params["reflex_guard"]
                    ):
                        early, late = yield from self.cache.thought_taps(turn.thinking)
                        self.face.add_thought(early, late)
            return True

        token = self.sample(hidden)
        if token not in self.stop_ids:
            turn.reply.append(token)
            if turn.first_token_ms is None:
                turn.first_token_ms = (monotonic() - turn.started) * 1000
            turn.visible = self.tokenizer.decode(turn.reply, skip_special_tokens=True)
            self.emit(
                "token",
                turn=turn.identifier,
                token=token,
                face_tick=frame.tick,
                text=turn.visible.rstrip("\ufffd"),
            )
            if self.regulation_trained and self.system.sentence_trained:
                boundary = SENTENCE_END.search(turn.visible)
                if boundary is not None and boundary.start() >= turn.sentence_boundary:
                    turn.sentence_boundary = boundary.end()
                    hidden = yield from self.cache.suffix(
                        summary, turn.thinking + turn.reply
                    )
                    self.face.regulator.sentence(*self.system.sentence(hidden[:, -1]))
        if token in self.stop_ids or len(turn.reply) >= self.reply_limit:
            relaxation = None
            if self.system.teacher_trained:
                frame = self.face.frame
                hidden = yield from self.cache.suffix(
                    self.system.summarize(frame),
                    turn.thinking + turn.reply,
                    terminal=True,
                )
                relaxation = self.system.end_intent(hidden[:, -1])
            self.face.regulator.relax(relaxation, now=self.face.now)
            self.set_phase(FacePhase.AFTERGLOW)
            turn.messages.append({"role": "assistant", "content": turn.visible})
            turn.commit_ids = self.qwen.render(turn.messages)[:CONTEXT_TOKENS]
            self.cache.align(turn.commit_ids)
        return True
