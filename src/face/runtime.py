"""Offline closed-loop replay. Simulation ticks and elapsed inference time are distinct."""

from __future__ import annotations
import time
import torch
from .types import Intent
from .scheduler import BrainScheduler


class FaceLoop:
    def __init__(self, system):
        if system.qwen is None:
            raise ValueError("Runtime requires the real Qwen backend")
        if system.plant.geometry is None:
            raise ValueError("Runtime requires a calibrated FLAME rig")
        self.system = system.eval()
        self.config = system.config
        self.reset()

    def reset(self):
        device = next(self.system.expression.parameters()).device
        self.plant_state = self.system.plant.reset(device=device)
        self.intent = Intent.neutral(1, device)
        self.target_intent = Intent.neutral(1, device)
        rig = self.system.plant.geometry
        p, s = rig.features(rig.neutral[None])
        self.features = [torch.cat((torch.zeros(1, 153, device=device), p, s), -1)]
        self.text_hidden = None
        self.text_times = None

    def predict(self, intent):
        history = torch.stack(self.features, 1)
        start = self.plant_state.tick - history.shape[1] + 1
        times = (
            torch.arange(start, start + history.shape[1], device=history.device)[None]
            / self.config["plant"]["hz"]
        )
        pred = self.system.expression(
            history,
            self.text_hidden,
            intent=intent,
            times=times,
            text_times=self.text_times,
        )
        return pred, history

    def advance(self, command):
        self.plant_state, observation = self.system.plant.step(
            command, self.plant_state
        )
        self.features.append(observation.features)
        if len(self.features) > self.config["model"]["window"]:
            self.features = self.features[-self.config["model"]["window"] :]
        return observation


class ClosedLoopRuntime(FaceLoop):
    def reset(self):
        super().reset()
        if hasattr(self, "scheduler"):
            self.scheduler.reset()
        else:
            self.scheduler = BrainScheduler(self.config)
        self.text = ""
        self.reports = []
        self.latencies = []
        self.latest_summaries = None
        self.next_summary_time = 0.0
        self.summary_updates = 0

    def update_text(self, text, *, revision=False):
        self.text = text if revision else self.text + text
        if revision:
            self.scheduler.revise()
            self.latest_summaries = None
            self.next_summary_time = 0.0
        tokens = self.system.qwen.tokenize(self.text)
        self.text_hidden = self.system.qwen.front(
            tokens["input_ids"], tokens.get("attention_mask"), cached=True
        )

    @torch.no_grad()
    def tick(self):
        now = self.plant_state.tick / 60
        ready = self.scheduler.take_ready(now)
        if ready is not None:
            self.target_intent = ready["intent"]
            self.reports.append(
                {k: v for k, v in ready.items() if k != "intent"} | {"applied_at": now}
            )
        self.intent = self.scheduler.filter_intent(self.intent, self.target_intent)
        pred, history = self.predict(self.intent)
        if now + 1e-9 >= self.next_summary_time or self.latest_summaries is None:
            self.latest_summaries = self.system.expression.summarize(pred.hidden)
            self.next_summary_time = now + 1 / self.config["runtime"]["summary_hz"]
            self.summary_updates += 1
        command = self.intent.command(pred.expression[:, -1])
        reasons = self.scheduler.triggers(
            pred.state[0, -1], pred.forecast[0, -1], command[0], history[0, -1, :51]
        )
        request = self.scheduler.poll(now, reasons)
        if request is not None:
            begin = time.perf_counter()
            summaries = self.latest_summaries
            tokens = self.system.qwen.tokenize(self.text, chat=True)
            brain, index = self.system.qwen.body_forward(tokens["input_ids"], summaries)
            intent = self.system.expression.decode_intent(brain[:, index])
            report = self.system.qwen.generate_report(tokens["input_ids"], summaries)[0]
            if history.is_cuda:
                torch.cuda.synchronize(history.device)
            elapsed = time.perf_counter() - begin
            self.latencies.append(elapsed)
            self.scheduler.complete(
                request,
                {
                    "intent": intent,
                    "report": report,
                    "observed_at": now,
                    "wall_seconds": elapsed,
                    **self.system.run_metadata(),
                },
            )
        observation = self.advance(command)
        return observation, pred, command
