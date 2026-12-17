"""Small causal expression trunk and exactly specified numerical heads."""

from __future__ import annotations
import math
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from .types import Intent, Prediction


class Attention(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.dim = width // heads
        self.q = nn.Linear(width, width)
        self.k = nn.Linear(width, width)
        self.v = nn.Linear(width, width)
        self.out = nn.Linear(width, width)

    def forward(self, query, memory, allowed=None):
        b, t, d = query.shape
        s = memory.shape[1]
        if s == 0:
            return torch.zeros_like(query)

        def split(x):
            return x.reshape(b, -1, self.heads, self.dim).transpose(1, 2)

        mask = allowed[:, None] if allowed is not None else None
        value = F.scaled_dot_product_attention(
            split(self.q(query)),
            split(self.k(memory)),
            split(self.v(memory)),
            attn_mask=mask,
        )
        output = self.out(value.transpose(1, 2).reshape(b, t, d))
        if allowed is not None:
            output = output * allowed.any(-1, keepdim=True)
        return output


class TrunkBlock(nn.Module):
    def __init__(self, cross, config):
        super().__init__()
        m = config["model"]
        d = m["width"]
        self.self_attn = Attention(d, m["heads"])
        self.norm1 = nn.LayerNorm(d)
        self.cross_attn = Attention(d, m["heads"]) if cross else None
        self.norm2 = nn.LayerNorm(d)
        self.norm3 = nn.LayerNorm(d)
        self.ffn = nn.Sequential(
            nn.Linear(d, m["ffn"]), nn.GELU(), nn.Linear(m["ffn"], d)
        )
        self.film = nn.Linear(96, 2 * d)
        nn.init.zeros_(self.film.bias)

    def forward(self, x, text, causal, text_allowed, intent):
        h = self.norm1(x)
        x = x + self.self_attn(h, h, causal)
        if self.cross_attn is not None and text is not None:
            language = (
                intent.language[:, None]
                if intent.language.ndim == 2
                else intent.language
            )
            x = x + language * self.cross_attn(self.norm2(x), text, text_allowed)
        scale, shift = self.film(intent.z).chunk(2, -1)
        if scale.ndim == 2:
            scale, shift = scale[:, None], shift[:, None]
        x = x + self.ffn(self.norm3(x) * (1 + scale) + shift)
        return x


class ExpressionModel(nn.Module):
    def __init__(self, config, text_width=1024):
        super().__init__()
        self.config = config
        # Activation recomputation is a memory/speed choice, not model state.
        self.checkpointing = True
        d = config["model"]["width"]
        self.state_stem = nn.Sequential(nn.Linear(201, d), nn.GELU(), nn.Linear(d, d))
        self.tap_adapter = nn.Sequential(
            nn.LayerNorm(text_width), nn.Linear(text_width, d)
        )
        self.blocks = nn.ModuleList(
            [
                TrunkBlock(i in (1, 3, 5), config)
                for i in range(config["model"]["layers"])
            ]
        )
        self.norm = nn.LayerNorm(d)
        self.expression_head = nn.Linear(d, 51)
        self.state_head = nn.Linear(d, 25)
        self.forecast_head = nn.Linear(d, 217)
        self.next_state_head = nn.Linear(d, 99)
        self.queries = nn.Parameter(
            torch.randn(config["model"]["summary_tokens"], d) / math.sqrt(d)
        )
        self.summary_blocks = nn.ModuleList(
            [
                nn.TransformerDecoderLayer(
                    d,
                    config["model"]["heads"],
                    config["model"]["ffn"],
                    dropout=0,
                    batch_first=True,
                    norm_first=True,
                )
                for _ in range(config["model"]["summary_layers"])
            ]
        )
        self.projector = nn.Sequential(
            nn.Linear(d, text_width), nn.GELU(), nn.Linear(text_width, text_width)
        )
        self.register_buffer("projector_scale", torch.ones(text_width))
        self.register_buffer("projector_calibrated", torch.tensor(False))
        self.register_buffer("projector_calibration_tokens", torch.tensor(0))
        self.intent_head = nn.Sequential(
            nn.Linear(text_width, d), nn.GELU(), nn.Linear(d, 109)
        )
        nn.init.normal_(self.intent_head[-1].weight, std=1e-4)
        nn.init.zeros_(self.intent_head[-1].bias)
        with torch.no_grad():
            self.intent_head[-1].bias[96] = 6
            self.intent_head[-1].bias[97:] = math.log(2)

    def forward(self, features, *args, **kwargs):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=features.is_cuda):
            return self._forward(features, *args, **kwargs)

    def _forward(
        self,
        features,
        text_hidden=None,
        *,
        intent=None,
        times=None,
        text_times=None,
        text_valid=None,
        conditioning=None,
        text_residual=None,
        text_residual_times=None,
        controls_only=False,
    ):
        b, t, _ = features.shape
        d = self.config["model"]["width"]
        device = features.device
        intent = intent or Intent.neutral(b, device, features.dtype)
        times = (
            torch.arange(t, device=device).float()[None].expand(b, -1) / 60
            if times is None
            else times
        )
        positions = times * 60
        divisor = torch.exp(
            torch.arange(0, d, 2, device=device) * (-math.log(10000) / d)
        )
        positional = torch.zeros(b, t, d, device=device, dtype=features.dtype)
        positional[..., 0::2] = torch.sin(positions[..., None] * divisor)
        positional[..., 1::2] = torch.cos(positions[..., None] * divisor)
        x = self.state_stem(features) + positional
        if conditioning is not None:
            x = x + conditioning
        ticks = (times * 60).round().long()
        causal = (ticks[:, :, None] >= ticks[:, None, :]) & (
            (ticks[:, :, None] - ticks[:, None, :]) < self.config["model"]["window"]
        )
        text = None
        allowed = None
        if text_hidden is not None:
            # The first sequence position is excluded only from the trunk.
            text = self.tap_adapter(text_hidden[:, 1:].to(features.dtype))
            tt = (
                torch.zeros(b, text_hidden.shape[1], device=device)
                if text_times is None
                else text_times
            )
            valid = (
                torch.ones_like(tt, dtype=torch.bool)
                if text_valid is None
                else text_valid
            )
            allowed = (times[:, :, None] >= tt[:, None, 1:]) & valid[:, None, 1:]
            if text_residual is not None:
                late = times[:, :, None] >= text_residual_times[:, None, 1:]
                text = torch.cat((text, text + text_residual[:, 1:].to(text.dtype)), 1)
                allowed = torch.cat((allowed & ~late, allowed & late), -1)
        for block in self.blocks:
            if self.checkpointing and self.training and torch.is_grad_enabled():
                x = checkpoint(
                    block, x, text, causal, allowed, intent, use_reentrant=False
                )
            else:
                x = block(x, text, causal, allowed, intent)
        hidden = self.norm(x)
        if controls_only:
            last = hidden[:, -1]
            return self.expression_head(last).sigmoid(), last
        forecast = self.forecast_head(hidden)
        forecast = torch.cat(
            (
                (
                    features[..., :51, None].transpose(-1, -2)
                    + forecast[..., :204].reshape(b, t, 4, 51).tanh()
                )
                .clamp(0, 1)
                .reshape(b, t, 204),
                forecast[..., 204:].sigmoid(),
            ),
            -1,
        )
        nxt = self.next_state_head(hidden)
        nxt = torch.cat((nxt[..., :51].sigmoid(), nxt[..., 51:]), -1)
        return Prediction(
            self.expression_head(hidden).sigmoid(),
            self.state_head(hidden),
            forecast,
            nxt,
            hidden,
        )

    def summarize(self, hidden):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=hidden.is_cuda):
            return self._summarize(hidden)

    def _summarize(self, hidden, extra=None):
        q = self.queries[None].expand(len(hidden), -1, -1)
        for block in self.summary_blocks:
            q = block(q, hidden)
        projected = self.projector[0](q)
        if extra is not None:
            projected = projected + extra.to(projected.dtype)
        return self.projector[2](self.projector[1](projected)) * self.projector_scale

    @torch.no_grad()
    def calibrate_projector(self, text_hidden, summary_hidden):
        """Measure real block-6 states; invoked explicitly, never on held-out data."""
        output = self.projector(summary_hidden)
        self.projector_scale.copy_(
            text_hidden.float().square().mean((0, 1)).sqrt().clamp_min(1e-6)
            / output.float().square().mean((0, 1)).sqrt().clamp_min(1e-6)
        )
        self.projector_calibrated.fill_(True)
        self.projector_calibration_tokens.fill_(
            text_hidden.shape[0] * text_hidden.shape[1]
        )

    def decode_intent(self, brain_hidden, *, dropout=None):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=brain_hidden.is_cuda):
            raw = self.intent_head(brain_hidden.float()).float()
        z = raw[:, :96]
        if self.training:
            p = (
                self.config["training"]["intent_dropout"]
                if dropout is None
                else dropout
            )
            z = z * (torch.rand(len(z), 1, device=z.device) >= p)
        return Intent(z, raw[:, 96:97].sigmoid(), 1.5 * raw[:, 97:].sigmoid())
