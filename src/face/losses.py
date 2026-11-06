"""Missing labels remove their loss; they never become zero-valued supervision."""

from __future__ import annotations
import torch
import torch.nn.functional as F


def masked_mean(value, mask, per_row=False):
    """Mean over masked elements; ``per_row`` keeps the leading window dimension."""
    mask = mask.to(value.dtype)
    while mask.ndim < value.ndim:
        mask = mask.unsqueeze(-1)
    mask = mask.expand_as(value)
    if per_row:
        return (value * mask).flatten(1).sum(1) / mask.flatten(1).sum(1).clamp_min(1)
    return (value * mask).sum() / mask.sum().clamp_min(1)


def sensing_losses(
    pred, labels, next_target, next_valid, config, positive_weight=None, per_row=False
):
    def mean(value, mask):
        return masked_mean(value, mask, per_row)

    logits = pred.state_logits.float()
    targets = {k: v.to(logits.device) for k, v in labels.items()}
    # Per-field [..., 25] mask: history-dependent labels are unknown after resets.
    valid = targets["state_valid"]
    state = targets["state"]
    flat = logits.reshape(-1, 25)
    stage = F.cross_entropy(
        flat[:, :4],
        state[..., :4].argmax(-1).reshape(-1),
        label_smoothing=0.05,
        reduction="none",
    ).reshape(valid.shape[:-1])
    emotion = F.cross_entropy(
        flat[:, 4:12], state[..., 4:12].argmax(-1).reshape(-1), reduction="none"
    ).reshape(valid.shape[:-1])
    if positive_weight is None:
        positive_weight = torch.ones(12, device=logits.device)
    active = F.binary_cross_entropy_with_logits(
        logits[..., 12:24],
        state[..., 12:24],
        pos_weight=positive_weight,
        reduction="none",
    )
    asym = (logits[..., 24].sigmoid() - state[..., 24]).square()
    losses = {
        "stage": mean(stage, valid[..., 0]),
        "emotion": mean(emotion, valid[..., 4]),
        "active": mean(active, valid[..., 12:24]),
        "asymmetry": 0.5 * mean(asym, valid[..., 24]),
    }
    forecast = pred.forecast.float()
    target = targets["forecast"]
    mask = targets["forecast_valid"]
    error = F.huber_loss(
        forecast, target, reduction="none", delta=config["training"]["huber_delta"]
    )
    weights = forecast.new_tensor(
        config["labels"]["horizon_weights"]
    ).repeat_interleave(51)
    losses["forecast_controls"] = mean(error[..., :204] * weights, mask[..., :204])
    apex = torch.where(
        targets["apex_censored"], (1 - forecast[..., 204]).clamp_min(0), error[..., 204]
    )
    losses["forecast_apex"] = mean(apex, mask[..., 204])
    losses["forecast_peaks"] = mean(
        (forecast[..., 205:] - target[..., 205:]).square(), mask[..., 205:]
    )
    if next_target is not None:
        err = F.huber_loss(
            pred.next_state.float(),
            next_target,
            reduction="none",
            delta=config["training"]["huber_delta"],
        )
        losses["next_state"] = (
            mean(err[..., :51], next_valid)
            + 0.5 * mean(err[..., 51:83], next_valid)
            + 0.5 * mean(err[..., 83:], next_valid)
        )
    return losses


def trajectory_loss(realized, target, valid, config, *, trigger=None, regulation=False):
    """[T,51] windows give a scalar; [B,T,51] windows give one loss per window."""
    per_row = realized.ndim == 3
    error = (
        F.huber_loss(
            realized, target, reduction="none", delta=config["training"]["huber_delta"]
        )
        if regulation
        else (realized - target).abs()
    )
    if trigger is not None:
        weights = torch.ones_like(trigger, dtype=realized.dtype)
        for *row, t in torch.nonzero(trigger).tolist():
            weights[(*row, slice(t, t + 18))] = 2
        error = error * weights[..., None]
    result = masked_mean(error, valid, per_row)
    if regulation and realized.shape[-2] > 3:
        x = realized
        jerk = (
            x[..., 3:, :] - 3 * x[..., 2:-1, :] + 3 * x[..., 1:-2, :] - x[..., :-3, :]
        )
        v = valid
        result = result + config["training"]["jerk_weight"] * masked_mean(
            jerk.square(),
            v[..., 3:] & v[..., 2:-1] & v[..., 1:-2] & v[..., :-3],
            per_row,
        )
    return result


def intent_priors(intent, config, per_row=False):
    t = config["training"]

    def mean(x):
        return x.mean(-1) if per_row else x.mean()

    return t["z_prior"] * mean(intent.z.square()) + t["gain_prior"] * (
        mean((intent.language - 1).square()) + mean((intent.gains - 1).square())
    )
