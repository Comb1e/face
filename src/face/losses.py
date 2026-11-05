"""Missing labels remove their loss; they never become zero-valued supervision."""

from __future__ import annotations
import torch
import torch.nn.functional as F


def masked_mean(value, mask):
    mask = mask.to(value.dtype)
    while mask.ndim < value.ndim:
        mask = mask.unsqueeze(-1)
    mask = mask.expand_as(value)
    return (value * mask).sum() / mask.sum().clamp_min(1)


def sensing_losses(pred, labels, next_target, next_valid, config, positive_weight=None):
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
        "stage": masked_mean(stage, valid[..., 0]),
        "emotion": masked_mean(emotion, valid[..., 4]),
        "active": masked_mean(active, valid[..., 12:24]),
        "asymmetry": 0.5 * masked_mean(asym, valid[..., 24]),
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
    losses["forecast_controls"] = masked_mean(
        error[..., :204] * weights, mask[..., :204]
    )
    apex = torch.where(
        targets["apex_censored"], (1 - forecast[..., 204]).clamp_min(0), error[..., 204]
    )
    losses["forecast_apex"] = masked_mean(apex, mask[..., 204])
    losses["forecast_peaks"] = masked_mean(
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
            masked_mean(err[..., :51], next_valid)
            + 0.5 * masked_mean(err[..., 51:83], next_valid)
            + 0.5 * masked_mean(err[..., 83:], next_valid)
        )
    return losses


def trajectory_loss(realized, target, valid, config, *, trigger=None, regulation=False):
    error = (
        F.huber_loss(
            realized, target, reduction="none", delta=config["training"]["huber_delta"]
        )
        if regulation
        else (realized - target).abs()
    )
    if trigger is not None:
        weights = torch.ones_like(trigger, dtype=realized.dtype)
        for t in torch.nonzero(trigger).flatten().tolist():
            weights[t : t + 18] = 2
        error = error * weights[..., None]
    result = masked_mean(error, valid)
    if regulation and len(realized) > 3:
        jerk = realized[3:] - 3 * realized[2:-1] + 3 * realized[1:-2] - realized[:-3]
        result = result + config["training"]["jerk_weight"] * masked_mean(
            jerk.square(), valid[3:] & valid[2:-1] & valid[1:-2] & valid[:-3]
        )
    return result


def intent_priors(intent, config):
    t = config["training"]
    return t["z_prior"] * intent.z.square().mean() + t["gain_prior"] * (
        (intent.language - 1).square().mean() + (intent.gains - 1).square().mean()
    )
