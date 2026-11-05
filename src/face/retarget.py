"""Bounded inverse rig fitting, including its actual pairwise correctives.

Fits a canonical source FLAME model at beta=0, with global/neck pose fixed.
Source-neutral displacements transfer over the verified identical topology.
No learned weights, actuator commands, or measured gaze are inferred.
"""

from __future__ import annotations

import numpy as np
import torch

from .config import GAZE
from .geometry import Flame, RigGeometry


def coefficients(a, pairs):
    return torch.cat((a, a[:, pairs[:, 0]] * a[:, pairs[:, 1]]), -1)


def bounded_fit(gram, rhs, pairs, *, ridge, linear_iterations, nonlinear_iterations):
    """Solve in the small exact polynomial basis; retain the best bounded iterate."""
    n = gram.shape[0] - len(pairs)
    eye = torch.eye(n, device=gram.device, dtype=gram.dtype)
    h = gram[:n, :n] + ridge * eye
    step = torch.linalg.eigvalsh(h)[-1].clamp_min(1e-12).reciprocal()
    a = torch.linalg.solve(h, rhs[:, :n].T).T.clamp(0, 1)
    y = a.clone()
    momentum = 1.0
    for _ in range(linear_iterations):
        updated = (y - step * (y @ h - rhs[:, :n])).clamp(0, 1)
        next_momentum = (1 + (1 + 4 * momentum**2) ** 0.5) / 2
        y = updated + ((momentum - 1) / next_momentum) * (updated - a)
        a, momentum = updated, next_momentum

    def objective(x):
        c = coefficients(x, pairs)
        return (c * (c @ gram - 2 * rhs)).sum(-1) + ridge * x.square().sum(-1)

    best = objective(a)
    # Projected Gauss-Newton with bounded line search and a descent fallback.
    # The compressed Gram preserves the exact vertex/landmark objective.
    identity = eye.expand(len(a), -1, -1)
    rows = torch.arange(len(pairs), device=a.device)
    for _ in range(nonlinear_iterations):
        c = coefficients(a, pairs)
        derivative = a.new_zeros(len(a), len(pairs), n)
        derivative[:, rows, pairs[:, 0]] = a[:, pairs[:, 1]]
        derivative[:, rows, pairs[:, 1]] += a[:, pairs[:, 0]]
        jacobian = torch.cat((identity, derivative), 1)
        jt = jacobian.transpose(1, 2)
        gradient = (jt @ (c @ gram - rhs).unsqueeze(-1)).squeeze(-1) + ridge * a
        curvature = jt @ (gram @ jacobian) + ridge * identity
        # Keep the FP32 batched solve positive definite even for redundant shapes.
        damping = curvature.diagonal(dim1=-2, dim2=-1).mean(-1) * 1e-5 + 1e-10
        direction = torch.linalg.solve(
            curvature + damping[:, None, None] * identity, gradient.unsqueeze(-1)
        ).squeeze(-1)
        candidate = a
        for scale in (1.0, 0.5, 0.25, 0.125):
            trial = (a - scale * direction).clamp(0, 1)
            value = objective(trial)
            improve = value < best
            candidate = torch.where(improve[:, None], trial, candidate)
            best = torch.minimum(best, value)
        trial = (a - step * gradient / 4).clamp(0, 1)
        value = objective(trial)
        candidate = torch.where((value < best)[:, None], trial, candidate)
        best = torch.minimum(best, value)
        a = candidate
    return a


class FlameRetargeter:
    def __init__(self, model, landmarks, rig_path, settings, device):
        self.settings = settings
        self.device = torch.device(device)
        self.source = Flame(model, landmarks).to(device).eval()
        self.rig = RigGeometry(rig_path).to(device).eval()
        if not torch.equal(self.source.faces, self.rig.faces):
            raise ValueError(
                "FLAME source and destination triangle topology/order differ"
            )
        self.active = [i for i in range(51) if i not in GAZE]
        inverse = {old: new for new, old in enumerate(self.active)}
        self.pairs = torch.tensor(
            [[inverse[int(a)], inverse[int(b)]] for a, b in self.rig.corrective_pairs],
            device=device,
        )
        sampled = []
        for patch in range(16):
            ids = torch.nonzero(self.rig.patch_ids == patch).flatten()
            if not len(ids):
                raise ValueError(f"No vertices for retargeting patch {patch}")
            index = (
                torch.linspace(
                    0,
                    len(ids) - 1,
                    min(len(ids), settings["vertices_per_patch"]),
                    device=device,
                )
                .round()
                .long()
            )
            sampled.append(ids[index])
        self.sampled = torch.cat(sampled)
        self.face = torch.nonzero(self.rig.patch_ids >= 0).flatten()
        dictionary = torch.cat((self.rig.deltas[self.active], self.rig.correctives))
        self.lm_dictionary = self.rig.landmarks(dictionary).flatten(1) / (68**0.5)
        self.surface_dictionary = (
            dictionary[:, self.face].flatten(1) / len(self.face) ** 0.5
        )
        sample = dictionary[:, self.sampled].flatten(1) / len(self.sampled) ** 0.5
        self.dictionary = torch.cat((self.lm_dictionary, sample), -1)
        self.gram = self.dictionary @ self.dictionary.T
        self.lm_gram = self.lm_dictionary @ self.lm_dictionary.T
        self.surface_gram = self.surface_dictionary @ self.surface_dictionary.T

    @torch.inference_mode()
    def fit(self, parameters):
        """parameters [T,53]: source expression50 + jaw axis-angle3, at 60 Hz."""
        rhs, lm_rhs, surface_rhs, lm_norm, surface_norm = [], [], [], [], []
        step = self.settings["geometry_batch_frames"]
        for start in range(0, len(parameters), step):
            p = torch.as_tensor(parameters[start : start + step], device=self.device)
            expression = p.new_zeros(len(p), 100)
            expression[:, :50] = p[:, :50]
            deformation = self.source(expression, jaw=p[:, 50:]) - self.source.neutral
            lm = self.source.landmarks(deformation).flatten(1) / 68**0.5
            surface = deformation[:, self.face].flatten(1) / len(self.face) ** 0.5
            sample = deformation[:, self.sampled].flatten(1) / len(self.sampled) ** 0.5
            features = torch.cat((lm, sample), -1)
            rhs.append(features @ self.dictionary.T)
            lm_rhs.append(lm @ self.lm_dictionary.T)
            surface_rhs.append(surface @ self.surface_dictionary.T)
            lm_norm.append(lm.square().sum(-1))
            surface_norm.append(surface.square().sum(-1))
        rhs = torch.cat(rhs)
        a = bounded_fit(
            self.gram,
            rhs,
            self.pairs,
            ridge=self.settings["ridge"],
            linear_iterations=self.settings["linear_iterations"],
            nonlinear_iterations=self.settings["nonlinear_iterations"],
        )
        c = coefficients(a, self.pairs)

        def rms(gram, products, squared_norm):
            return (
                (
                    (c * (c @ gram - 2 * torch.cat(products))).sum(-1)
                    + torch.cat(squared_norm)
                )
                .clamp_min(0)
                .sqrt()
            )

        lm_error = rms(self.lm_gram, lm_rhs, lm_norm)
        surface_error = rms(self.surface_gram, surface_rhs, surface_norm)
        result = a.new_zeros(len(a), 51)
        result[:, self.active] = a
        return (
            result.cpu().numpy().astype(np.float32),
            lm_error.cpu().numpy(),
            surface_error.cpu().numpy(),
        )
