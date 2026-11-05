"""Bounded inverse rig fitting, including its actual pairwise correctives.

Fits a canonical source FLAME model at beta=0, with global/neck pose fixed.
Each subject's neutral baseline is removed before fitting; displacements then
transfer over the verified identical topology.
No learned weights, actuator commands, or measured gaze are inferred.
"""

from __future__ import annotations

import numpy as np
import torch

from .config import GAZE
from .geometry import Flame, RigGeometry


def coefficients(a, pairs):
    return torch.cat((a, a[:, pairs[:, 0]] * a[:, pairs[:, 1]]), -1)


def fit_objective(a, gram, rhs, pairs, *, ridge, sparsity):
    """||c(a) D - y||² - ||y||² + ridge ||a||² + 2 sparsity Σa, per row."""
    c = coefficients(a, pairs)
    return (
        (c * (c @ gram - 2 * rhs)).sum(-1)
        + ridge * a.square().sum(-1)
        + 2 * sparsity * a.sum(-1)
    )


def bounded_fit(gram, rhs, pairs, *, ridge, sparsity, iterations, tolerance):
    """Two-metric projected Newton (Bertsekas 1982) on the box [0, 1].

    Minimizes ||c(a) D - y||² + ridge ||a||² + 2 sparsity Σa in the compressed
    Gram form, where c(a) appends the pair products. The L1 term is linear on
    a >= 0 and discourages antagonist co-activation (cf. Racković et al.).
    Each step solves the Gauss-Newton system on the free set; variables
    binding at a bound take a scaled gradient step. An Armijo search on the
    projected arc keeps descent, and iteration stops when the scaled
    projected-gradient norm is below ``tolerance``. Solved in float64;
    returns the input dtype.
    """
    dtype = gram.dtype
    gram, rhs = gram.double(), rhs.double()
    n = gram.shape[0] - len(pairs)
    eye = torch.eye(n, device=gram.device, dtype=gram.dtype)
    rows = torch.arange(len(pairs), device=gram.device)

    def box(x):
        return x.clamp(0, 1)

    def objective(x):
        return fit_objective(x, gram, rhs, pairs, ridge=ridge, sparsity=sparsity)

    def jacobian(x):
        derivative = x.new_zeros(len(x), len(pairs), n)
        derivative[:, rows, pairs[:, 0]] = x[:, pairs[:, 1]]
        derivative[:, rows, pairs[:, 1]] += x[:, pairs[:, 0]]
        return torch.cat((eye.expand(len(x), -1, -1), derivative), 1)

    # The convex linear problem's clamped solution is a good start.
    a = torch.linalg.solve(gram[:n, :n] + ridge * eye, (rhs[:, :n] - sparsity).T)
    a = box(a.T)
    value = objective(a)
    active = torch.ones(len(a), dtype=torch.bool, device=a.device)
    for _ in range(iterations):
        j = jacobian(a)
        jt = j.transpose(1, 2)
        residual = coefficients(a, pairs) @ gram - rhs
        g = (jt @ residual.unsqueeze(-1)).squeeze(-1) + ridge * a + sparsity
        h = jt @ (gram @ j) + ridge * eye
        diagonal = h.diagonal(dim1=-2, dim2=-1).clamp_min(1e-30)
        # Diagonally scaled projected gradient: a unit-free change in controls.
        stationarity = (a - box(a - g / diagonal)).norm(dim=-1)
        active &= stationarity > tolerance
        if not active.any():
            break
        # Binding set: near a bound with the gradient pushing outward. The
        # epsilon band shrinks with stationarity so the free set cannot zigzag.
        epsilon = stationarity.clamp_max(1e-3)[:, None]
        binding = ((a <= epsilon) & (g > 0)) | ((a >= 1 - epsilon) & (g < 0))
        free = ~binding
        mask = free[:, :, None] & free[:, None, :]
        reduced = torch.where(mask, h, eye * diagonal[:, :, None])
        reduced = reduced + eye * (1e-12 * diagonal.mean(-1)[:, None, None])
        newton = torch.linalg.solve(
            reduced, torch.where(free, g, 0).unsqueeze(-1)
        ).squeeze(-1)
        # Binding variables move along the scaled gradient, toward their bound.
        direction = torch.where(free, newton, g / diagonal)
        free_slope = torch.where(free, g * direction, 0).sum(-1)
        step = torch.ones_like(value)
        accepted = torch.zeros_like(active)
        for _ in range(30):
            trial = box(a - step[:, None] * direction)
            trial_value = objective(trial)
            # Armijo rule on the projected arc (Bertsekas 1982): non-negative,
            # since the reduced Newton system is positive definite.
            decrease = step * free_slope + torch.where(
                binding, g * (a - trial), 0
            ).sum(-1)
            ok = active & ~accepted & (trial_value <= value - 1e-4 * decrease)
            a = torch.where(ok[:, None], trial, a)
            value = torch.where(ok, trial_value, value)
            accepted |= ok
            if (accepted | ~active).all():
                break
            step = torch.where(accepted, step, step / 2)
        # No decrease is possible within float64 precision: converged.
        active &= accepted
    return a.to(dtype)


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
        ).reshape(-1, 2)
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
    def deformation(self, parameters):
        """Source displacement of [T,53] expression50 + jaw3 parameters."""
        p = torch.as_tensor(parameters, device=self.device)
        expression = p.new_zeros(len(p), 100)
        expression[:, :50] = p[:, :50]
        return self.source(expression, jaw=p[:, 50:]) - self.source.neutral

    @torch.inference_mode()
    def fit(self, parameters):
        """parameters [T,53] at 60 Hz, already relative to the subject's neutral.

        Returns controls [T,51], landmark and surface residual RMS, and the
        source displacement RMS over the same skin vertices, in metres.
        """
        rhs, lm_rhs, surface_rhs, lm_norm, surface_norm = [], [], [], [], []
        step = self.settings["geometry_batch_frames"]
        for start in range(0, len(parameters), step):
            deformation = self.deformation(parameters[start : start + step])
            lm = self.source.landmarks(deformation).flatten(1) / 68**0.5
            surface = deformation[:, self.face].flatten(1) / len(self.face) ** 0.5
            sample = deformation[:, self.sampled].flatten(1) / len(self.sampled) ** 0.5
            features = torch.cat((lm, sample), -1)
            rhs.append(features @ self.dictionary.T)
            lm_rhs.append(lm @ self.lm_dictionary.T)
            surface_rhs.append(surface @ self.surface_dictionary.T)
            lm_norm.append(lm.square().sum(-1))
            surface_norm.append(surface.square().sum(-1))
        a = bounded_fit(
            self.gram,
            torch.cat(rhs),
            self.pairs,
            ridge=self.settings["ridge"],
            sparsity=self.settings["sparsity"],
            iterations=self.settings["solver_iterations"],
            tolerance=self.settings["solver_tolerance"],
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

        surface_norm = torch.cat(surface_norm)
        result = a.new_zeros(len(a), 51)
        result[:, self.active] = a
        return (
            result.cpu().numpy().astype(np.float32),
            rms(self.lm_gram, lm_rhs, lm_norm).cpu().numpy(),
            rms(self.surface_gram, surface_rhs, [surface_norm]).cpu().numpy(),
            surface_norm.sqrt().cpu().numpy(),
        )


def quality_gate(landmark_error, surface_error, displacement, settings):
    """Absolute 2 mm-style ceilings, plus a relative surface gate on moving frames.

    A frame moving at least ``relative_floor_m`` must also explain the motion:
    its surface residual may be at most ``relative_surface_tolerance`` of the
    source displacement, so an all-zero fit cannot pass a moving face.
    """
    moving = displacement >= settings["relative_floor_m"]
    explained = surface_error <= settings["relative_surface_tolerance"] * displacement
    return (
        (landmark_error <= settings["landmark_tolerance_m"])
        & (surface_error <= settings["surface_tolerance_m"])
        & (~moving | explained)
    )
