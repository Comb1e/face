"""Numerical geometry checks; absent licensed assets are never replaced by test geometry."""

from __future__ import annotations
import numpy as np
import torch
from scipy.spatial import cKDTree
from .config import CONTROLS, GAZE
from .geometry import RigGeometry


def validate_rig(path, config):
    rig = RigGeometry(path)
    with np.load(path, allow_pickle=False) as f:
        targets = torch.from_numpy(f["target_landmarks"].copy())
    controls = torch.eye(51)
    with torch.no_grad():
        vertices = rig.blend(controls)
        errors = (rig.landmarks(vertices) - targets).square().sum(-1).mean(-1).sqrt()
        max_displacement = (vertices - rig.neutral).norm(dim=-1).amax(-1)
        pca, strain = rig.features(rig.neutral[None])
        # Check raw, physical strain; normalized neutral strain need not be zero.
        neutral_strain = float(rig.raw_strain(rig.neutral[None]).abs().max())
        gaze_skin = float(
            (
                vertices[list(GAZE)][:, rig.patch_ids >= 0]
                - rig.neutral[rig.patch_ids >= 0]
            )
            .abs()
            .max()
        )
        combinations = torch.zeros(len(rig.corrective_pairs), 51)
        combinations[torch.arange(len(combinations)), rig.corrective_pairs[:, 0]] = 1
        combinations[torch.arange(len(combinations)), rig.corrective_pairs[:, 1]] = 1
        combined = rig.blend(combinations)
        pair_bound = float((combined - rig.neutral).norm(dim=-1).max())
        closed = torch.zeros(2, 51)
        closed[:, 26] = 1
        closed[1, 24] = 1
        lips = rig.landmarks(rig.blend(closed))
        clearance = lips[:, [61, 62, 63], 1] - lips[:, [67, 66, 65], 1]
        minimum_clearance = float(clearance.min())
        mirrored = rig.neutral.numpy().copy()
        mirrored[:, 0] *= -1
        distance, mirror = cKDTree(rig.neutral.numpy()).query(mirrored)
        symmetry_errors = []
        for i, name in enumerate(CONTROLS):
            if name.endswith("Left") and name[:-4] + "Right" in CONTROLS:
                j = CONTROLS.index(name[:-4] + "Right")
                reflected = rig.deltas[i, mirror].clone()
                reflected[:, 0] *= -1
                symmetry_errors.append(
                    float((reflected - rig.deltas[j]).norm(dim=-1).mean())
                )
    g = config["geometry"]
    checks = {
        "landmark_targets": bool((errors <= g["landmark_tolerance_m"]).all()),
        "individual_displacement_bound": bool(
            (max_displacement <= g["displacement_bound_m"]).all()
        ),
        "pair_displacement_bound": pair_bound <= g["displacement_bound_m"],
        "neutral_strain": neutral_strain < 1e-6,
        "gaze_isolation": gaze_skin < 1e-7,
        "lip_landmark_clearance": minimum_clearance >= -g["lip_tolerance_m"],
        "mirrored_controls": max(symmetry_errors, default=0)
        <= g["landmark_tolerance_m"],
        "informativeness": rig.metadata.get("informativeness_r2", 1)
        < g["informativeness_r2"],
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "unreachable_controls": {
            name: float(error)
            for name, error in zip(CONTROLS, errors)
            if error > g["landmark_tolerance_m"]
        },
        "pair_max_displacement_m": pair_bound,
        "minimum_lip_landmark_clearance_m": minimum_clearance,
        "mirror_mean_control_error_m": max(symmetry_errors, default=0),
        "mirror_max_topology_distance_m": float(distance.max()),
        "informativeness_r2": rig.metadata.get("informativeness_r2"),
        "limitations": [
            "Lip landmark clearance is a contact proxy; inspect Blender exports for surface interpenetration."
        ],
    }


def evaluate(system, dataset):
    from .data import features_from_episode
    from .labels import labels_for_episode
    from .training import windows

    device = next(system.expression.parameters()).device
    sums = {}
    counts = {}
    tp = torch.zeros(12, device=device)
    fp = tp.clone()
    fn = tp.clone()
    stage_correct = stage_count = 0
    system.eval()
    with torch.no_grad():
        for episode in dataset:
            features = features_from_episode(
                episode, system.plant.geometry, system.config
            )
            labels = labels_for_episode(
                episode.arrays["realized"], system.config, episode.arrays["valid"]
            )
            for start, end in windows(episode, system.config, system.mode):
                losses, pred = system.loss_for_window(
                    episode, start, end, features, labels
                )
                for name, value in losses.items():
                    sums[name] = sums.get(name, 0) + float(value)
                    counts[name] = counts.get(name, 0) + 1
                valid = labels["state_valid"][start:end].to(device)
                target = labels["state"][start:end].to(device)
                predicted = pred.state[0]
                flags = predicted[:, 12:24] >= 0.5
                true = target[:, 12:24] >= 0.5
                tp += (flags & true & valid[:, None]).sum(0)
                fp += (flags & ~true & valid[:, None]).sum(0)
                fn += (~flags & true & valid[:, None]).sum(0)
                stage_correct += int(
                    (
                        (predicted[:, :4].argmax(-1) == target[:, :4].argmax(-1))
                        & valid
                    ).sum()
                )
                stage_count += int(valid.sum())
    return {
        **system.run_metadata(),
        "episodes": len(dataset),
        "losses": {k: sums[k] / counts[k] for k in sums},
        "group_macro_f1": float((2 * tp / (2 * tp + fp + fn).clamp_min(1)).mean()),
        "stage_accuracy": stage_correct / max(stage_count, 1),
    }
