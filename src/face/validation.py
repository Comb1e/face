"""Numerical geometry checks; absent licensed assets are never replaced by test geometry."""

from __future__ import annotations
import numpy as np
import torch
from .config import CONTROLS, GAZE
from .geometry import (
    LIP_SEAM,
    RigGeometry,
    mirror_map,
    mirrored_name,
    single_shapes,
)


def validate_rig(path, config):
    rig = RigGeometry(path)
    g = config["geometry"]
    with np.load(path, allow_pickle=False) as f:
        targets = torch.from_numpy(f["target_landmarks"].copy())
    controls = torch.eye(51)
    expressive = [i for i in range(51) if i not in GAZE]
    with torch.no_grad():
        vertices = rig.blend(controls)
        errors = (rig.landmarks(vertices) - targets).square().sum(-1).mean(-1).sqrt()
        max_displacement = (vertices - rig.neutral).norm(dim=-1).amax(-1)
        full = single_shapes(rig.deltas, rig.correctives, rig.corrective_pairs)
        # Antagonists may be anti-parallel; near-parallel shapes are duplicates.
        unit = full[expressive].flatten(1)
        unit = unit / unit.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        cosine = (unit @ unit.T).fill_diagonal_(-1)
        first, second = divmod(int(cosine.argmax()), len(expressive))
        interaction = rig.correctives.norm(dim=-1).amax(-1)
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
        upper, lower = map(list, zip(*LIP_SEAM))
        clearance = lips[:, upper, 1] - lips[:, lower, 1]
        minimum_clearance = float(clearance.min())
        maximum_gap = float(clearance.max())
        mirror, distance = mirror_map(rig.neutral.numpy())
        mirror = torch.from_numpy(mirror)
        symmetry_errors = []
        for i, name in enumerate(CONTROLS):
            if name.endswith("Left") and mirrored_name(name) in CONTROLS:
                j = CONTROLS.index(mirrored_name(name))
                reflected = full[i, mirror].clone()
                reflected[:, 0] *= -1
                symmetry_errors.append(
                    float((reflected - full[j]).norm(dim=-1).mean())
                )
    checks = {
        "landmark_targets": bool((errors <= g["landmark_tolerance_m"]).all()),
        "distinct_controls": float(cosine.max()) <= g["duplicate_cosine"],
        "corrective_interactions": bool(
            (interaction >= g["corrective_floor_m"]).all()
        ),
        "individual_displacement_bound": bool(
            (max_displacement <= g["displacement_bound_m"]).all()
        ),
        "pair_displacement_bound": pair_bound <= g["displacement_bound_m"],
        "neutral_strain": neutral_strain < 1e-6,
        "gaze_isolation": gaze_skin < 1e-7,
        "lip_landmark_clearance": minimum_clearance >= -g["lip_tolerance_m"],
        # Clearance alone passes lips that never meet; mouthClose must seal them.
        "lip_seal": maximum_gap <= g["lip_clearance_m"] + g["lip_tolerance_m"],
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
        "max_shape_cosine": [
            CONTROLS[expressive[first]],
            CONTROLS[expressive[second]],
            float(cosine.max()),
        ],
        "corrective_max_m": interaction.tolist(),
        "pair_max_displacement_m": pair_bound,
        "minimum_lip_landmark_clearance_m": minimum_clearance,
        "maximum_lip_seam_gap_m": maximum_gap,
        "mirror_mean_control_error_m": max(symmetry_errors, default=0),
        "mirror_max_topology_distance_m": distance,
        "informativeness_r2": rig.metadata.get("informativeness_r2"),
        "limitations": [
            "Lip landmark clearance is a contact proxy; inspect Blender exports for surface interpenetration."
        ],
    }


def evaluate(system, dataset, settings=None):
    """Window-mean losses and causal-label metrics, in padded no-grad batches."""
    from .batches import collate, load_settings, prepare_dataset
    from .training import apply_settings, prepared_windows

    settings = settings or load_settings()
    device = next(system.expression.parameters()).device
    apply_settings(system, settings)
    prepare_dataset(dataset, system, settings)
    sums, counts = {}, {}
    tp = torch.zeros(12, device=device)
    fp = tp.clone()
    fn = tp.clone()
    stage_correct = stage_count = 0
    system.eval()

    def run(batch_windows):
        nonlocal stage_correct, stage_count, tp, fp, fn
        batch = collate(batch_windows, device)
        losses, pred = system.loss_for_batch(batch)
        usable = batch["usable"]
        for name, (value, present) in losses.items():
            present = present & usable
            sums[name] = sums.get(name, 0) + float(torch.where(present, value, 0).sum())
            counts[name] = counts.get(name, 0) + int(present.sum())
        # Padded ticks have no known fields, so they never count.
        fields = batch["state_valid"]
        known, stage_known = fields[..., 12:24], fields[..., 0]
        target = batch["state"]
        predicted = pred.state.float()
        flags = predicted[..., 12:24] >= 0.5
        true = target[..., 12:24] >= 0.5
        tp += (flags & true & known).sum((0, 1))
        fp += (flags & ~true & known).sum((0, 1))
        fn += (~flags & true & known).sum((0, 1))
        stage_correct += int(
            (
                (predicted[..., :4].argmax(-1) == target[..., :4].argmax(-1))
                & stage_known
            ).sum()
        )
        stage_count += int(stage_known.sum())

    pending = []
    size = settings["throughput"]["eval_windows"]
    with torch.no_grad():
        for _, _, window in prepared_windows(
            dataset,
            range(len(dataset)),
            system,
            True,
            settings["throughput"]["workers"],
        ):
            pending.append(window)
            if len(pending) == size:
                run(pending)
                pending = []
        if pending:
            run(pending)
    return {
        **system.run_metadata(),
        "episodes": len(dataset),
        "losses": {k: sums[k] / counts[k] for k in sums if counts[k]},
        "group_macro_f1": float((2 * tp / (2 * tp + fp + fn).clamp_min(1)).mean()),
        "stage_accuracy": stage_correct / max(stage_count, 1),
    }
