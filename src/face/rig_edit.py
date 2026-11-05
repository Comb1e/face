"""Deterministic, topology-preserving correction after the bounded FLAME fit.

Minimize ||L d||² + screen ||d||² + weight ||B d - residual||².
This is a linear screened differential-coordinate edit, inspired by Sorkine et al.
(2004), not an additional FLAME expression component or an anatomical guarantee.
"""

from pathlib import Path
import json
import tomllib
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree
from .config import CONTROLS, file_fingerprint
from .geometry import save_bundle


def smooth_landmark_edit(edges, triangles, bary, free, residual, n, screen, weight):
    if screen <= 0 or weight <= 0:
        raise ValueError("Correction screen and landmark weight must be positive")
    adjacency = sparse.coo_matrix(
        (
            np.ones(2 * len(edges)),
            (np.r_[edges[:, 0], edges[:, 1]], np.r_[edges[:, 1], edges[:, 0]]),
        ),
        shape=(n, n),
    ).tocsr()
    degree = np.asarray(adjacency.sum(1)).ravel().clip(1)
    laplace = sparse.eye(n) - sparse.diags(1 / degree) @ adjacency
    embedding = sparse.coo_matrix(
        (bary.ravel(), (np.repeat(np.arange(len(triangles)), 3), triangles.ravel())),
        shape=(len(triangles), n),
    ).tocsr()
    lf, bf = laplace[:, free], embedding[:, free]
    hessian = (lf.T @ lf + screen * sparse.eye(len(free)) + weight * bf.T @ bf).tocsc()
    delta = np.zeros((n, 3))
    delta[free] = spsolve(hessian, weight * bf.T @ residual)
    return delta


def correct_jaw_shapes(path, out, settings_path=None):
    out = Path(out)
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite rig {out}")
    settings = tomllib.loads(
        Path(
            settings_path or Path(__file__).with_name("rig_correction.toml")
        ).read_text()
    )
    names = settings["controls"]
    if set(names) != {"jawOpen", "jawLeft", "jawRight"} or len(names) != 3:
        raise ValueError("Jaw correction requires exactly jawOpen, jawLeft, jawRight")
    with np.load(path, allow_pickle=False) as source:
        arrays = {k: source[k].copy() for k in source.files if k != "metadata"}
        metadata = json.loads(str(source["metadata"]))
    neutral = arrays["neutral"]
    original = arrays["deltas"].copy()

    def landmarks(v):
        return (v[arrays["lmk_triangles"]] * arrays["lmk_bary"][..., None]).sum(1)

    free = np.flatnonzero(arrays["patch_ids"] >= 0)
    for name in names:
        i = CONTROLS.index(name)
        residual = arrays["target_landmarks"][i] - landmarks(neutral + original[i])
        arrays["deltas"][i] += smooth_landmark_edit(
            arrays["edges"],
            arrays["lmk_triangles"],
            arrays["lmk_bary"],
            free,
            residual,
            len(neutral),
            settings["screen"],
            settings["landmark_weight"],
        )
    reflected = neutral.copy()
    reflected[:, 0] *= -1
    _, mirror = cKDTree(neutral).query(reflected)
    left, right = (CONTROLS.index("jaw" + side) for side in ("Left", "Right"))

    def reflect(delta):
        result = delta[mirror].copy()
        result[:, 0] *= -1
        return result

    arrays["deltas"][right] = (
        arrays["deltas"][right] + reflect(arrays["deltas"][left])
    ) / 2
    arrays["deltas"][left] = reflect(arrays["deltas"][right])
    for key in ("eye_left", "eye_right"):
        arrays["deltas"][:, arrays[key]] = 0
    # Preserve the already constrained fully closed jawOpen+mouthClose surface.
    # Other jaw combinations receive the same smooth edit as jawOpen itself.
    jaw, close = CONTROLS.index("jawOpen"), CONTROLS.index("mouthClose")
    pair = next(
        i for i, p in enumerate(arrays["corrective_pairs"]) if set(p) == {jaw, close}
    )
    arrays["correctives"][pair] -= arrays["deltas"][jaw] - original[jaw]
    errors = [
        float(
            np.sqrt(
                np.mean(np.sum((landmarks(neutral + delta) - target) ** 2, axis=-1))
            )
        )
        for delta, target in zip(arrays["deltas"], arrays["target_landmarks"])
    ]
    g = metadata["config"]["geometry"]
    if any(errors[CONTROLS.index(name)] > g["landmark_tolerance_m"] for name in names):
        raise ValueError(
            f"Jaw correction still fails original targets: {dict(zip(CONTROLS, errors))}"
        )
    metadata.update(calibrated=False, landmark_rms_m=errors)
    metadata["jaw_correction"] = {
        "method": "screened_linear_differential_coordinates",
        "source_rig_sha256": file_fingerprint(path),
        "settings": settings,
        "maximum_edit_m": {
            name: float(
                np.linalg.norm(
                    arrays["deltas"][CONTROLS.index(name)]
                    - original[CONTROLS.index(name)],
                    axis=-1,
                ).max()
            )
            for name in names
        },
        "targets_unchanged": True,
        "requires_surface_review": True,
        "on_flame_manifold": False,
    }
    # Never leave old calibration diagnostics attached to corrected geometry.
    for key in list(metadata):
        if key.startswith("informativeness"):
            del metadata[key]
    save_bundle(out, arrays, metadata)
    return metadata["jaw_correction"] | {
        "landmark_rms_m": {name: errors[CONTROLS.index(name)] for name in names}
    }
