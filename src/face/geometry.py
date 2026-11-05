"""FLAME asset preparation and differentiable rig runtime, in metres.

LBS/landmark equations follow soubhiksanyal/FLAME_PyTorch.
Model files and derived rigs retain their original asset license.
"""

from __future__ import annotations
from pathlib import Path
import json
import math
import pickle
import numpy as np
import torch
from torch import nn
from scipy.optimize import lsq_linear, least_squares
from scipy.spatial import cKDTree
from .config import CONTROLS, GAZE, PATCHES, file_fingerprint

RIG_VERSION = 1


class _StoredChumpyArray:
    """Read only the ndarray in legacy chumpy.ch.Ch parameter containers.

    FLAME 2023 stores shapedirs this way. This is not a Chumpy evaluator and
    deliberately rejects expression graphs instead of approximating their values.
    """

    def __setstate__(self, state):
        if not isinstance(state, dict) or not isinstance(state.get("x"), np.ndarray):
            raise ValueError(
                "Unsupported Chumpy graph; supply an array-converted FLAME model"
            )
        self.r = state["x"]


class _FlameUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module == "chumpy.ch" and name == "Ch":
            return _StoredChumpyArray
        return super().find_class(module, name)


def file_hash(path):
    return file_fingerprint(path)


def trusted_asset(path):
    """Only call on user-supplied, trusted FLAME files; pickle executes code."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing FLAME asset: {path}. Supply the licensed FLAME 2023 research model, landmark embeddings and masks."
        )
    if path.suffix == ".json":
        return json.loads(path.read_text())
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as f:
            return dict(f)
    if path.suffix == ".npy":
        result = np.load(path, allow_pickle=True, encoding="latin1")
        if result.shape != () or not isinstance(result.item(), dict):
            raise ValueError("Expected a trusted FLAME landmark dictionary in .npy")
        return result.item()
    with path.open("rb") as f:
        return _FlameUnpickler(f, encoding="latin1").load()


def array(x):
    if hasattr(x, "toarray"):
        x = x.toarray()
    if hasattr(x, "r"):
        x = x.r
    return np.asarray(x)


def rodrigues(v):
    # matrix_exp is differentiable at zero, unlike normalized axis-angle shortcuts.
    x, y, z = v.unbind(-1)
    o = torch.zeros_like(x)
    skew = torch.stack((o, -z, y, z, o, -x, -y, x, o), -1).reshape(*v.shape[:-1], 3, 3)
    return torch.matrix_exp(skew)


def embeddings(data, faces):
    def find(names):
        for name in names:
            if name in data:
                return array(data[name])
        return None

    ids = find(("full_lmk_faces_idx", "lmk_face_idx", "static_lmk_faces_idx"))
    bary = find(("full_lmk_bary_coords", "lmk_b_coords", "static_lmk_bary_coords"))
    if ids is None or bary is None:
        raise ValueError(
            "Landmark embedding must contain face indices and barycentric coordinates"
        )
    ids, bary = np.asarray(ids).reshape(-1), np.asarray(bary).reshape(-1, 3)
    if len(ids) == 51 and "dynamic_lmk_faces_idx" in data:
        ids = np.concatenate((array(data["dynamic_lmk_faces_idx"])[0].ravel(), ids))
        bary = np.concatenate(
            (array(data["dynamic_lmk_bary_coords"])[0].reshape(-1, 3), bary)
        )
    if len(ids) != 68 or (ids < 0).any() or (ids >= len(faces)).any():
        raise ValueError("Exactly 68 fixed-head FLAME landmarks are required")
    if not np.allclose(bary.sum(-1), 1, atol=1e-5):
        raise ValueError("Invalid landmark barycentrics")
    return faces[ids.astype(int)], bary.astype(np.float32)


class Flame(nn.Module):
    def __init__(self, model_path, landmark_path):
        super().__init__()
        data = trusted_asset(model_path)
        v = array(data["v_template"]).astype(np.float32)
        if v.shape != (5023, 3):
            raise ValueError(
                f"Expected FLAME 2023 topology [5023,3], received {v.shape}"
            )
        shapedirs = array(data["shapedirs"]).astype(np.float32)
        if shapedirs.shape[2] < 400:
            raise ValueError("Expected 300 identity + 100 expression components")
        faces = array(data["f"]).astype(np.int64)
        triangles, bary = embeddings(trusted_asset(landmark_path), faces)
        self.register_buffer("neutral", torch.from_numpy(v))
        self.register_buffer("expression", torch.from_numpy(shapedirs[:, :, 300:400]))
        self.register_buffer(
            "posedirs",
            torch.from_numpy(
                array(data["posedirs"]).astype(np.float32).reshape(5023 * 3, -1)
            ),
        )
        self.register_buffer(
            "regressor", torch.from_numpy(array(data["J_regressor"]).astype(np.float32))
        )
        self.register_buffer(
            "weights", torch.from_numpy(array(data["weights"]).astype(np.float32))
        )
        self.register_buffer("faces", torch.from_numpy(faces))
        self.register_buffer("lmk_triangles", torch.from_numpy(triangles))
        self.register_buffer("lmk_bary", torch.from_numpy(bary))
        parents = array(data["kintree_table"])[0].astype(np.int64)
        self.parents = [-1] + [int(x) for x in parents[1:]]

    def landmarks(self, v):
        return (v[..., self.lmk_triangles, :] * self.lmk_bary[..., None]).sum(-2)

    def forward(self, expression, jaw=None, eyes=None):
        batch = len(expression)
        v = self.neutral + torch.einsum("vce,be->bvc", self.expression, expression)
        joints = torch.einsum("jv,bvc->bjc", self.regressor, v)
        zero = torch.zeros(batch, 3, device=v.device, dtype=v.dtype)
        jaw = zero if jaw is None else jaw
        eyes = (
            torch.zeros(batch, 6, device=v.device, dtype=v.dtype)
            if eyes is None
            else eyes
        )
        pose = torch.cat((zero, zero, jaw, eyes), -1).reshape(batch, 5, 3)
        rotation = rodrigues(pose)
        feature = (rotation[:, 1:] - torch.eye(3, device=v.device)).reshape(batch, -1)
        posed = v + (feature @ self.posedirs.T).reshape(batch, -1, 3)
        transforms = []
        for j, parent in enumerate(self.parents):
            relative = joints[:, j] if parent < 0 else joints[:, j] - joints[:, parent]
            top = torch.cat((rotation[:, j], relative[:, :, None]), -1)
            bottom = top.new_zeros(batch, 1, 4)
            bottom[:, :, 3] = 1
            local = torch.cat((top, bottom), 1)
            transforms.append(local if parent < 0 else transforms[parent] @ local)
        transforms = torch.stack(transforms, 1)
        rest = torch.cat((joints, torch.zeros_like(joints[..., :1])), -1)[..., None]
        correction = torch.zeros_like(transforms)
        correction[:, :, :, -1:] = transforms @ rest
        transforms = transforms - correction
        blend = torch.einsum("vj,bjkl->bvkl", self.weights, transforms)
        homogeneous = torch.cat((posed, torch.ones_like(posed[..., :1])), -1)
        return (blend @ homogeneous[..., None])[..., :3, 0]


def patch_assignment(v, lmk, masks):
    # Subject-left is +X in the FLAME canonical frame; masks validate eyeball sides.
    anchors = np.stack(
        (
            (lmk[24] + [0, 0.025, 0]),
            (lmk[19] + [0, 0.025, 0]),
            lmk[24],
            lmk[19],
            lmk[42:48].mean(0),
            lmk[36:42].mean(0),
            (lmk[54] + lmk[45]) / 2,
            (lmk[48] + lmk[36]) / 2,
            lmk[30],
            (lmk[35] + lmk[54]) / 2,
            (lmk[31] + lmk[48]) / 2,
            lmk[51],
            lmk[57],
            lmk[54],
            lmk[48],
            lmk[8],
        )
    )
    ids = cKDTree(anchors).query(v)[1].astype(np.int64)
    if "face" not in masks:
        raise ValueError("FLAME masks must contain a face region")
    skin = np.zeros(len(v), bool)
    skin[array(masks["face"]).astype(int)] = True
    ids[~skin] = -1
    for key in ("left_eyeball", "right_eyeball"):
        if key not in masks:
            raise ValueError(f"FLAME masks missing {key}")
        ids[array(masks[key]).astype(int)] = -1
    if set(ids[ids >= 0]) != set(range(16)):
        raise ValueError("Patch assignment left an empty facial region")
    return ids


def landmark_targets(name, lmk, cfg):
    if name in cfg.get("landmark_overrides", {}):
        override = np.asarray(cfg["landmark_overrides"][name], dtype=lmk.dtype)
        if override.shape != (68, 3) or not np.isfinite(override).all():
            raise ValueError(
                f"Landmark override for {name} must be a finite [68,3] displacement array in metres"
            )
        return override
    d = np.zeros_like(lmk)
    left = name.endswith("Left")
    right = name.endswith("Right")
    brow = (
        list(range(22, 27))
        if left
        else list(range(17, 22))
        if right
        else list(range(17, 27))
    )
    corner = 54 if left else 48
    sign = 1 if left else -1
    eye = list(range(42, 48)) if left else list(range(36, 42))
    if name.startswith("browDown"):
        d[brow, 1] = -0.008
    elif name == "browInnerUp":
        d[[20, 21, 22, 23], 1] = cfg["brow_raise_m"]
    elif name.startswith("browOuterUp"):
        d[brow[-3:] if left else brow[:3], 1] = cfg["brow_raise_m"]
    elif name.startswith(("eyeBlink", "eyeWide", "eyeSquint")):
        scale = (
            1
            if name.startswith("eyeBlink")
            else -0.7
            if name.startswith("eyeWide")
            else 0.5
        )
        d[eye[1:3], 1] = -0.004 * scale
        d[eye[4:6], 1] = 0.004 * scale
    elif name.startswith("mouthSmile"):
        d[corner, 1] = cfg["smile_m"]
        d[corner, 0] = sign * 0.004
    elif name.startswith("mouthDimple"):
        d[corner, 0] = sign * 0.007
    elif name.startswith("mouthFrown"):
        d[corner, 1] = -0.008
    elif name.startswith("mouthStretch"):
        d[corner, 0] = sign * 0.012
    elif name.startswith("mouthPress"):
        d[corner, 1] = 0.002
        d[corner, 2] = -0.003
    elif name == "jawOpen":
        d[6:11, 1] = -cfg["jaw_open_m"]
        d[55:60, 1] = -0.012
        d[65:68, 1] = -0.010
    elif name in ("jawLeft", "jawRight"):
        d[5:12, 0] = 0.010 if left else -0.010
        d[55:60, 0] = d[8, 0]
    elif name == "jawForward":
        d[5:12, 2] = 0.012
        d[55:60, 2] = 0.008
    elif name == "mouthClose":
        d[50:53, 1] = -0.004
        d[56:59, 1] = 0.006
        # Meet at the actual neutral lip seam, including initially overlapping
        # FLAME inner landmarks, rather than moving the two lips through each other.
        for upper, lower in zip((61, 62, 63), (67, 66, 65)):
            midpoint = (lmk[upper, 1] + lmk[lower, 1]) / 2
            d[upper, 1] = midpoint + cfg["lip_clearance_m"] / 2 - lmk[upper, 1]
            d[lower, 1] = midpoint - cfg["lip_clearance_m"] / 2 - lmk[lower, 1]
    elif name in ("mouthPucker", "mouthFunnel"):
        d[48:68, 0] = -lmk[48:68, 0] * 0.35
        d[48:68, 2] = 0.015 if name == "mouthPucker" else 0.008
    elif name in ("mouthLeft", "mouthRight"):
        d[48:68, 0] = 0.008 if left else -0.008
    elif name.startswith("mouthLowerDown"):
        d[[55, 56, 65] if left else [58, 59, 67], 1] = -0.008
    elif name.startswith("mouthUpperUp"):
        d[[52, 53, 63] if left else [49, 50, 61], 1] = 0.008
    elif name == "mouthRollLower":
        d[55:60, 2] = -0.004
    elif name == "mouthRollUpper":
        d[49:54, 2] = -0.004
    elif name == "mouthShrugLower":
        d[55:60, 1] = 0.006
    elif name == "mouthShrugUpper":
        d[49:54, 1] = -0.004
    elif name.startswith("noseSneer"):
        d[[34, 35] if left else [31, 32], 1] = 0.006
    return d


def save_bundle(path, arrays, metadata):
    payload = {
        k: (v.detach().cpu().numpy() if torch.is_tensor(v) else v)
        for k, v in arrays.items()
    }
    payload = {
        k: v.astype(np.float32)
        if isinstance(v, np.ndarray) and v.dtype == np.float64
        else v
        for k, v in payload.items()
    }
    payload["metadata"] = np.array(json.dumps(metadata, sort_keys=True))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **payload)


def prepare_rig(model_path, landmark_path, masks_path, out, config):
    # SciPy's finite differences require double precision for submillimetre fits.
    flame = Flame(model_path, landmark_path).double()
    masks = trusted_asset(masks_path)
    neutral = flame(torch.zeros(1, 100, dtype=torch.float64))[0].detach().numpy()
    lmk = flame.landmarks(torch.tensor(neutral)).numpy()
    patches = patch_assignment(neutral, lmk, masks)
    g = config["geometry"]
    ridge = g["ridge"]
    bound = g["expression_bound"]
    basis = (
        (flame.expression[flame.lmk_triangles] * flame.lmk_bary[:, :, None, None])
        .sum(1)
        .numpy()
        .reshape(-1, 100)
    )
    deltas = []
    errors = []
    params = []
    jaw_modes = []
    jaw_poses = []
    for name in CONTROLS:
        target = landmark_targets(name, lmk, g)
        design = basis.copy()
        rhs = target.ravel().copy()
        if name == "mouthClose":
            weight = np.ones((68, 3))
            weight[[61, 62, 63, 65, 66, 67], 1] = g["lip_constraint_weight"]
            design *= weight.reshape(-1, 1)
            rhs *= weight.ravel()
        region = None
        if name == "cheekPuff" or name.startswith("cheekSquint"):
            indices = np.flatnonzero(
                np.isin(
                    patches,
                    [6, 7]
                    if name == "cheekPuff"
                    else [6]
                    if name.endswith("Left")
                    else [7],
                )
            )
            region = indices[:: max(1, len(indices) // 24)]
            delta = np.zeros((len(region), 3))
            delta[:, 2] = (
                g["cheek_puff_m"]
                if name == "cheekPuff"
                else g["cheek_squint_forward_m"]
            )
            if name != "cheekPuff":
                delta[:, 1] = g["cheek_squint_lift_m"]
            design = np.concatenate(
                (design, flame.expression[region].numpy().reshape(-1, 100))
            )
            rhs = np.concatenate((rhs, delta.ravel()))
        if name in [CONTROLS[i] for i in GAZE]:
            coefficients = np.zeros(100)
            jaw = np.zeros(3)
        else:
            coefficients = lsq_linear(
                np.concatenate((design, np.eye(100) * math.sqrt(ridge))),
                np.concatenate((rhs, np.zeros(100))),
                bounds=(-bound, bound),
                tol=1e-6,
            ).x
            jaw = np.zeros(3)
        pred = (basis @ coefficients).reshape(68, 3)
        error = float(np.sqrt(np.mean(np.sum((pred - target) ** 2, -1))))
        jaw_mode = False
        if name.startswith("jaw") and error > g["landmark_tolerance_m"]:

            def residual(x):
                with torch.no_grad():
                    v = flame(
                        torch.tensor(x[:100], dtype=torch.float64)[None],
                        torch.tensor(x[100:], dtype=torch.float64)[None],
                    )
                    value = (flame.landmarks(v)[0].numpy() - lmk - target).ravel()
                return np.concatenate((value, math.sqrt(ridge) * x[:100]))

            x = least_squares(
                residual,
                np.r_[coefficients, 0.1, 0, 0],
                bounds=(
                    np.r_[
                        np.full(100, -bound),
                        0,
                        -g["jaw_lateral_max"],
                        -g["jaw_lateral_max"],
                    ],
                    np.r_[
                        np.full(100, bound),
                        g["jaw_rotation_max"],
                        g["jaw_lateral_max"],
                        g["jaw_lateral_max"],
                    ],
                ),
                max_nfev=100,
            ).x
            coefficients = x[:100]
            jaw = x[100:]
            jaw_mode = True
        with torch.no_grad():
            v = flame(
                torch.tensor(coefficients, dtype=torch.float64)[None],
                torch.tensor(jaw, dtype=torch.float64)[None],
            )[0]
        delta = v.numpy() - neutral
        if name in [CONTROLS[i] for i in GAZE]:
            delta[:] = 0
        # Eyeball vertices are driven by joints exclusively.
        for key in ("left_eyeball", "right_eyeball"):
            delta[array(masks[key]).astype(int)] = 0
        errors.append(
            float(
                np.sqrt(
                    np.mean(
                        np.sum(
                            (
                                flame.landmarks(torch.tensor(neutral + delta)).numpy()
                                - lmk
                                - target
                            )
                            ** 2,
                            -1,
                        )
                    )
                )
            )
        )
        deltas.append(delta)
        params.append(coefficients)
        jaw_modes.append(jaw_mode)
        jaw_poses.append(jaw)
    deltas = np.stack(deltas)
    # Symmetrize pairs using nearest reflected FLAME topology correspondences.
    reflected = neutral.copy()
    reflected[:, 0] *= -1
    distance, mirror = cKDTree(neutral).query(reflected)
    for i, name in enumerate(CONTROLS):
        if name.endswith("Left") and name[:-4] + "Right" in CONTROLS:
            j = CONTROLS.index(name[:-4] + "Right")
            d = deltas[i, mirror].copy()
            d[:, 0] *= -1
            avg = (deltas[j] + d) / 2
            deltas[j] = avg
            d = avg[mirror].copy()
            d[:, 0] *= -1
            deltas[i] = d
    for key in ("left_eyeball", "right_eyeball"):
        deltas[:, array(masks[key]).astype(int)] = 0
    # Report errors from the final mirrored shapes, not the earlier solver outputs.
    errors = [
        float(
            np.sqrt(
                np.mean(
                    np.sum(
                        (
                            flame.landmarks(torch.tensor(neutral + deltas[i])).numpy()
                            - lmk
                            - landmark_targets(name, lmk, g)
                        )
                        ** 2,
                        -1,
                    )
                )
            )
        )
        for i, name in enumerate(CONTROLS)
    ]
    pairs = np.array(g["corrective_pairs"], dtype=np.int64)
    corrections = []
    for i, j in pairs:
        # On-manifold combined expression captures nonlinear jaw/LBS interactions.
        exp = np.clip(params[i] + params[j], -bound, bound)
        jaw = torch.tensor(
            np.clip(
                jaw_poses[i] + jaw_poses[j],
                -g["jaw_rotation_max"],
                g["jaw_rotation_max"],
            ),
            dtype=torch.float64,
        )[None]
        if 26 in (i, j):
            # Refit the combination at its baked jaw pose, with explicit seam
            # constraints. The residual remains a topology-preserving corrective.
            with torch.no_grad():
                current = flame(torch.tensor(exp)[None], jaw)[0]
                target_lm = flame.landmarks(current).numpy()
                zero_lm = flame.landmarks(
                    flame(torch.zeros(1, 100, dtype=torch.float64), jaw)
                )[0].numpy()
                jaw_basis = []
                for chunk in torch.eye(100, dtype=torch.float64).split(20):
                    points = (
                        flame.landmarks(flame(chunk, jaw.expand(len(chunk), -1)))
                        .detach()
                        .numpy()
                    )
                    jaw_basis.append(points - zero_lm)
                jaw_basis = np.concatenate(jaw_basis).reshape(100, -1).T
            for upper, lower in zip((61, 62, 63), (67, 66, 65)):
                midpoint = (target_lm[upper, 1] + target_lm[lower, 1]) / 2
                target_lm[upper, 1] = midpoint + g["lip_clearance_m"] / 2
                target_lm[lower, 1] = midpoint - g["lip_clearance_m"] / 2
            weights = np.ones((68, 3))
            weights[[61, 62, 63, 65, 66, 67], 1] = g["lip_constraint_weight"]
            exp = lsq_linear(
                np.concatenate(
                    (jaw_basis * weights.reshape(-1, 1), np.eye(100) * math.sqrt(ridge))
                ),
                np.concatenate(
                    (
                        (target_lm - zero_lm).ravel() * weights.ravel(),
                        math.sqrt(ridge) * exp,
                    )
                ),
                bounds=(-bound, bound),
                tol=1e-8,
            ).x
        with torch.no_grad():
            combined = flame(torch.tensor(exp, dtype=torch.float64)[None], jaw)[
                0
            ].numpy()
        correction = combined - neutral - deltas[i] - deltas[j]
        for key in ("left_eyeball", "right_eyeball"):
            correction[array(masks[key]).astype(int)] = 0
        corrections.append(correction)
    f = flame.faces.numpy()
    edges = np.unique(
        np.sort(np.concatenate((f[:, :2], f[:, 1:], f[:, [0, 2]])), axis=1), axis=0
    )
    arrays = dict(
        neutral=neutral,
        faces=f,
        deltas=deltas,
        correctives=np.stack(corrections),
        corrective_pairs=pairs,
        patch_ids=patches,
        edges=edges,
        lmk_triangles=flame.lmk_triangles.numpy(),
        lmk_bary=flame.lmk_bary.numpy(),
        eye_left=array(masks["left_eyeball"]).astype(np.int64),
        eye_right=array(masks["right_eyeball"]).astype(np.int64),
        eye_centers=flame.regressor.numpy() @ neutral,
        pca_basis=np.zeros((32, 5023 * 3), np.float32),
        pca_center=np.zeros(5023 * 3, np.float32),
        feature_mean=np.zeros(48, np.float32),
        feature_std=np.ones(48, np.float32),
        target_landmarks=np.stack(
            [lmk + landmark_targets(n, lmk, g) for n in CONTROLS]
        ),
    )
    metadata = {
        "version": RIG_VERSION,
        "controls": CONTROLS,
        "patches": PATCHES,
        "calibrated": False,
        "units": "metres",
        "config": config,
        "asset_hashes": {
            k: file_hash(v)
            for k, v in [
                ("model", model_path),
                ("landmarks", landmark_path),
                ("masks", masks_path),
            ]
        },
        "landmark_rms_m": errors,
        "jaw_baked": jaw_modes,
        "jaw_poses": np.asarray(jaw_poses).tolist(),
        "mirror_max_distance_m": float(distance.max()),
    }
    save_bundle(out, arrays, metadata)
    return metadata


class RigGeometry(nn.Module):
    def __init__(self, path, *, require_calibrated=True):
        super().__init__()
        with np.load(path, allow_pickle=False) as f:
            self.metadata = json.loads(str(f["metadata"]))
            if (
                self.metadata["version"] != RIG_VERSION
                or tuple(self.metadata["controls"]) != CONTROLS
            ):
                raise ValueError("Rig version/control convention mismatch")
            if require_calibrated and not self.metadata["calibrated"]:
                raise ValueError("Rig requires calibration: face calibrate --rig ...")
            for name in f.files:
                if name != "metadata" and name != "target_landmarks":
                    self.register_buffer(name, torch.from_numpy(f[name].copy()))
        if (
            self.neutral.shape != (5023, 3)
            or self.deltas.shape != (51, 5023, 3)
            or self.correctives.shape != (12, 5023, 3)
        ):
            raise ValueError("Invalid rig tensor dimensions")
        if any(
            not torch.isfinite(x).all()
            for x in (
                self.neutral,
                self.deltas,
                self.correctives,
                self.pca_basis,
                self.feature_mean,
                self.feature_std,
            )
        ):
            raise ValueError("Rig contains non-finite geometry or normalization")
        if (self.feature_std <= 0).any():
            raise ValueError("Rig normalization standard deviations must be positive")
        if (self.deltas[list(GAZE)] != 0).any():
            raise ValueError(
                "Gaze controls must use eye joints, with zero expression deltas"
            )
        eye_ids = torch.cat((self.eye_left, self.eye_right))
        if (self.deltas[:, eye_ids] != 0).any() or (
            self.correctives[:, eye_ids] != 0
        ).any():
            raise ValueError(
                "Expression and corrective shapes must leave rigid eyeballs unchanged"
            )
        first = self.patch_ids[self.edges[:, 0]]
        second = self.patch_ids[self.edges[:, 1]]
        if any(not ((first == i) & (second == i)).any() for i in range(16)):
            raise ValueError("Every strain patch requires at least one internal edge")
        self.rig_hash = file_hash(path)

    def blend(self, a):
        v = self.neutral + torch.einsum("bi,ivc->bvc", a, self.deltas)
        weights = a[:, self.corrective_pairs[:, 0]] * a[:, self.corrective_pairs[:, 1]]
        v = v + torch.einsum("bi,ivc->bvc", weights, self.correctives)
        angle = math.radians(self.metadata["config"]["plant"]["gaze_degrees"])
        out = v.clone()
        for side, ids, center in (
            (0, self.eye_left, self.eye_centers[3]),
            (1, self.eye_right, self.eye_centers[4]),
        ):
            pitch = (a[:, 10 + side] - a[:, 16 + side]) * angle
            yaw = (a[:, 14 + side] - a[:, 12 + side]) * angle * (1 if side == 0 else -1)
            rot = rodrigues(torch.stack((pitch, yaw, torch.zeros_like(pitch)), -1))
            out[:, ids] = (rot[:, None] @ (v[:, ids] - center)[..., None])[
                ..., 0
            ] + center
        return out

    def raw_strain(self, v):
        lengths = (
            (v[:, self.edges[:, 0]] - v[:, self.edges[:, 1]])
            .norm(dim=-1)
            .clamp_min(1e-8)
        )
        rest = (
            (self.neutral[self.edges[:, 0]] - self.neutral[self.edges[:, 1]])
            .norm(dim=-1)
            .clamp_min(1e-8)
        )
        log = (lengths / rest).log()
        first = self.patch_ids[self.edges[:, 0]]
        second = self.patch_ids[self.edges[:, 1]]
        return torch.stack(
            [log[:, (first == i) & (second == i)].mean(-1) for i in range(16)], -1
        )

    def features(self, v):
        pca = ((v - self.neutral).flatten(1) - self.pca_center) @ self.pca_basis.T
        strain = self.raw_strain(v)
        normalized = (
            torch.cat((pca, strain), -1) - self.feature_mean
        ) / self.feature_std
        return normalized[:, :32], normalized[:, 32:]

    def landmarks(self, v):
        return (v[..., self.lmk_triangles, :] * self.lmk_bary[..., None]).sum(-2)


def calibrate_rig(path, config, frames=None):
    from .dynamics import ActuationPlant

    torch.manual_seed(config["training"]["seed"])
    rig = RigGeometry(path, require_calibrated=False)
    rig.metadata["calibrated"] = False
    plant = ActuationPlant(config, rig)
    state = plant.reset()
    samples = []
    strains = []
    controls = []
    for t in range(frames or config["geometry"]["calibration_frames"]):
        if t % 18 == 0:
            command = torch.rand(1, 51) * torch.bernoulli(torch.full((1, 51), 0.2))
        with torch.no_grad():
            state, obs = plant.step(command, state, observation_noise=False)
        samples.append((obs.vertices[0] - rig.neutral).flatten())
        strains.append(rig.raw_strain(obs.vertices)[0])
        controls.append(obs.clean_controls[0])
    x = torch.stack(samples)
    center = x.mean(0)
    if len(x) < 33:
        raise ValueError("Calibration needs at least 33 frames")
    _, _, basis = torch.pca_lowrank(x - center, q=32, center=False, niter=3)
    features = torch.cat(((x - center) @ basis, torch.stack(strains)), -1)
    mean = features.mean(0)
    std = features.std(0).clamp_min(1e-6)
    with np.load(path, allow_pickle=False) as f:
        arrays = {k: f[k].copy() for k in f.files if k != "metadata"}
    metadata = rig.metadata
    metadata["config"]["plant"] = config["plant"].copy()
    metadata["calibrated"] = True
    a = torch.stack(controls)
    train = len(a) * 3 // 4
    design = torch.cat((a, torch.ones(len(a), 1)), 1)
    coefficients = torch.linalg.lstsq(design[:train], features[:train]).solution
    residual = (features[train:] - design[train:] @ coefficients).square().sum(0)
    total = (
        (features[train:] - features[:train].mean(0)).square().sum(0).clamp_min(1e-12)
    )
    # Uniform multi-output R² gives every PCA/strain field equal weight. Pooling
    # squared errors mixes metres with dimensionless strain and is unit-dependent.
    metadata["informativeness_r2"] = float((1 - residual / total).mean())
    metadata["informativeness_r2_per_feature"] = (1 - residual / total).tolist()
    metadata["informativeness_variance_weighted_r2"] = float(
        1 - residual.sum() / total.sum()
    )
    metadata["informativeness_reduction"] = (
        "uniform_mean_per_feature; held-out final quarter"
    )
    arrays.update(
        pca_basis=basis.T.numpy(),
        pca_center=center.numpy(),
        feature_mean=mean.numpy(),
        feature_std=std.numpy(),
    )
    save_bundle(path, arrays, metadata)
    return metadata
