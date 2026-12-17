import os
import pytest
import numpy as np
import torch
from pathlib import Path
from face.config import load_config


@pytest.mark.flame
def test_actual_flame_matches_official_skinning_reference():
    rig = os.getenv("FACE_TEST_RIG")
    if not rig:
        pytest.skip("Set FACE_TEST_RIG for real-asset reference validation")
    model = Path(os.getenv("FACE_TEST_MODEL", str(Path(rig).parent / "flame2023.pkl")))
    landmarks = model.parent / "landmark_embedding.npy"
    if not model.is_file() or not landmarks.is_file():
        pytest.skip("Supply FACE_TEST_MODEL and its companion landmark embedding")
    # Official FLAME_PyTorch delegates geometry to this exact upstream function.
    lbs = pytest.importorskip("smplx.lbs")
    from face.geometry import Flame, trusted_asset

    flame = Flame(model, landmarks).double()
    generator = torch.Generator().manual_seed(14)
    coefficients = torch.randn(2, 100, generator=generator, dtype=torch.float64) * 0.1
    jaw = torch.tensor([[0.15, 0.02, -0.03], [0, 0, 0]], dtype=torch.float64)
    eyes = torch.tensor(
        [[0.04, -0.02, 0, -0.03, 0.02, 0], [0, 0, 0, 0, 0, 0]], dtype=torch.float64
    )
    pose = torch.cat((torch.zeros(2, 6, dtype=torch.float64), jaw, eyes), -1)
    expected, _ = lbs.lbs(
        coefficients,
        pose,
        flame.neutral[None],
        flame.expression,
        flame.posedirs.T,
        flame.regressor,
        torch.tensor(flame.parents),
        flame.weights,
    )
    actual = flame(coefficients, jaw, eyes)
    assert torch.allclose(actual, expected, atol=2e-8, rtol=1e-6)
    embedding = trusted_asset(landmarks)
    reference_landmarks = lbs.vertices2landmarks(
        expected,
        flame.faces,
        torch.from_numpy(embedding["full_lmk_faces_idx"].astype(np.int64).reshape(-1))[
            None
        ]
        .expand(2, -1)
        .contiguous(),
        torch.from_numpy(embedding["full_lmk_bary_coords"].reshape(-1, 3))
        .double()[None]
        .expand(2, -1, -1)
        .contiguous(),
    )
    assert torch.allclose(
        flame.landmarks(actual), reference_landmarks, atol=2e-8, rtol=1e-6
    )


@pytest.mark.flame
def test_supplied_flame_rig_constraints_and_honest_fit_diagnostics(tmp_path):
    path = os.getenv("FACE_TEST_RIG")
    if not path:
        pytest.skip("No licensed FLAME rig supplied; geometry remains unverified")
    from face.validation import validate_rig

    report = validate_rig(path, load_config())
    # Every check must pass, including relative targets, distinct controls,
    # corrective floors and the lip seal; a failing rig stays a visible failure.
    assert report["passed"], report
    from face.geometry import RigGeometry

    rig = RigGeometry(path)
    with np.load(path, allow_pickle=False) as f:
        target = torch.from_numpy(f["target_landmarks"].copy())
    error = (
        (rig.landmarks(rig.blend(torch.eye(51))) - target)
        .square()
        .sum(-1)
        .mean(-1)
        .sqrt()
    )
    assert np.allclose(
        error.detach().numpy(), rig.metadata["landmark_rms_m"], atol=1e-7
    )
    assert report["checks"]["landmark_targets"] == (not report["unreachable_controls"])
    assert report["passed"] == all(report["checks"].values())
    from face.mesh_io import export_shapes, import_shapes, read_obj, write_obj

    folder = tmp_path / "shapes"
    export_shapes(path, folder)
    destination = tmp_path / "corrected.npz"
    updated = import_shapes(path, folder, destination)
    restored = RigGeometry(destination, require_calibrated=False)
    assert len(updated) == 51 + len(rig.correctives)
    assert not restored.metadata["calibrated"]
    assert torch.allclose(rig.deltas, restored.deltas, atol=1e-8)
    vertices, faces = read_obj(folder / "jawOpen.obj")
    faces[0] = faces[0][::-1]
    write_obj(folder / "jawOpen.obj", vertices, faces)
    with pytest.raises(ValueError, match="Topology/order changed"):
        import_shapes(path, folder, destination)


@pytest.mark.flame
def test_jaw_controls_follow_the_actual_flame_joint_arc():
    path = os.getenv("FACE_TEST_RIG")
    if not path:
        pytest.skip("No licensed FLAME rig supplied; geometry remains unverified")
    from face.config import CONTROLS
    from face.geometry import Flame, RigGeometry

    model = Path(os.getenv("FACE_TEST_MODEL", str(Path(path).parent / "flame2023.pkl")))
    if not model.is_file():
        pytest.skip("Supply FACE_TEST_MODEL for the source FLAME jaw joint")
    rig = RigGeometry(path).double()
    flame = Flame(model, model.parent / "landmark_embedding.npy").double()
    g = rig.metadata["config"]["geometry"]
    eyes = torch.cat((rig.eye_left, rig.eye_right))
    open_ = CONTROLS.index("jawOpen")
    pose = torch.tensor(rig.metadata["jaw_poses"]["jawOpen"], dtype=torch.float64)
    a = torch.zeros(5, 51, dtype=torch.float64)
    a[:, open_] = torch.tensor([0, 0.25, 0.5, 0.75, 1], dtype=torch.float64)
    with torch.no_grad():
        blended = rig.blend(a)
        chin = rig.landmarks(blended)[:, 8, 1] - rig.landmarks(rig.neutral)[8, 1]
        exact = flame(torch.zeros(3, 100).double(), pose[None] * a[[0, 2, 4], open_, None])
    exact[:, eyes] = rig.neutral[eyes]
    # Full travel, and exactness at the arc's 0, 1/2 and 1 interpolation points.
    assert float(-chin[-1]) == pytest.approx(g["jaw_open_m"], abs=1e-6)
    assert torch.allclose(blended[[0, 2, 4]], exact, atol=1e-6)
    # The chin moves monotonically down; no cusp between the exact points.
    assert (chin.diff() < 0).all()
    # Counterexample: the linear chord alone misses the half-open pose.
    chord = rig.neutral + 0.5 * rig.deltas[open_]
    assert float((chord - exact[1]).norm(dim=-1).max()) > 1e-3
    lateral = torch.zeros(2, 51, dtype=torch.float64)
    lateral[0, CONTROLS.index("jawLeft")] = 1
    lateral[1, CONTROLS.index("jawRight")] = 1
    with torch.no_grad():
        shift = rig.landmarks(rig.blend(lateral))[:, 8, 0] - rig.landmarks(rig.neutral)[8, 0]
    assert shift.tolist() == pytest.approx(
        [g["jaw_lateral_m"], -g["jaw_lateral_m"]], abs=1e-4
    )
