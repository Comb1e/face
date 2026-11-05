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
    # The bounded on-manifold solve may explicitly report unreachable targets.
    # Such a rig must continue to FAIL acceptance until corrected, never silently pass.
    for name, passed in report["checks"].items():
        if name != "landmark_targets":
            assert passed, report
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
    assert len(updated) == 63 and not restored.metadata["calibrated"]
    assert torch.allclose(rig.deltas, restored.deltas, atol=1e-8)
    vertices, faces = read_obj(folder / "jawOpen.obj")
    faces[0] = faces[0][::-1]
    write_obj(folder / "jawOpen.obj", vertices, faces)
    with pytest.raises(ValueError, match="Topology/order changed"):
        import_shapes(path, folder, destination)
