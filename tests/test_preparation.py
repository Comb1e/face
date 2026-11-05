import csv
import io
import os

import numpy as np
import pytest
from scipy.optimize import lsq_linear, minimize
import torch

from face.config import CONTROLS
from face.data import EpisodeDataset
from face.preparation import (
    grouped_splits,
    mmhead_groups,
    prepare_data,
    resample,
    settings_from_file,
    timecode_seconds,
)
from face.retarget import bounded_fit, coefficients


def test_capture_mapping_resampling_gaps_and_missing_supervision(tmp_path):
    source = tmp_path / "raw"
    data = source / "Express4D" / "data"
    data.mkdir(parents=True)
    texts = data.parent / "texts"
    texts.mkdir()
    (data.parent / "train.txt").write_text("take\n")
    (data.parent / "test.txt").write_text("")
    names = [n[0].upper() + n[1:] for n in reversed(CONTROLS)] + [
        "TongueOut",
        "HeadYaw",
    ]
    stream = io.StringIO()
    writer = csv.writer(stream)
    writer.writerow(["Timecode", "BlendshapeCount", *names])
    for i, code in enumerate(
        ("00:00:59:58.000", "00:00:59:59.000", "00:01:00:01.000", "00:01:00:02.000")
    ):
        writer.writerow([code, 53, *([0.1 + i * 0.1] * 50), 0.9, 1, -0.5])
    (data / "take.csv").write_text(stream.getvalue())
    (texts / "take.txt").write_text("A restrained smile#A/DET smile/NOUN\n")
    output = tmp_path / "prepared"
    report = prepare_data(source, output, progress=lambda _: None)
    assert report["validation"]["episodes"] == 1
    episode = EpisodeDataset(output / "episodes.jsonl", split=None)[0]
    assert episode.arrays["realized"].shape == (5, 51)
    assert episode.arrays["realized"][0, 0] == pytest.approx(0.9)
    assert episode.arrays["valid"].tolist() == [True, True, False, True, True]
    assert episode.text == [{"time": 0.0, "text": "A restrained smile"}]
    assert not episode.self_reports and "commands" not in episode.arrays
    assert np.allclose(episode.arrays["realized"], episode.arrays["display_targets"])
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        prepare_data(source, output)
    settings = settings_from_file()
    assert timecode_seconds("00:01:00:00.000", 60) - timecode_seconds(
        "00:00:59:59.000", 60
    ) == pytest.approx(1 / 60)
    with pytest.raises(ValueError, match="strictly increasing"):
        resample([0, 0], np.zeros((2, 51)), settings)
    t, x, valid = resample(
        [0, 1 / 60, 2 / 60], np.array([[0.0], [np.nan], [1.0]]), settings
    )
    assert np.isfinite(x).all() and valid.tolist() == [True, False, True]
    # Downstream masks must not claim that an invalid source sample was tracked.
    assert len(t) == 3
    t, _, valid = resample([0, 0.04, 0.08], np.zeros((3, 1)), settings, nominal_hz=25)
    assert len(t) == 6 and t[-1] > 0.08 and not valid[-1]


def test_group_splits_are_order_independent_and_preserve_heldout_captions():
    settings = settings_from_file()
    rows = [
        dict(
            id="a",
            dataset="Express4D",
            source_motion_id="take-a",
            scenario_family="same",
            original_split="train",
        ),
        dict(
            id="b",
            dataset="Express4D",
            source_motion_id="take-b",
            scenario_family="same",
            original_split="test",
        ),
        dict(
            id="c", dataset="MMHead", source_motion_id="take-c", participant_id="actor"
        ),
        dict(
            id="d", dataset="MMHead", source_motion_id="take-d", participant_id="actor"
        ),
    ]
    reversed_rows = [dict(r) for r in reversed(rows)]
    grouped_splits(rows, settings)
    grouped_splits(reversed_rows, settings)
    assert rows[0]["split"] == rows[1]["split"] == "test"
    assert rows[2]["split"] == rows[3]["split"]
    assert {r["id"]: r["split"] for r in rows} == {
        r["id"]: r["split"] for r in reversed_rows
    }
    assert (
        mmhead_groups("CELEBVHQ_9FnO3igOkOk_1")["source_motion_id"]
        == mmhead_groups("CELEBVTEXT_9FnO3igOkOk_4_0")["source_motion_id"]
    )
    assert mmhead_groups("RAVDESS_sing_calm_17_6")["participant_id"].endswith(":17")
    assert mmhead_groups("MULTIFACE_2183941--E012_Jaw_Open_Huge_Smile")[
        "participant_id"
    ].endswith(":2183941")


def test_bounded_inverse_solver_against_independent_optimizers():
    torch.manual_seed(52)
    # Convex case, with an out-of-range target to exercise both active bounds.
    basis = torch.randn(4, 30, dtype=torch.float64)
    target = torch.randn(3, 30, dtype=torch.float64)
    target[0] = -basis[0] + basis[1] * 2
    gram, rhs = basis @ basis.T, target @ basis.T
    pairs = torch.empty(0, 2, dtype=torch.long)
    result = bounded_fit(
        gram, rhs, pairs, ridge=1e-8, linear_iterations=256, nonlinear_iterations=0
    )
    for a, y in zip(result, target):
        expected = lsq_linear(
            np.concatenate((basis.T.numpy(), np.eye(4) * 1e-4)),
            np.r_[y.numpy(), np.zeros(4)],
            bounds=(0, 1),
            tol=1e-12,
        ).x
        assert np.allclose(a.numpy(), expected, atol=2e-5)
    # Polynomial corrective case: compare objective to an independent SciPy solve.
    pairs = torch.tensor([[0, 1], [1, 2]])
    basis = torch.randn(6, 40, dtype=torch.float64)
    truth = torch.tensor([[0.23, 0.56, 0.78, 0.15]], dtype=torch.float64)
    target = coefficients(truth, pairs) @ basis
    gram, rhs = basis @ basis.T, target @ basis.T
    result = bounded_fit(
        gram, rhs, pairs, ridge=1e-8, linear_iterations=256, nonlinear_iterations=8
    )

    def objective(x):
        c = np.r_[x, x[0] * x[1], x[1] * x[2]]
        return np.square(c @ basis.numpy() - target.numpy()[0]).sum()

    reference = minimize(
        objective,
        np.full(4, 0.5),
        bounds=[(0, 1)] * 4,
        method="L-BFGS-B",
        options={"ftol": 1e-14, "gtol": 1e-10},
    )
    assert objective(result.numpy()[0]) <= reference.fun + 1e-8
    assert np.allclose(result.numpy(), truth.numpy(), atol=2e-5)


@pytest.mark.flame
def test_actual_source_retarget_metrics_match_direct_vertices():
    model = os.getenv("FACE_TEST_SOURCE_FLAME")
    rig = os.getenv("FACE_TEST_RIG")
    if not model or not rig:
        pytest.skip(
            "Supply FACE_TEST_SOURCE_FLAME and FACE_TEST_RIG for real retargeting"
        )
    from pathlib import Path
    from face.retarget import FlameRetargeter
    from face.data import features_from_episode
    from face.types import Episode

    retarget = FlameRetargeter(
        model,
        Path(rig).parent / "landmark_embedding.npy",
        rig,
        settings_from_file(),
        "cpu",
    )
    parameters = np.zeros((3, 53), dtype=np.float32)
    parameters[1, :3] = [0.2, -0.1, 0.3]
    parameters[2, 50:] = [0.05, 0.01, -0.01]
    controls, lm_error, surface_error = retarget.fit(parameters)
    with torch.no_grad():
        e = torch.zeros(3, 100)
        e[:, :50] = torch.from_numpy(parameters[:, :50])
        target = (
            retarget.source(e, torch.from_numpy(parameters[:, 50:]))
            - retarget.source.neutral
        )
        actual = retarget.rig.blend(torch.from_numpy(controls)) - retarget.rig.neutral
        direct_lm = (
            (retarget.rig.landmarks(actual) - retarget.source.landmarks(target))
            .square()
            .sum(-1)
            .mean(-1)
            .sqrt()
        )
        direct_surface = (
            (actual[:, retarget.face] - target[:, retarget.face])
            .square()
            .sum(-1)
            .mean(-1)
            .sqrt()
        )
    assert np.allclose(lm_error, direct_lm.numpy(), atol=2e-7)
    assert np.allclose(surface_error, direct_surface.numpy(), atol=2e-7)
    assert np.max(lm_error[:1]) < 1e-6 and np.isfinite(controls).all()
    assert ((controls >= 0) & (controls <= 1)).all()
    assert not controls[:, 10:18].any()
    episode = Episode(
        "retarget-check", "train", {}, [], [], {"retarget_rig_sha256": "wrong"}
    )
    with pytest.raises(ValueError, match="Retargeted episode rig changed"):
        features_from_episode(episode, retarget.rig, {})
