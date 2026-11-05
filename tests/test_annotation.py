import json
import os
from pathlib import Path
import numpy as np
import pytest
import torch
from face.config import CONTROLS, file_fingerprint, load_config
from face.rig_edit import smooth_landmark_edit


def test_screened_edit_against_independent_dense_least_squares():
    edges = np.array([[0, 1], [1, 2], [2, 3], [0, 3]])
    triangles = np.array([[0, 1, 2], [1, 2, 3]])
    bary = np.array([[0.2, 0.5, 0.3], [0.1, 0.7, 0.2]])
    free = np.array([0, 1, 2])
    residual = np.array([[0.01, -0.02, 0.005], [0.02, 0, -0.01]])
    adjacency = np.zeros((4, 4))
    for a, b in edges:
        adjacency[a, b] = adjacency[b, a] = 1
    laplace = np.eye(4) - adjacency / adjacency.sum(1)[:, None]
    embedding = np.array([[0.2, 0.5, 0.3, 0], [0, 0.1, 0.7, 0.2]])
    design = np.concatenate(
        [laplace[:, free], np.eye(3) * np.sqrt(0.03), embedding[:, free] * np.sqrt(2)]
    )
    rhs = np.concatenate([np.zeros((7, 3)), residual * np.sqrt(2)])
    expected = np.linalg.lstsq(design, rhs, rcond=None)[0]
    actual = smooth_landmark_edit(edges, triangles, bary, free, residual, 4, 0.03, 2)
    assert np.allclose(actual[free], expected, atol=1e-12)
    assert (actual[3] == 0).all()
    assert not smooth_landmark_edit(
        edges, triangles, bary, free, residual * 0, 4, 0.03, 2
    ).any()
    with pytest.raises(ValueError, match="positive"):
        smooth_landmark_edit(edges, triangles, bary, free, residual, 4, 0, 2)


@pytest.mark.flame
def test_real_jaw_correction_preserves_targets_eyes_and_closed_combination(tmp_path):
    source = os.getenv("FACE_TEST_ORIGINAL_RIG")
    if not source:
        pytest.skip("Set FACE_TEST_ORIGINAL_RIG for actual FLAME correction checks")
    from face.geometry import RigGeometry
    from face.rig_edit import correct_jaw_shapes

    destination = tmp_path / "corrected.npz"
    result = correct_jaw_shapes(source, destination)
    old, new = RigGeometry(source), RigGeometry(destination, require_calibrated=False)
    assert max(result["landmark_rms_m"].values()) < 0.002
    assert not new.metadata["calibrated"]
    with pytest.raises(ValueError, match="calibration"):
        RigGeometry(destination)
    with np.load(source) as a, np.load(destination) as b:
        for key in [
            "neutral",
            "faces",
            "target_landmarks",
            "lmk_triangles",
            "lmk_bary",
            "patch_ids",
        ]:
            assert np.array_equal(a[key], b[key])
    others = [
        i for i, n in enumerate(CONTROLS) if n not in {"jawOpen", "jawLeft", "jawRight"}
    ]
    assert torch.equal(old.deltas[others], new.deltas[others])
    assert torch.equal(old.deltas[:, old.eye_left], new.deltas[:, new.eye_left])
    combinations = torch.zeros(5, 51)
    combinations[:, 24] = torch.linspace(0, 1, 5)
    combinations[:, 26] = 1
    assert torch.allclose(old.blend(combinations), new.blend(combinations), atol=3e-8)
    with pytest.raises(FileExistsError):
        correct_jaw_shapes(source, destination)


def test_response_requires_review_nonempty_text_and_token_budget():
    from face.annotation import validate_response

    task = {"task_id": "fixture"}
    row = {
        "status": "accepted",
        "annotator": "fixture-reviewer",
        "text": "My lips are closed.",
        "reviewed_prefix": True,
    }
    assert validate_response(row, task, lambda _: 6)["task_id"] == "fixture"
    for change in [
        {"text": " "},
        {"annotator": ""},
        {"reviewed_prefix": False},
        {"status": "pending"},
    ]:
        with pytest.raises(ValueError):
            validate_response(row | change, task, lambda _: 6)
    with pytest.raises(ValueError, match="64 Qwen"):
        validate_response(row, task, lambda _: 65)


def test_report_in_observation_gap_is_rejected(tmp_path):
    from face.data import EpisodeDataset

    valid = np.ones(60, bool)
    valid[30] = False
    np.savez(
        tmp_path / "episode.npz",
        time=np.arange(60) / 60,
        realized=np.zeros((60, 51)),
        valid=valid,
    )
    manifest = tmp_path / "episodes.jsonl"
    manifest.write_text(
        json.dumps(
            {
                "id": "gap-fixture",
                "split": "train",
                "arrays": "episode.npz",
                "self_reports": [{"time": 0.5, "text": "Fixture label"}],
            }
        )
    )
    with pytest.raises(ValueError, match="invalid observation gap"):
        EpisodeDataset(manifest)[0]


@pytest.mark.flame
def test_causal_queue_preview_import_and_stale_inputs(tmp_path):
    rig_path = os.getenv("FACE_TEST_RIG")
    if not rig_path:
        pytest.skip("Set FACE_TEST_RIG for real-mesh annotation previews")
    from face.annotation import (
        prepare_queue,
        preview_task,
        import_reports,
        read_jsonl,
        load_queue,
    )
    from face.geometry import RigGeometry
    from face.data import EpisodeDataset, features_from_episode
    from face.training import windows, TrainMode

    config = load_config()
    rows = []
    for i, (dataset, split) in enumerate(
        (d, s) for d in ["Express4D", "MMHead"] for s in ["train", "val", "test"]
    ):
        realized = np.zeros((120, 51), np.float32)
        realized[:, 24] = np.linspace(0, 0.35 + i * 0.01, 120)
        np.savez(
            tmp_path / f"{i}.npz",
            time=np.arange(120) / 60,
            realized=realized,
            valid=np.ones(120, bool),
        )
        rows.append(
            {
                "id": f"numeric-fixture-{i}",
                "dataset": dataset,
                "split": split,
                "arrays": f"{i}.npz",
                "text": [
                    {"time": 0, "text": "Fixture instruction"},
                    {"time": 1.2, "text": "Future instruction", "revision": True},
                ],
            }
        )
    manifest = tmp_path / "source.jsonl"
    manifest.write_text("\n".join(json.dumps(row) for row in rows))
    queue = tmp_path / "queue"
    meta = prepare_queue(manifest, rig_path, queue, config, tasks_per_dataset=10)
    tasks = read_jsonl(queue / "tasks.jsonl")
    assert meta["tasks"] == 6 and meta["splits"] == {"train": 2, "val": 2, "test": 2}
    assert not (queue / "responses.jsonl").exists()
    with pytest.raises(ValueError, match="No accepted"):
        import_reports(
            queue, tmp_path / "empty-import", config, count_tokens=lambda _: 6
        )
    task = tasks[0]
    rig = RigGeometry(rig_path)
    preview = preview_task(task, rig, config)
    assert preview["times"][-1] == task["time"]
    assert set(preview) == {
        "vertices",
        "faces",
        "times",
        "hz",
        "time",
        "context_start_time",
        "dataset",
    }
    assert len(preview["vertices"][-1]) == 5023
    with np.load(task["arrays"]) as f:
        arrays = {k: f[k].copy() for k in f.files}
    original = arrays["realized"].copy()
    # Change every future control; the displayed prefix must remain identical.
    arrays["realized"][task["frame"] + 1 :] = 0.9
    np.savez(task["arrays"], **arrays)
    with pytest.raises(ValueError, match="arrays changed"):
        preview_task(task, rig, config)
    changed = preview_task(
        task | {"array_sha256": file_fingerprint(task["arrays"])}, rig, config
    )
    assert changed["vertices"] == preview["vertices"]
    arrays["realized"] = original
    np.savez(task["arrays"], **arrays)
    accepted = {
        "task_id": task["task_id"],
        "status": "accepted",
        "annotator": "fixture-reviewer",
        "text": "My jaw is slightly open.",
        "reviewed_prefix": True,
    }
    (queue / "responses.jsonl").write_text(json.dumps(accepted) + "\n")
    out = tmp_path / "imported"
    report = import_reports(queue, out, config, count_tokens=lambda _: 7)
    assert report["human_reports"] == 1
    aligned = EpisodeDataset(out / "alignment_episodes.jsonl", split=None)
    episode = aligned[0]
    assert episode.self_reports[0]["provenance"] == "human_observer_causal_prefix"
    assert episode.self_reports[0]["time"] == task["time"]
    assert episode.split == task["split"]
    assert any(
        float(episode.arrays["time"][a])
        <= task["time"]
        <= float(episode.arrays["time"][b - 1])
        for a, b in windows(episode, config, TrainMode.ALIGNMENT)
    )
    features = features_from_episode(episode, rig, config)
    assert features.shape == (120, 201) and torch.isfinite(features).all()
    episode.metadata["self_report_rig_sha256"] = "stale-rig-fixture"
    with pytest.raises(ValueError, match="Self-report preview rig changed"):
        features_from_episode(episode, rig, config)
    row = read_jsonl(out / "alignment_episodes.jsonl")[0]
    for bad in [-0.1, 100, float(episode.arrays["time"][-1]) + 0.1]:
        row["self_reports"][0]["time"] = bad
        bad_manifest = tmp_path / "bad.jsonl"
        # Keep the same resolved numerical array while changing only report time.
        row["arrays"] = str(Path(task["arrays"]).resolve())
        bad_manifest.write_text(json.dumps(row))
        with pytest.raises(ValueError, match="in-episode"):
            EpisodeDataset(bad_manifest, split=None)[0]
    altered = load_config()
    altered["plant"]["damping"] += 0.1
    with pytest.raises(ValueError, match="configuration changed"):
        load_queue(queue, altered)
