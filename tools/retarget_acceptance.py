"""Check a rebuilt bundle against the pre-registered retargeting targets.

python tools/retarget_acceptance.py --before data/prepared-corrected
    --after data/prepared-v2 --out runs/acceptance.json

1. Express4D rows and arrays are unchanged, except rig-hash fields.
2. MMHead antagonist co-activation (both > 0.3) is below 1% of valid frames.
3. At least half of the frames with source jaw pitch > 0.142 rad are kept.
4. Paired by actor, the emotion's prototype channels rise over the actor's
   neutral clips for at least 5 of 6 MEAD/RAVDESS emotions.
"""

import argparse
from collections import defaultdict
import io
import json
from pathlib import Path
import zipfile

import numpy as np

from face.config import ANTAGONISTS, CONTROLS
from face.preparation import MotionUnpickler, resample, settings_from_file

EMOTIONS = {
    "happiness": (("happy",), ("mouthSmileLeft", "mouthSmileRight")),
    "sadness": (("sad",), ("browInnerUp", "mouthFrownLeft", "mouthFrownRight")),
    "anger": (("angry",), ("browDownLeft", "browDownRight")),
    "fear": (("fear",), ("browInnerUp", "eyeWideLeft", "eyeWideRight")),
    "surprise": (
        ("surprised",),
        ("browInnerUp", "browOuterUpLeft", "browOuterUpRight", "eyeWideLeft", "eyeWideRight"),
    ),
    "disgust": (
        ("disgusted", "disgust"),
        ("noseSneerLeft", "noseSneerRight", "mouthUpperUpLeft", "mouthUpperUpRight"),
    ),
}
NEUTRAL = ("neutral",)
RIG_FIELDS = {"retarget_rig_sha256"}


def rows(manifest):
    path = Path(manifest)
    with path.open(encoding="utf-8") as f:
        return {r["id"]: r for r in map(json.loads, f)}


def arrays(bundle, row):
    with np.load(Path(bundle) / row["arrays"], allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def express4d(before, after, b_rows, a_rows):
    ids = sorted(i for i, r in b_rows.items() if r["dataset"] == "Express4D")
    changed_rows, changed_arrays = [], []
    for i in ids:
        if i not in a_rows:
            changed_rows.append(i)
            continue
        strip = lambda r: {k: v for k, v in r.items() if k not in RIG_FIELDS}  # noqa: E731
        if strip(b_rows[i]) != strip(a_rows[i]):
            changed_rows.append(i)
        x, y = arrays(before, b_rows[i]), arrays(after, a_rows[i])
        if x.keys() != y.keys() or any(not np.array_equal(x[k], y[k]) for k in x):
            changed_arrays.append(i)
    added = sorted(i for i, r in a_rows.items() if r["dataset"] == "Express4D" and i not in b_rows)
    return {
        "clips": len(ids),
        "changed_rows": changed_rows[:20],
        "changed_row_count": len(changed_rows),
        "changed_array_count": len(changed_arrays),
        "added": added[:20],
        "passed": not changed_rows and not changed_arrays and not added,
    }


def mmhead_frames(bundle, manifest_rows, excluded_rows):
    """Valid controls and source jaw pitch per clip, including excluded arrays."""
    data = {}
    for r in list(manifest_rows.values()) + excluded_rows:
        if r.get("dataset") != "MMHead" or "arrays" not in r:
            continue
        a = arrays(bundle, r)
        data[r["id"]] = (a["realized"], a["valid"].astype(bool), r)
    return data


def pitch_retention(data, archive, threshold):
    """Kept share of source-valid frames above a source jaw pitch, both bundles alike.

    Source pitch is re-read from the archive and resampled exactly as in
    preparation, so the before/after comparison uses the same frames.
    """
    settings = settings_from_file()
    kept = total = 0
    with zipfile.ZipFile(archive) as z:
        for identifier, (_, valid, row) in data.items():
            s = MotionUnpickler(io.BytesIO(z.read(row["source_member"]))).load()
            pose = np.asarray(s["posecodes"], dtype=np.float32)
            _, pitch, source_valid = resample(
                np.arange(len(pose)) / settings["mmhead_hz"],
                pose[:, 3:4],
                settings,
                nominal_hz=settings["mmhead_hz"],
            )
            high = source_valid & (pitch[:, 0] > threshold)
            total += int(high.sum())
            kept += int((high & valid).sum())
    return {
        "frames": total,
        "retention": kept / total if total else None,
        "passed": bool(total and kept / total >= 0.5),
    }


def coactivation(data):
    counts = np.zeros(len(ANTAGONISTS))
    total = 0
    for controls, valid, _ in data.values():
        c = controls[valid]
        total += len(c)
        for k, (i, j) in enumerate(ANTAGONISTS):
            counts[k] += ((c[:, i] > 0.3) & (c[:, j] > 0.3)).sum()
    fractions = {
        f"{CONTROLS[i]}+{CONTROLS[j]}": float(counts[k] / max(total, 1))
        for k, (i, j) in enumerate(ANTAGONISTS)
    }
    return {"valid_frames": total, "fractions": fractions, "passed": max(fractions.values()) < 0.01}


def emotion_check(data):
    """Per actor, mean prototype score in emotion clips minus neutral clips."""
    by_actor = defaultdict(lambda: defaultdict(list))
    for identifier, (controls, valid, row) in data.items():
        source = identifier.removeprefix("mmhead-")
        if not source.startswith(("MEAD_", "RAVDESS_")) or not valid.any():
            continue
        label = source.split("_")[2]
        by_actor[row["participant_id"]][label].append(controls[valid])
    report = {}
    for emotion, (labels, channels) in EMOTIONS.items():
        ids = [CONTROLS.index(c) for c in channels]
        differences = []
        for actor, clips in by_actor.items():
            neutral = [c for name in NEUTRAL for c in clips.get(name, [])]
            emotional = [c for name in labels for c in clips.get(name, [])]
            if not neutral or not emotional:
                continue
            score = lambda xs: float(np.concatenate(xs)[:, ids].mean())  # noqa: E731
            differences.append(score(emotional) - score(neutral))
        d = np.array(differences)
        report[emotion] = {
            "actors": len(d),
            "mean_rise": float(d.mean()) if len(d) else None,
            "actors_rising_fraction": float((d > 0).mean()) if len(d) else None,
            # Rises: positive mean and a majority of actors rising.
            "rises": bool(len(d) and d.mean() > 0 and (d > 0).mean() > 0.5),
        }
    rising = sum(v["rises"] for v in report.values())
    return {"emotions": report, "rising": rising, "passed": rising >= 5}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", required=True)
    parser.add_argument("--after", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--pitch-threshold", type=float, default=0.142)
    parser.add_argument(
        "--archive", default="data/MMHead/MMHead/facial_motion.zip", type=Path
    )
    args = parser.parse_args()
    out = Path(args.out)
    if out.exists():
        raise FileExistsError(out)
    report = {"before": str(Path(args.before).resolve()), "after": str(Path(args.after).resolve())}
    b_rows = rows(Path(args.before) / "episodes.jsonl")
    a_rows = rows(Path(args.after) / "episodes.jsonl")
    report["1_express4d_unchanged"] = express4d(args.before, args.after, b_rows, a_rows)
    for name, bundle, manifest in (("before", args.before, b_rows), ("after", args.after, a_rows)):
        excluded = [json.loads(line) for line in (Path(bundle) / "excluded.jsonl").open(encoding="utf-8")]
        data = mmhead_frames(bundle, manifest, excluded)
        report[f"2_coactivation_{name}"] = coactivation(data)
        report[f"4_emotions_{name}"] = emotion_check(data)
        report[f"3_high_pitch_retention_{name}"] = pitch_retention(
            data, args.archive, args.pitch_threshold
        )
    passed = [
        report["1_express4d_unchanged"]["passed"],
        report["2_coactivation_after"]["passed"],
        report.get("3_high_pitch_retention_after", {}).get("passed", False),
        report["4_emotions_after"]["passed"],
    ]
    report["passed"] = dict(zip(["1", "2", "3", "4"], passed))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["passed"]))


if __name__ == "__main__":
    main()
