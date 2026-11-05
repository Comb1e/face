"""Reproducible local dataset conversion into the EPISODES.md contract.

Source files are read only. Outputs use a new directory, with per-episode source
hashes, preparation settings, explicit supervision provenance and quality masks.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import io
import json
from pathlib import Path
import pickle
import tomllib
import zipfile

import numpy as np
import torch

from .config import ANTAGONISTS, CONTROLS, EXPRESSION, GAZE
from .config import file_fingerprint, fingerprint, load_config
from .data import EpisodeDataset

# Source jaw pitch bins (rad); 0.142 is where the v1 rig's jawOpen = 1 stopped.
JAW_PITCH_BINS = (0.0, 0.071, 0.142, 0.25, 0.4)


class RetargetDiagnostics:
    """Semantic summaries of one source family's retargeted controls."""

    def __init__(self):
        self.neutral_enter = load_config()["labels"]["neutral_enter"]
        self.frames = self.valid = self.below_neutral = 0
        self.control_sum = np.zeros(51)
        self.at_upper = np.zeros(51)
        self.coactive = np.zeros(len(ANTAGONISTS))
        self.pitch_total = np.zeros(len(JAW_PITCH_BINS) + 1)
        self.pitch_valid = np.zeros(len(JAW_PITCH_BINS) + 1)
        self.baselines = []

    def add(self, controls, good, source_valid, jaw_pitch, baseline):
        bins = np.digitize(jaw_pitch, JAW_PITCH_BINS)
        np.add.at(self.pitch_total, bins[source_valid], 1)
        np.add.at(self.pitch_valid, bins[good], 1)
        self.frames += int(source_valid.sum())
        self.valid += int(good.sum())
        a = controls[good]
        intensity = np.linalg.norm(a[:, list(EXPRESSION)], axis=1)
        self.below_neutral += int((intensity < self.neutral_enter).sum())
        self.control_sum += a.sum(0)
        self.at_upper += (a >= 1 - 1e-4).sum(0)
        for k, (i, j) in enumerate(ANTAGONISTS):
            self.coactive[k] += ((a[:, i] > 0.3) & (a[:, j] > 0.3)).sum()
        self.baselines.append(float(np.linalg.norm(baseline)))

    def report(self):
        valid = max(self.valid, 1)
        active = [i for i in range(51) if i not in GAZE]
        edges = ["<0"] + [f">={x:g}" for x in JAW_PITCH_BINS]
        return {
            "source_valid_frames": self.frames,
            "retained_frames": self.valid,
            "retention": self.valid / max(self.frames, 1),
            "retention_by_source_jaw_pitch": {
                edge: {
                    "frames": int(total),
                    "retention": float(kept / total) if total else None,
                }
                for edge, total, kept in zip(edges, self.pitch_total, self.pitch_valid)
            },
            "below_neutral_enter_fraction": self.below_neutral / valid,
            "mean_control": {CONTROLS[i]: self.control_sum[i] / valid for i in active},
            "at_upper_bound_fraction": {
                CONTROLS[i]: self.at_upper[i] / valid for i in active
            },
            "antagonist_coactivation_fraction": {
                f"{CONTROLS[i]}+{CONTROLS[j]}": self.coactive[k] / valid
                for k, (i, j) in enumerate(ANTAGONISTS)
            },
            "baseline_norm_percentiles_5_50_95": np.percentile(
                self.baselines or [0], [5, 50, 95]
            ).tolist(),
        }


def settings_from_file(path=None):
    with Path(__file__).with_name("preparation.toml").open("rb") as f:
        settings = tomllib.load(f)
    if path:
        with Path(path).open("rb") as f:
            overrides = tomllib.load(f)
        if set(overrides) - set(settings):
            raise ValueError("Unknown dataset preparation settings")
        settings.update(overrides)
    if settings["hz"] != 60 or not 0 < settings["validation_fraction"] < 0.5:
        raise ValueError("Preparation requires 60 Hz and a valid validation fraction")
    if settings["gap_factor"] <= 1 or not 0 <= settings["gap_endpoint_fraction"] < 0.5:
        raise ValueError("Invalid gap detection settings")
    if not (
        0 < settings["unassigned_train_fraction"] < 1
        and settings["unassigned_train_fraction"] + settings["validation_fraction"] < 1
        and settings["mmhead_hz"] > 0
        and settings["ridge"] > 0
        and settings["sparsity"] >= 0
        and settings["solver_iterations"] >= 1
        and settings["solver_tolerance"] > 0
        and 0 < settings["baseline_quantile"] <= 1
        and settings["baseline_min_frames"] >= 1
        and settings["relative_floor_m"] > 0
        and 0 < settings["relative_surface_tolerance"] <= 1
        and settings["vertices_per_patch"] >= 1
        and settings["batch_frames"] >= 1
        and settings["geometry_batch_frames"] >= 1
        and settings["validation_workers"] >= 1
        and settings["landmark_tolerance_m"] > 0
        and settings["surface_tolerance_m"] > 0
    ):
        raise ValueError("Invalid split fractions or retargeting settings")
    return settings


def timecode_seconds(value, hz):
    """Live Link HH:MM:SS:frames.subframes, including minute/second rollover."""
    parts = value.split(":")
    if len(parts) != 4:
        raise ValueError(f"Expected HH:MM:SS:frames.subframes, received {value!r}")
    h, m, s, frame = map(float, parts)
    if not all(np.isfinite([h, m, s, frame])) or not (
        h >= 0 and 0 <= m < 60 and 0 <= s < 60 and 0 <= frame < hz
    ):
        raise ValueError(f"Invalid Live Link timecode {value!r}")
    return h * 3600 + m * 60 + s + frame / hz


def resample(time, values, settings, source_valid=None, nominal_hz=None):
    time = np.asarray(time, dtype=np.float64)
    values = np.asarray(values, dtype=np.float32)
    if time.ndim != 1 or len(time) < 2 or values.shape[0] != len(time):
        raise ValueError("Resampling requires at least two timestamped frames")
    if not np.isfinite(time).all() or np.any(np.diff(time) <= 0):
        raise ValueError("Source timestamps must be finite and strictly increasing")
    time = time - time[0]
    if source_valid is None:
        source_valid = np.isfinite(values).all(-1)
    source_valid = np.asarray(source_valid, dtype=bool) & np.isfinite(values).all(-1)
    # Invalid numeric samples stay finite; masks prevent their use as targets.
    safe = np.nan_to_num(values, nan=0, posinf=0, neginf=0)
    count = int(round(time[-1] * settings["hz"])) + 1
    if count < 2:
        raise ValueError("Capture is shorter than two target frames")
    target = np.arange(count, dtype=np.float64) / settings["hz"]
    output = np.stack(
        [np.interp(target, time, safe[:, i]) for i in range(values.shape[1])], -1
    ).astype(np.float32)
    right = np.searchsorted(time, target, side="left").clip(0, len(time) - 1)
    left = (right - 1).clip(0)
    exact = np.abs(target - time[right]) < 1e-9
    left = np.where(exact, right, left)
    interval = 1 / (nominal_hz or settings["hz"])
    gap = time[right] - time[left] > settings["gap_factor"] * interval
    nearest = np.where(
        np.abs(target - time[left]) <= np.abs(target - time[right]), left, right
    )
    near_endpoint = (
        np.abs(target - time[nearest]) <= settings["gap_endpoint_fraction"] * interval
    )
    valid = source_valid[left] & source_valid[right]
    valid = np.where(gap, near_endpoint & source_valid[nearest], valid)
    # The closest target tick can extend beyond the final recording. Keep the
    # finite endpoint placeholder, but never supervise that extrapolation.
    valid &= target <= time[-1] + 1e-9
    return target, output, valid


def normalized_caption(text):
    return " ".join(text.casefold().split()).rstrip(" .!?")


def grouped_splits(rows, settings):
    """Connected group assignment, stable under input ordering.

    Express4D keeps official held-out clips, moving colliding caption groups out
    of training. MMHead uses source-video/known-participant groups because its
    official random clip split crosses those groups. Original splits are retained.
    """
    parent = {row["id"]: row["id"] for row in rows}

    def find(key):
        while key != parent[key]:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    def union(a, b):
        a, b = find(a), find(b)
        parent[max(a, b)] = min(a, b)

    keys = {}
    for row in rows:
        groups = [
            (field, row[field])
            for field in (
                "source_motion_id",
                "participant_id",
                "scenario_family",
                "motion_hash",
            )
            if row.get(field)
        ]
        for group in groups:
            if group in keys:
                union(row["id"], keys[group])
            keys[group] = row["id"]
    components = defaultdict(list)
    for row in rows:
        components[find(row["id"])].append(row)
    for members in components.values():
        stable = min(
            row.get("participant_id") or row["source_motion_id"] for row in members
        )
        u = int(fingerprint([settings["seed"], stable])[:16], 16) / 2**64
        if any(row["dataset"] == "Express4D" for row in members) and any(
            row.get("original_split") in ("train", "test") for row in members
        ):
            split = (
                "test"
                if any(row.get("original_split") == "test" for row in members)
                else "val"
                if u < settings["validation_fraction"]
                else "train"
            )
        else:
            split = (
                "train"
                if u < settings["unassigned_train_fraction"]
                else "val"
                if u
                < settings["unassigned_train_fraction"]
                + settings["validation_fraction"]
                else "test"
            )
        for row in members:
            row["split"] = split


def jsonl(path, rows):
    with Path(path).open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def write_episode(out, row, arrays):
    path = Path("arrays") / row["dataset"].lower() / (row["id"] + ".npz")
    target = out / path
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        raise FileExistsError(target)
    np.savez_compressed(target, **arrays)
    row["arrays"] = path.as_posix()
    row["frames"] = len(arrays["time"])
    row["valid_frames"] = int(arrays["valid"].sum())
    row["valid_transitions"] = int((arrays["valid"][:-1] & arrays["valid"][1:]).sum())
    row["motion_hash"] = hashlib.sha256(arrays["realized"].tobytes()).hexdigest()
    row["supervision"] = {
        "commands": False,
        "gains": False,
        "self_reports": False,
        "display_targets": "display_targets" in arrays,
        "mesh_features": False,
    }


def prepare_express4d(root, out, settings, progress, limit=None):
    folder = root / "Express4D"
    if not folder.exists():
        return [], [], {"status": "absent"}
    split_for = {}
    for name in ("train", "test"):
        path = folder / f"{name}.txt"
        if path.exists():
            for identifier in path.read_text().split():
                if identifier in split_for:
                    raise ValueError(f"Duplicate Express4D split entry: {identifier}")
                split_for[identifier] = name
    paths = sorted((folder / "data").glob("*.csv"))
    if limit:
        paths = paths[:limit]
    rows, rejected = [], []
    for index, path in enumerate(paths):
        try:
            content = path.read_bytes()
            reader = csv.reader(io.StringIO(content.decode("utf-8-sig")))
            header = next(reader)
            lower = [name.casefold() for name in header]
            if len(set(lower)) != len(lower):
                raise ValueError("Duplicate CSV column names")
            permutation = [lower.index(name.casefold()) for name in CONTROLS]
            source = list(reader)
            if any(len(row) != len(header) for row in source):
                raise ValueError("CSV row width differs from the header")
            values = np.array(
                [[float(row[i]) for i in permutation] for row in source],
                dtype=np.float32,
            )
            timestamps = np.array(
                [
                    timecode_seconds(row[lower.index("timecode")], settings["hz"])
                    for row in source
                ]
            )
            valid = np.isfinite(values).all(-1) & ((values >= 0) & (values <= 1)).all(
                -1
            )
            npy = path.with_suffix(".npy")
            hashes = {str(path.relative_to(root)): hashlib.sha256(content).hexdigest()}
            if npy.exists():
                saved = np.load(npy, allow_pickle=False)
                numeric = np.array(
                    [[float(x) for x in row[2:]] for row in source], dtype=np.float32
                )
                if saved.shape != numeric.shape or not np.allclose(
                    saved, numeric, atol=1e-7, equal_nan=True
                ):
                    raise ValueError("CSV and companion NPY disagree")
                hashes[str(npy.relative_to(root))] = file_fingerprint(npy)
            time, values, valid = resample(
                timestamps, values.clip(0, 1), settings, valid
            )
            arrays = {"time": time, "realized": values, "valid": valid}
            caption_file = folder / "texts" / (path.stem + ".txt")
            captions = []
            if caption_file.exists():
                caption_bytes = caption_file.read_bytes()
                hashes[str(caption_file.relative_to(root))] = hashlib.sha256(
                    caption_bytes
                ).hexdigest()
                captions = [
                    line.split("#", 1)[0].strip()
                    for line in caption_bytes.decode("utf-8-sig").splitlines()
                    if line.strip()
                ]
                captions = [c for c in captions if c]
            row = {
                "id": "express4d-" + path.stem,
                "dataset": "Express4D",
                "source_motion_id": "express4d:" + path.stem,
                "original_split": split_for.get(path.stem),
                "source_files": hashes,
                "source_frames": len(source),
                "source_start_seconds": float(timestamps[0]),
                "source_duration_seconds": float(timestamps[-1] - timestamps[0]),
                "source_hz": 60,
                "text": [],
                "self_reports": [],
                "participant_identity": "unavailable",
                "realized_provenance": "Captured ARKit coefficients; estimated motion, not independently measured clean controls",
            }
            if captions:
                caption = captions[0]
                row["text"] = [{"time": 0.0, "text": caption}]
                row["source_captions"] = captions
                row["scenario_family"] = "express4d:caption:" + fingerprint(
                    normalized_caption(caption)
                )
                arrays["display_targets"] = values.copy()
                arrays["display_valid"] = valid.copy()
                row["display_provenance"] = (
                    "Recorded trajectory used as an imitation reference; not actuator commands"
                )
            write_episode(out, row, arrays)
            rows.append(row)
        except (ValueError, KeyError, IndexError, OSError) as error:
            rejected.append(
                {"dataset": "Express4D", "source": path.name, "reason": str(error)}
            )
        if (index + 1) % 100 == 0:
            progress(f"Express4D: {index + 1}/{len(paths)} files")
    return (
        rows,
        rejected,
        {
            "status": "prepared",
            "source_clips": len(paths),
            "split_file_hashes": {
                p.name: file_fingerprint(p)
                for p in (folder / "train.txt", folder / "test.txt")
                if p.exists()
            },
            "limitations": [
                "Participant IDs are unavailable; these splits are not participant-independent.",
                "Exact normalized captions are grouped; semantic scenario independence is unverified.",
                "Tongue and global head/eye Euler rotations are omitted; captions are retained verbatim.",
                "No commands, gain targets or causal self-reports are supplied.",
            ],
        },
    )


class MotionUnpickler(pickle.Unpickler):
    """Read only NumPy arrays/basic containers in the local motion release."""

    def find_class(self, module, name):
        allowed = {
            ("numpy", "ndarray"): np.ndarray,
            ("numpy", "dtype"): np.dtype,
            ("numpy.core.multiarray", "_reconstruct"): np._core.multiarray._reconstruct,
            (
                "numpy._core.multiarray",
                "_reconstruct",
            ): np._core.multiarray._reconstruct,
            ("numpy.core.numeric", "_frombuffer"): np._core.numeric._frombuffer,
            ("numpy._core.numeric", "_frombuffer"): np._core.numeric._frombuffer,
        }
        if (module, name) not in allowed:
            raise ValueError(f"Unsupported motion pickle global {module}.{name}")
        return allowed[module, name]


def mmhead_groups(identifier):
    if identifier.startswith(("CELEBVHQ_", "CELEBVTEXT_")):
        video = identifier.split("_", 1)[1][:11]
        if len(video) != 11:
            raise ValueError(f"Unrecognized MMHead video ID: {identifier}")
        return {"source_motion_id": "mmhead:video:" + video}
    if identifier.startswith("MEAD_"):
        participant = identifier.split("_")[1]
    elif identifier.startswith("MULTIFACE_"):
        participant = identifier.split("_", 1)[1].split("--", 1)[0]
    elif identifier.startswith("RAVDESS_"):
        # Released names: RAVDESS_{talk|sing}_{emotion}_{actor}_{clip}.
        participant = identifier.rsplit("_", 2)[1]
    else:
        raise ValueError(f"Unrecognized MMHead source identity: {identifier}")
    dataset = identifier.split("_")[0]
    return {
        "source_motion_id": "mmhead:" + identifier,
        "participant_id": f"mmhead:{dataset}:{participant}",
    }


def baseline_group(identifier):
    """Neutral-baseline group: known participant, else the source video."""
    groups = mmhead_groups(identifier)
    return groups.get("participant_id") or groups["source_motion_id"]


def is_neutral_clip(identifier):
    """Clips the source labels as neutral, calm or relaxed-neutral."""
    low = identifier.casefold()
    return (
        (low.startswith("mead_") and "_neutral_" in low)
        or (low.startswith("ravdess_") and ("_neutral_" in low or "_calm_" in low))
        or (low.startswith("multiface_") and "--e003_neutral" in low)
    )


def subject_baselines(clips, settings):
    """Per-group neutral source parameters, from the group's calmest frames.

    ``clips`` maps identifier -> [T,53] source parameters (expression50 + jaw3)
    including clips later rejected by quality gates. Each group pools its
    neutral-labelled clips, or all clips when none exist. The baseline is the
    per-parameter median over the ``baseline_quantile`` lowest-activity frames,
    ranked by distance from the pooled median. Groups with fewer than
    ``baseline_min_frames`` pooled frames keep a zero baseline and are flagged.
    """
    pools = defaultdict(lambda: {"neutral": [], "all": []})
    for identifier, params in clips.items():
        pool = pools[baseline_group(identifier)]
        pool["all"].append(params)
        if is_neutral_clip(identifier):
            pool["neutral"].append(params)
    result = {}
    for group, pool in pools.items():
        source = "neutral_clips" if pool["neutral"] else "all_clips"
        frames = np.concatenate(pool["neutral"] or pool["all"]).astype(np.float64)
        if len(frames) < settings["baseline_min_frames"]:
            result[group] = {
                "baseline": np.zeros(frames.shape[1], np.float32),
                "method": "zero_too_few_frames",
                "frames": len(frames),
            }
            continue
        center = np.median(frames, 0)
        scale = frames.std(0) + 1e-6
        activity = np.linalg.norm((frames - center) / scale, axis=1)
        count = max(1, int(np.ceil(settings["baseline_quantile"] * len(frames))))
        calm = frames[np.argsort(activity, kind="stable")[:count]]
        result[group] = {
            "baseline": np.median(calm, 0).astype(np.float32),
            "method": f"median_of_calmest_{settings['baseline_quantile']:g}_{source}",
            "frames": len(frames),
        }
    return result


def prepare_mmhead(
    root, out, settings, progress, model, rig, landmarks, device, limit=None
):
    folder = root / "MMHead" / "MMHead"
    if not folder.exists():
        return [], [], {"status": "absent"}
    if not model:
        return (
            [],
            [],
            {
                "status": "requires_source_model",
                "required": "FLAME 2020 generic_model.pkl, destination --rig and --landmarks",
            },
        )
    if not rig or not landmarks:
        raise ValueError("MMHead retargeting requires --rig and --landmarks")
    from .retarget import FlameRetargeter, quality_gate

    retarget = FlameRetargeter(model, landmarks, rig, settings, device)
    source_splits = {}
    split_hashes = {}
    for subset in ("t2m", "talking"):
        path = folder / f"{subset}_subset.json"
        split_hashes[path.name] = file_fingerprint(path)
        spec = json.loads(path.read_text())
        for split in ("train", "val", "test"):
            for identifier in spec[split + "_list"]:
                assignments = source_splits.setdefault(identifier, {})
                if subset in assignments:
                    raise ValueError(
                        f"MMHead clip occurs in multiple {subset} splits: {identifier}"
                    )
                # The release intentionally shares 500 motions between tasks.
                # Convert each motion once and retain every original assignment.
                assignments[subset] = split
    rows, rejected, pending = [], [], []
    pending_frames = 0
    error_hist = np.zeros(101, dtype=np.int64)
    landmark_errors, surface_errors = [], []
    diagnostics = defaultdict(RetargetDiagnostics)
    motion_path = folder / "facial_motion.zip"
    text_path = folder / "text_annotation.zip"

    def load_motion(motions, member):
        raw = motions.read(member)
        source = MotionUnpickler(io.BytesIO(raw)).load()
        exp = np.asarray(source["expcodes"], dtype=np.float32)
        pose = np.asarray(source["posecodes"], dtype=np.float32)
        if exp.ndim != 2 or exp.shape[1] != 50 or pose.shape != (len(exp), 6):
            raise ValueError("Expected expression[T,50], pose[T,6]")
        return raw, np.concatenate((exp, pose[:, 3:]), -1)

    def flush():
        nonlocal pending_frames
        if not pending:
            return
        parameters = np.concatenate([p[1] - p[4] for p in pending])
        controls, lm_error, surface_error, displacement = retarget.fit(parameters)
        start = 0
        for row, params, time, source_valid, baseline in pending:
            end = start + len(params)
            good = source_valid & quality_gate(
                lm_error[start:end],
                surface_error[start:end],
                displacement[start:end],
                settings,
            )
            realized = controls[start:end]
            diagnostics[row["id"].removeprefix("mmhead-").split("_")[0]].add(
                realized, good, source_valid, params[:, 50], baseline
            )
            arrays = {
                "time": time,
                "realized": realized,
                "valid": good,
                "display_targets": realized.copy(),
                "display_valid": good.copy(),
                "retarget_landmark_rms_m": lm_error[start:end],
                "retarget_surface_rms_m": surface_error[start:end],
                "source_displacement_rms_m": displacement[start:end],
            }
            row["retarget_quality"] = {
                "landmark_rms_mean_m": float(lm_error[start:end].mean()),
                "surface_rms_mean_m": float(surface_error[start:end].mean()),
                "landmark_rms_max_m": float(lm_error[start:end].max()),
                "surface_rms_max_m": float(surface_error[start:end].max()),
            }
            write_episode(out, row, arrays)
            if row["valid_transitions"]:
                rows.append(row)
            else:
                rejected.append(
                    {
                        **row,
                        "reason": "No valid transitions after absolute and relative retargeting gates; arrays retained for inspection",
                    }
                )
            error_hist[min(100, round(100 * float(good.mean())))] += 1
            landmark_errors.append(float(lm_error[start:end].mean()))
            surface_errors.append(float(surface_error[start:end].mean()))
            start = end
        pending.clear()
        pending_frames = 0

    with zipfile.ZipFile(motion_path) as motions, zipfile.ZipFile(text_path) as texts:
        names = sorted(n for n in motions.namelist() if n.endswith(".pkl"))
        if limit:
            names = names[:limit]
        # Pre-pass over source parameters only, including clips later gated out.
        sources = {}
        for index, member in enumerate(names):
            try:
                sources[Path(member).stem] = load_motion(motions, member)[1]
            except (ValueError, KeyError, OSError, pickle.UnpicklingError):
                pass  # Reported with its reason by the main pass.
            if (index + 1) % 2000 == 0:
                progress(f"MMHead baselines: {index + 1}/{len(names)} clips read")
        baselines = subject_baselines(sources, settings)
        del sources
        for index, member in enumerate(names):
            identifier = Path(member).stem
            try:
                raw, source_params = load_motion(motions, member)
                exp = source_params[:, :50]
                subject = baselines[baseline_group(identifier)]
                time, params, valid = resample(
                    np.arange(len(exp)) / settings["mmhead_hz"],
                    source_params,
                    settings,
                    nominal_hz=settings["mmhead_hz"],
                )
                annotations = {}
                annotation_hashes = {}
                for category in (
                    "action",
                    "emotion",
                    "detail_expression",
                    "detail_head_pose",
                    "emotion_scenario",
                ):
                    entry = f"text_annotation/{category}/{identifier}.txt"
                    text = texts.read(entry)
                    annotations[category] = text.decode("utf-8-sig").strip()
                    annotation_hashes[entry] = hashlib.sha256(text).hexdigest()
                # These are full-clip instructions, never causal self-report targets.
                caption = "\n".join(
                    annotations[k]
                    for k in ("action", "emotion", "detail_expression")
                    if annotations[k]
                )
                row = {
                    "id": "mmhead-" + identifier,
                    "dataset": "MMHead",
                    **mmhead_groups(identifier),
                    "original_split": (
                        next(iter(set(source_splits[identifier].values())))
                        if len(set(source_splits[identifier].values())) == 1
                        else "mixed"
                    ),
                    "original_splits": source_splits[identifier],
                    "subsets": sorted(source_splits[identifier]),
                    "source_frames": len(exp),
                    "source_hz": settings["mmhead_hz"],
                    "source_duration_seconds": (len(exp) - 1) / settings["mmhead_hz"],
                    "source_member": member,
                    "source_sha256": hashlib.sha256(raw).hexdigest(),
                    "annotation_hashes": annotation_hashes,
                    "source_annotations": annotations,
                    "text": [{"time": 0.0, "text": caption}] if caption else [],
                    "self_reports": [],
                    "realized_provenance": "Sparse bounded fit of FLAME 2020 displacement from the subject's neutral baseline onto the FLAME 2023 rig, including pair correctives",
                    "baseline_provenance": {
                        "group": baseline_group(identifier),
                        "method": subject["method"],
                        "pooled_frames": subject["frames"],
                        "parameters": subject["baseline"].tolist(),
                    },
                    "display_provenance": "Retargeted trajectory used as an imitation reference; not actuator commands",
                    "gaze_provenance": "Canonical neutral gaze assumed; source has no gaze joint parameters",
                    "retarget_rig_sha256": retarget.rig.rig_hash,
                    "identity_provenance": "Source identity/camera/global rotation removed; beta=0, fixed head and neck",
                }
                pending.append((row, params, time, valid, subject["baseline"]))
                pending_frames += len(params)
            except (ValueError, KeyError, OSError, pickle.UnpicklingError) as error:
                rejected.append(
                    {"dataset": "MMHead", "source": member, "reason": str(error)}
                )
            if pending_frames >= settings["batch_frames"]:
                flush()
            if (index + 1) % 100 == 0:
                progress(
                    f"MMHead: {index + 1}/{len(names)} clips, {len(rows)} usable, {len(rejected)} excluded"
                )
        flush()
    return (
        rows,
        rejected,
        {
            "status": "prepared",
            "source_clips": len(names),
            "model_path": str(Path(model).resolve()),
            "model_sha256": file_fingerprint(model),
            "rig_sha256": retarget.rig.rig_hash,
            "landmarks_sha256": file_fingerprint(landmarks),
            "split_file_hashes": split_hashes,
            "archive_provenance": {
                p.name: {"bytes": p.stat().st_size, "sha256": file_fingerprint(p)}
                for p in (motion_path, text_path)
            },
            "valid_fraction_histogram_percent": error_hist.tolist(),
            "semantic_diagnostics": {
                family: value.report() for family, value in diagnostics.items()
            },
            "baseline_groups": dict(Counter(b["method"] for b in baselines.values())),
            "mean_clip_landmark_rms_m": float(np.mean(landmark_errors))
            if landmark_errors
            else None,
            "mean_clip_surface_rms_m": float(np.mean(surface_errors))
            if surface_errors
            else None,
            "limitations": [
                "Monocular FLAME reconstructions and canonical retargets are estimates, not independently measured controls.",
                "Neutral gaze is a canonicalization assumption; original gaze is unavailable.",
                "Source videos and known MEAD/Multiface/RAVDESS actors stay together; identity across different celebrity videos is unverified.",
                "Official random clip splits are replaced by grouped splits; this is not the official benchmark protocol.",
                "Full-clip text descriptions are input instructions, not timestamped self-report supervision.",
                "Retarget quality masks do not repair or certify rig anatomy; inspect the destination rig separately.",
                "Subject neutrals are estimated from source frames; a per-video CelebV baseline can absorb an expression held throughout that video.",
                "Finite-iteration inverse fits are approximate local solutions; failing a quality gate is not proof of unreachability.",
            ],
        },
    )


def validate_manifest(manifest, config=None, *, workers=None, progress=None):
    config = config or load_config()
    hz = config["plant"]["hz"]
    regulation = config["training"]["regulation_ticks"] + round(
        config["runtime"]["brain_delay"] * hz
    )
    dataset = EpisodeDataset(manifest, split=None)
    splits = Counter()
    totals = Counter()
    by_dataset = defaultdict(Counter)

    def inspect_episode(index):
        episode = dataset[index]
        n = len(episode.arrays["time"])
        valid = episode.arrays["valid"]
        padded = np.r_[False, valid.numpy(), False].astype(np.int8)
        boundaries = np.flatnonzero(np.diff(padded))
        runs = boundaries[1::2] - boundaries[::2]
        counts = {
            "episodes": 1,
            "frames": n,
            "valid_frames": int(valid.sum()),
            "valid_transitions": int((valid[:-1] & valid[1:]).sum()),
            "text_episodes": int(bool(episode.text)),
            "self_report_events": len(episode.self_reports),
            "command_episodes": int("commands" in episode.arrays),
            "display_episodes": int("display_targets" in episode.arrays),
            "complete_one_second_windows": int(np.maximum(runs - hz, 0).sum()),
            "complete_regulation_windows": int(
                np.maximum((runs - regulation - 1) // regulation + 1, 0).sum()
            ),
            **{
                f"forecast_valid_{h}": int(np.maximum(runs - h, 0).sum())
                for h in config["labels"]["horizons"]
            },
        }
        for field in ("frames", "valid_frames", "valid_transitions"):
            if field in episode.metadata and episode.metadata[field] != counts[field]:
                raise ValueError(
                    f"Episode {episode.identifier} metadata {field} mismatch"
                )
        return episode.split, episode.metadata.get("dataset", "unknown"), counts

    workers = workers or settings_from_file()["validation_workers"]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for index, (split, source, counts) in enumerate(
            pool.map(inspect_episode, range(len(dataset))), 1
        ):
            totals.update(counts)
            splits[split] += 1
            by_dataset[source].update(counts)
            if progress and index % 1000 == 0:
                progress(f"Validated {index}/{len(dataset)} episodes")
    return {
        "passed": True,
        "manifest": str(Path(manifest).resolve()),
        "fingerprint": dataset.fingerprint,
        "splits": dict(splits),
        **dict(totals),
        "datasets": {k: dict(v) for k, v in by_dataset.items()},
    }


def source_coverage(rows, excluded):
    coverage = defaultdict(Counter)
    usable = {row["id"] for row in rows}
    for row in rows + excluded:
        if "frames" not in row:
            continue
        family = row["dataset"]
        if family == "MMHead":
            family += "/" + row["id"].removeprefix("mmhead-").split("_")[0]
        coverage[family].update(
            {
                "source_clips": 1,
                "usable_clips": int(row["id"] in usable),
                "frames": row["frames"],
                "valid_frames": row["valid_frames"],
            }
        )
    return {key: dict(value) for key, value in coverage.items()}


def prepare_data(
    source,
    output,
    *,
    settings_path=None,
    mmhead_model=None,
    rig=None,
    landmarks=None,
    device=None,
    limit=None,
    progress=print,
):
    root = Path(source).resolve()
    out = Path(output).resolve()
    if out.exists():
        raise FileExistsError(
            f"Use a new output directory; refusing to overwrite {out}"
        )
    if not root.is_dir() or out == root or root.is_relative_to(out):
        raise ValueError("Source must exist and output must not contain the source")
    settings = settings_from_file(settings_path)
    if limit is not None and limit < 1:
        raise ValueError("--limit must be positive")
    out.mkdir(parents=True)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    rows, excluded, info = prepare_express4d(root, out, settings, progress, limit)
    mm_rows, mm_excluded, mm_info = prepare_mmhead(
        root, out, settings, progress, mmhead_model, rig, landmarks, device, limit
    )
    rows.extend(mm_rows)
    excluded.extend(mm_excluded)
    grouped_splits(rows, settings)
    rows.sort(key=lambda row: row["id"])
    jsonl(out / "episodes.jsonl", rows)
    # A view of the same prepared arrays, for text-conditioned training only.
    text_rows = [
        row for row in rows if row["text"] and row["supervision"]["display_targets"]
    ]
    jsonl(out / "text_episodes.jsonl", text_rows)
    jsonl(out / "excluded.jsonl", excluded)
    report = {
        "version": settings["version"],
        "source": str(root),
        "settings": settings,
        "settings_hash": fingerprint(settings),
        "device": str(device),
        "limited_run": limit is not None,
        "sources": {
            "Express4D": info,
            "MMHead": mm_info,
            "KeyframeFace": {
                "status": "not_a_local_motion_dataset",
                "reason": "Local clone contains inference code and two generated keyframe examples, not the released captured trajectories",
            },
        },
        "excluded_count": len(excluded),
        "excluded_reasons": dict(Counter(row["reason"] for row in excluded)),
        "source_coverage": source_coverage(rows, excluded),
        "original_split_changes": dict(
            Counter(
                f"{row['dataset']}:{row['original_split']}->{row['split']}"
                for row in rows
                if row.get("original_split") and row["original_split"] != row["split"]
            )
        ),
        "validation": validate_manifest(
            out / "episodes.jsonl",
            workers=settings["validation_workers"],
            progress=progress,
        ),
        "supervision_limits": [
            "No self-report targets: summary-to-language alignment is not yet supervised.",
            "No measured actuator commands or gain targets were fabricated.",
            "PCA and strain are omitted; load with the calibrated rig and regenerate after rig correction.",
        ],
    }
    (out / "preparation.json").write_text(
        json.dumps(report, indent=2, allow_nan=False), encoding="utf-8"
    )
    return report
