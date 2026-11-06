"""Shared episode preparation, replay store and padded window batches.

Training and evaluation use one path: workers load episodes and causal labels,
the main process slices windows exactly as single-window training did, and
padded positions carry no supervision (every mask is False there).
"""

from __future__ import annotations
import sys
import tomllib
from pathlib import Path
import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, IterableDataset, get_worker_info
from .config import fingerprint
from .data import check_episode_rig, features_from_episode, replay_features
from .labels import causal_flags, labels_for_episode, stage_track
from .types import Episode, TrainMode

LABEL_KEYS = ("state", "state_valid", "forecast", "forecast_valid", "apex_censored")
ARRAY_KEYS = (
    "time",
    "valid",
    "realized",
    "display_targets",
    "display_valid",
    "trigger",
    "brain_response",
    "gain_targets",
    "gain_valid",
)
CONTROL_MODES = (TrainMode.CONTROL, TrainMode.REGULATION, TrainMode.JOINT)
INTENT_MODES = (TrainMode.REGULATION, TrainMode.JOINT)
REPORT_MODES = (TrainMode.ALIGNMENT, TrainMode.JOINT)
SENSING_MODES = (TrainMode.SENSING, TrainMode.JOINT)


def load_settings(path=None):
    """Throughput/schedule settings; never part of the configuration hash."""
    with Path(__file__).with_name("training.toml").open("rb") as f:
        settings = tomllib.load(f)
    if path:
        with Path(path).open("rb") as f:
            overrides = tomllib.load(f)
        for section, values in overrides.items():
            if section not in settings or set(values) - set(settings[section]):
                raise ValueError(f"Unknown training settings in {section}")
            settings[section].update(values)
    t, s = settings["throughput"], settings["schedule"]
    if t["workers"] < 0 or t["store_episodes"] < 1 or t["eval_windows"] < 1:
        raise ValueError("Invalid throughput settings")
    if s["checkpoint_minutes"] <= 0 or s["log_seconds"] <= 0:
        raise ValueError("Checkpoint and log intervals must be positive")
    return settings


def text_at(episode, time):
    text = ""
    for event in episode.text:
        if event["time"] > time:
            break
        text = event["text"] if event.get("revision", False) else text + event["text"]
    return text


def windows(episode, config, mode):
    n = len(episode.arrays["time"])
    size = config["model"]["window"]
    if mode in INTENT_MODES:
        size = config["training"]["regulation_ticks"] + round(
            config["runtime"]["brain_delay"] * 60
        )
    # No window receives text which arrived after its first tick.
    boundaries = {0, n}
    time = episode.arrays["time"]
    for e in episode.text:
        boundaries.add(min(n, int(torch.searchsorted(time, torch.tensor(e["time"])))))
    valid = episode.arrays["valid"]
    for i in range(1, n):
        if valid[i] != valid[i - 1]:
            boundaries.add(i)
    boundaries = sorted(boundaries)
    for begin, end in zip(boundaries, boundaries[1:]):
        if not valid[begin]:
            continue
        for start in range(begin, end, size):
            yield start, min(start + size, end)


class ReplayStore:
    """Replayed PCA/strain and stage tracks keyed by rig, plant/label settings and arrays."""

    def __init__(self, root, config, rig_hash):
        self.key = fingerprint(
            {
                "version": 1,
                "rig": rig_hash,
                "plant": config["plant"],
                "labels": config["labels"],
            }
        )
        self.root = Path(root) / self.key[:16]

    def path(self, key):
        return self.root / key[:2] / f"{key}.npz"

    def get(self, key, frames):
        path = self.path(key)
        if not path.is_file():
            return None
        with np.load(path, allow_pickle=False) as f:
            entry = {k: torch.from_numpy(f[k]) for k in f.files}
        if len(entry["stages"]) != frames:
            raise ValueError(f"Replay store entry {path} does not match its episode")
        return entry

    def put(self, key, arrays):
        path = self.path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.stem + ".tmp")
        with temporary.open("wb") as stream:
            np.savez(stream, **arrays)
        temporary.replace(path)

    def fill(self, dataset, rig, config, settings, log=print):
        """Replay every missing split episode once; later runs only read files."""
        missing, seen = [], set()
        for index, row in enumerate(dataset.rows):
            key = dataset.entry_key(row)
            if key not in seen and not self.path(key).is_file():
                missing.append(index)
            seen.add(key)
        if not missing:
            return 0
        # Similar lengths replay together, so little padding is simulated.
        missing.sort(key=lambda i: dataset.rows[i].get("frames", 0))
        size = settings["throughput"]["store_episodes"]
        pending, done = [], 0

        def flush():
            replay = [p for p in pending if p["realized"] is not None]
            if replay and rig is None:
                raise ValueError(
                    "Episode requires PCA/strain arrays or a calibrated FLAME rig"
                )
            if replay:
                realized = pad_sequence(
                    [torch.from_numpy(p["realized"]) for p in replay], batch_first=True
                )
                valid = pad_sequence(
                    [torch.from_numpy(p["valid"]) for p in replay], batch_first=True
                )
                with torch.no_grad():
                    pca, strain = replay_features(
                        realized, valid, rig, config, chunk=max(1, 4096 // len(replay))
                    )
                pca, strain = pca.cpu().numpy(), strain.cpu().numpy()
                for i, p in enumerate(replay):
                    n = len(p["valid"])
                    p["entry"]["pca"], p["entry"]["strain"] = pca[i, :n], strain[i, :n]
            for p in pending:
                self.put(p["key"], p["entry"])
            pending.clear()

        loader = episode_loader(
            dataset, missing, store_item, (config,), settings["throughput"]["workers"]
        )
        for k, item in loader:
            item["key"] = dataset.entry_key(dataset.rows[missing[k]])
            pending.append(item)
            if len(pending) == size:
                done += len(pending)
                flush()
                log(f"replay store: {done}/{len(missing)} episodes")
        done += len(pending)
        flush()
        return done

    def flag_rates(self, dataset):
        """Training-split flag positives and known counts (positive-weight inputs)."""
        summary = (
            self.root
            / "summaries"
            / (
                fingerprint([dataset.fingerprint, [r["id"] for r in dataset.rows]])
                + ".pt"
            )
        )
        if summary.is_file():
            return torch.load(summary, weights_only=True)
        positives = torch.zeros(12, dtype=torch.int64)
        count = torch.zeros(12, dtype=torch.int64)
        for row in dataset.rows:
            with np.load(self.path(dataset.entry_key(row)), allow_pickle=False) as f:
                positives += torch.from_numpy(f["flag_positives"])
                count += torch.from_numpy(f["flag_known"])
        summary.parent.mkdir(parents=True, exist_ok=True)
        torch.save((positives, count), summary)
        return positives, count


def store_item(episode, config):
    """Worker: the sequential stage machine and flag counts of one episode."""
    a = episode.arrays
    stages, known = stage_track(a["realized"], config, a["valid"])
    flags, flags_known = causal_flags(a["realized"], config, a["valid"])
    replay = not ("pca" in a and "strain" in a)
    return {
        "realized": a["realized"].numpy() if replay else None,
        "valid": a["valid"].numpy(),
        "entry": {
            "stages": stages.numpy().astype(np.int8),
            "stage_known": known.numpy(),
            "flag_positives": (flags & flags_known).sum(0).numpy(),
            "flag_known": flags_known.sum(0).numpy(),
        },
    }


def prepare_dataset(dataset, system, settings, log=None):
    """Fill and attach the replay store for this system's rig and configuration."""
    rig = system.plant.geometry
    store = ReplayStore(
        settings["throughput"]["store"],
        system.config,
        rig.rig_hash if rig is not None else None,
    )
    store.fill(
        dataset,
        rig,
        system.config,
        settings,
        log or (lambda message: print(message, file=sys.stderr, flush=True)),
    )
    dataset.attach_store(store)
    return store


def prepare_episode(episode, config, mode, rig_hash, labels_needed):
    """Worker: features, causal labels and window bounds of one episode (NumPy)."""
    check_episode_rig(episode, rig_hash)
    a = episode.arrays
    features = features_from_episode(episode, None, config)
    labels = None
    if labels_needed:
        d = episode.derived
        stages = (d["stages"], d["stage_known"]) if "stages" in d else None
        labels = labels_for_episode(a["realized"], config, a["valid"], stages)
        labels = {k: v.numpy() for k, v in labels.items()}
    return {
        "id": episode.identifier,
        "split": episode.split,
        "arrays": {k: a[k].numpy() for k in ARRAY_KEYS if k in a},
        "text": episode.text,
        "reports": episode.self_reports,
        "features": features.numpy(),
        "labels": labels,
        "windows": list(windows(episode, config, mode)),
    }


def restore(item):
    episode = Episode(
        item["id"],
        item["split"],
        {k: torch.from_numpy(v) for k, v in item["arrays"].items()},
        item["text"],
        item["reports"],
        {},
    )
    labels = item["labels"]
    if labels is not None:
        labels = {k: torch.from_numpy(v) for k, v in labels.items()}
    return episode, torch.from_numpy(item["features"]), labels


class EpisodeStream(IterableDataset):
    """Positions are dealt round-robin to workers, so arrival keeps their order."""

    def __init__(self, dataset, positions, function, arguments):
        self.dataset = dataset
        self.positions = list(positions)
        self.function = function
        self.arguments = arguments

    def __iter__(self):
        info = get_worker_info()
        indices = range(len(self.positions))
        if info is not None:
            indices = indices[info.id :: info.num_workers]
        for k in indices:
            yield k, self.function(self.dataset[self.positions[k]], *self.arguments)


def _keep(item):
    return item


def _single_thread(_):
    torch.set_num_threads(1)


def episode_loader(dataset, positions, function, arguments, workers):
    """Yield (k, item) for ``positions[k]`` in order, prepared by worker processes."""
    positions = list(positions)
    workers = min(workers, len(positions))
    loader = DataLoader(
        EpisodeStream(dataset, positions, function, arguments),
        batch_size=None,
        num_workers=workers,
        collate_fn=_keep,
        prefetch_factor=16 if workers else None,
        worker_init_fn=_single_thread if workers else None,
        persistent_workers=False,
    )
    for expected, (k, item) in enumerate(loader):
        if k != expected:
            raise RuntimeError("Episode loader returned episodes out of order")
        yield k, item


def prepare_window(episode, features, labels, start, end, mode, config):
    """One window's model inputs and targets, matching single-window training."""
    a = episode.arrays
    length = end - start
    if length <= 0:
        raise ValueError("Empty training window")
    valid = a["valid"][start:end]
    w = {
        "id": episode.identifier,
        "start": start,
        "length": length,
        "f": features[start:end].float(),
        "time": a["time"][start:end].float(),
        "valid": valid,
        "text": text_at(episode, float(a["time"][start])),
        "usable": True,
    }
    if labels is not None:
        w.update({k: labels[k][start:end] for k in LABEL_KEYS})
    if mode in SENSING_MODES:
        target = torch.zeros(length, 99)
        next_valid = torch.zeros(length, dtype=torch.bool)
        last = min(end, len(features) - 1)
        if last > start:
            target[: last - start] = torch.cat(
                (
                    a["realized"][start + 1 : last + 1],
                    features[start + 1 : last + 1, 153:],
                ),
                -1,
            )
            next_valid[: last - start] = (
                a["valid"][start:last] & a["valid"][start + 1 : last + 1]
            )
        w.update(next_target=target, next_valid=next_valid)
    if mode in INTENT_MODES:
        delay = round(config["runtime"]["brain_delay"] * 60)
        if "brain_response" in a:
            responses = torch.nonzero(a["brain_response"][start:end]).flatten()
            if len(responses):
                delay = int(responses[0])
        w["delay"] = delay
        if "gain_targets" in a:
            w["gain_targets"] = a["gain_targets"][start:end].float()
            w["gain_mask"] = valid & a.get("gain_valid", a["valid"])[start:end].bool()
    if mode in CONTROL_MODES:
        w["realized"] = a["realized"][start:end]
        w["velocity"] = w["f"][0, 51:102]
        target = a.get("display_targets")
        if target is not None:
            # command at t advances the plant to t+1. Never compare it to t.
            display = target.new_zeros(length, 51)
            reg_valid = torch.zeros(length, dtype=torch.bool)
            available = min(end, len(target) - 1) - start
            if available > 0:
                display[:available] = target[start + 1 : start + 1 + available]
                display_valid = a.get("display_valid", a["valid"])
                reg_valid[:available] = (
                    valid[:available]
                    & a["valid"][start + 1 : start + 1 + available]
                    & display_valid[start + 1 : start + 1 + available].bool()
                )
            if mode in INTENT_MODES:
                # Exactly the two seconds following a brain response are supervised.
                reg_valid[: w["delay"]] = False
                reg_valid[w["delay"] + config["training"]["regulation_ticks"] :] = False
            w.update(display=display, reg_valid=reg_valid)
            if "trigger" in a:
                w["trigger"] = a["trigger"][start:end]
        if mode != TrainMode.JOINT:
            w["usable"] = bool(
                w.get("reg_valid", torch.zeros(1, dtype=torch.bool)).any()
            )
    if mode in REPORT_MODES:
        in_window = [
            r
            for r in episode.self_reports
            if float(a["time"][start]) <= r["time"] <= float(a["time"][end - 1])
        ]
        w["report_count"] = len(in_window)
        reports = []
        for report in in_window:
            tick = (
                int(
                    torch.searchsorted(
                        a["time"],
                        torch.tensor(report["time"], dtype=a["time"].dtype),
                        right=True,
                    )
                )
                - start
            )
            if tick > 0:
                reports.append((tick, text_at(episode, report["time"]), report["text"]))
        w["reports"] = reports
        if mode == TrainMode.ALIGNMENT:
            w["usable"] = bool(reports)
    return w


def collate(windows, device):
    """Right-pad windows to one batch; padded ticks are invalid and unsupervised."""
    lengths = [w["length"] for w in windows]
    t = max(lengths)

    def padded(key):
        rows = [w.get(key) for w in windows]
        present = next((r for r in rows if r is not None), None)
        if present is None:
            return None
        rows = [
            r
            if r is not None
            else torch.zeros((n, *present.shape[1:]), dtype=present.dtype)
            for r, n in zip(rows, lengths)
        ]
        return pad_sequence(rows, batch_first=True).to(device, non_blocking=True)

    time = pad_sequence(
        [
            torch.cat((w["time"], w["time"][-1] + torch.arange(1, t - n + 1) / 60))
            for w, n in zip(windows, lengths)
        ],
        batch_first=True,
    )
    batch = {
        "ids": [w["id"] for w in windows],
        "texts": [w["text"] for w in windows],
        "reports": [w.get("reports", []) for w in windows],
        "time": time.to(device, non_blocking=True),
        "usable": torch.tensor([w["usable"] for w in windows], device=device),
        "report_count": sum(w.get("report_count", 0) for w in windows),
    }
    keys = (
        "f",
        "valid",
        "next_target",
        "next_valid",
        "realized",
        "display",
        "reg_valid",
        "trigger",
        "gain_targets",
        "gain_mask",
        *LABEL_KEYS,
    )
    for key in keys:
        value = padded(key)
        if value is not None:
            batch[key] = value
    if "velocity" in windows[0]:
        batch["velocity"] = torch.stack([w["velocity"] for w in windows]).to(device)
    if "delay" in windows[0]:
        batch["delay"] = torch.tensor([w["delay"] for w in windows], device=device)
    for key, flag in (("display", "has_display"), ("gain_targets", "has_gain")):
        batch[flag] = torch.tensor([key in w for w in windows], device=device)
    return batch


def window_stream(dataset, positions, config, mode, rig_hash, labels_needed, workers):
    """Yield (k, window index, window inputs) for dataset episode ``positions[k]``."""
    loader = episode_loader(
        dataset,
        positions,
        prepare_episode,
        (config, mode, rig_hash, labels_needed),
        workers,
    )
    for k, item in loader:
        episode, features, labels = restore(item)
        for index, (start, end) in enumerate(item["windows"]):
            yield k, index, (episode, features, labels, start, end)
