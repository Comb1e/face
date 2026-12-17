"""User-prepared episodes; this package does not capture or collect participants."""

from __future__ import annotations
from pathlib import Path
import json
import numpy as np
import torch
from torch.utils.data import Dataset
from .config import CONTROLS, fingerprint, file_fingerprint
from .types import Episode


class EpisodeDataset(Dataset):
    """JSONL: id, split, arrays (.npz), text [{time,text}], optional self_reports.

    Arrays: time [T], realized [T,51]. Optional observed, commands,
    display_targets [T,51], pca [T,32], strain [T,16], valid [T],
    gain_targets [T,12], trigger [T], brain_response [T]. Named control_order
    in the manifest may remap imported channels; unnamed arrays must be canonical.
    """

    def __init__(self, manifest, split="train"):
        self.path = Path(manifest).resolve()
        rows = [
            json.loads(x)
            for x in self.path.read_text(encoding="utf-8").splitlines()
            if x.strip()
        ]
        ids = [r["id"] for r in rows]
        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate episode IDs")
        # A grouping ID appearing across splits is a concrete leakage error.
        for key in ("source_motion_id", "participant_id", "scenario_family"):
            groups = {}
            for row in rows:
                if key in row:
                    group = str(row[key])
                    groups.setdefault(group, set()).add(row["split"])
            if any(len(s) > 1 for s in groups.values()):
                raise ValueError(f"{key} crosses dataset splits")
        self.rows = [r for r in rows if split is None or r["split"] == split]
        self.array_hashes = {
            row["arrays"]: file_fingerprint(self.path.parent / row["arrays"])
            for row in rows
        }
        self.fingerprint = fingerprint({"rows": rows, "arrays": self.array_hashes})
        self.store = None

    def entry_key(self, row):
        return self.array_hashes[row["arrays"]]

    def attach_store(self, store):
        """Episodes then carry stored replay features and stage tracks when present."""
        self.store = store

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        with np.load(self.path.parent / row["arrays"], allow_pickle=False) as f:
            fields = {
                "time",
                "realized",
                "observed",
                "commands",
                "display_targets",
                "pca",
                "strain",
                "valid",
                "gain_targets",
                "trigger",
                "brain_response",
                "display_valid",
                "gain_valid",
            }
            arrays = {k: torch.from_numpy(f[k].copy()) for k in f.files if k in fields}
        if "time" not in arrays or "realized" not in arrays:
            raise ValueError("Episode requires time and realized arrays")
        n = len(arrays["time"])
        if (
            n < 2
            or not torch.isfinite(arrays["time"]).all()
            or not torch.allclose(
                arrays["time"][1:] - arrays["time"][:-1],
                torch.full((n - 1,), 1 / 60, dtype=arrays["time"].dtype),
                atol=1e-5,
                rtol=1e-4,
            )
        ):
            raise ValueError(
                "Episodes must be uniformly sampled at 60 Hz; resample before loading"
            )
        order = row.get("control_order", CONTROLS)
        if len(order) != len(set(order)) or set(CONTROLS) - set(order):
            raise ValueError("Invalid or missing named controls")
        permutation = [list(order).index(name) for name in CONTROLS]
        for key in ("realized", "observed", "commands", "display_targets"):
            if key in arrays:
                x = arrays[key]
                if x.shape != (n, len(order)):
                    raise ValueError(f"{key} shape mismatch")
                arrays[key] = x[:, permutation].float()
                if (
                    not torch.isfinite(arrays[key]).all()
                    or (arrays[key] < 0).any()
                    or (arrays[key] > 1).any()
                ):
                    raise ValueError(f"{key} must be finite in [0,1]")
        for key, width in (("pca", 32), ("strain", 16), ("gain_targets", 12)):
            if key in arrays and (
                arrays[key].shape != (n, width) or not torch.isfinite(arrays[key]).all()
            ):
                raise ValueError(f"{key} shape/finite check failed")
        arrays["valid"] = arrays.get("valid", torch.ones(n, dtype=torch.bool)).bool()
        if arrays["valid"].shape != (n,):
            raise ValueError("valid must be [T]")
        for key in ("trigger", "brain_response", "display_valid", "gain_valid"):
            if key in arrays and arrays[key].shape != (n,):
                raise ValueError(f"{key} must be [T]")
        text = sorted(row.get("text", []), key=lambda e: e["time"])
        reports = sorted(row.get("self_reports", []), key=lambda e: e["time"])
        for e in text + reports:
            if not isinstance(e["text"], str) or not np.isfinite(e["time"]):
                raise ValueError("Invalid text event")
        for report in reports:
            if not report["text"].strip() or not float(arrays["time"][0]) <= report[
                "time"
            ] <= float(arrays["time"][-1]):
                raise ValueError(
                    "Self-report requires nonempty text and an in-episode timestamp"
                )
            tick = (
                int(
                    torch.searchsorted(
                        arrays["time"],
                        torch.tensor(report["time"], dtype=arrays["time"].dtype),
                        right=True,
                    )
                )
                - 1
            )
            if not arrays["valid"][tick]:
                raise ValueError(
                    "Self-report timestamp falls in an invalid observation gap"
                )
        derived = {}
        if self.store is not None:
            derived = self.store.get(self.entry_key(row), n) or {}
        return Episode(row["id"], row["split"], arrays, text, reports, row, derived)


class TextFeatureCache:
    def __init__(self, root, identity):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.identity = identity

    def key(self, ids, attention_mask, positions=None):
        return fingerprint(
            {
                "identity": self.identity,
                "token_ids": ids.tolist(),
                "mask": attention_mask.tolist(),
                "positions": positions.tolist() if positions is not None else None,
            }
        )

    def get(self, key):
        path = self.root / (key + ".pt")
        return (
            torch.load(path, map_location="cpu", weights_only=True)
            if path.is_file()
            else None
        )

    def put(self, key, hidden):
        path = self.root / (key + ".pt")
        temporary = path.with_suffix(".tmp")
        torch.save(hidden.detach().cpu().to(torch.bfloat16), temporary)
        temporary.replace(path)


def replay_vertices(realized, valid, rig, config):
    """Causal realized-control replay shared by features and annotation previews."""
    for vertices in replay_batch(realized[None], valid[None], rig, config):
        yield vertices


def replay_batch(realized, valid, rig, config):
    """Replay [B,T,51] trajectories together; yields [B,5023,3] per tick.

    Each row's tissue state restarts after its own invalid frames.
    """
    from .dynamics import oscillator_step
    from .types import OscillatorState

    device = rig.neutral.device
    realized, valid = realized.to(device), valid.to(device).bool()
    z = rig.neutral.new_zeros(len(realized), *rig.neutral.shape)
    state = OscillatorState(z, z.clone())
    freq = torch.tensor(config["plant"]["patch_frequency_hz"], device=device)[
        rig.patch_ids.clamp_min(0)
    ]
    skin = (rig.patch_ids >= 0)[None, :, None]
    for t in range(realized.shape[1]):
        if t:
            keep = valid[:, t - 1, None, None]
            state = OscillatorState(
                torch.where(keep, state.position, 0),
                torch.where(keep, state.velocity, 0),
            )
        blend = rig.blend(realized[:, t])
        state = oscillator_step(
            state,
            blend - rig.neutral,
            freq[None, :, None],
            config["plant"]["patch_damping"],
            1 / 60,
        )
        yield rig.neutral + torch.where(skin, state.position, blend - rig.neutral)


def replay_features(realized, valid, rig, config, chunk=64):
    """Batched PCA/strain of replayed [B,T,51] trajectories: [B,T,32], [B,T,16]."""
    b = len(realized)
    pca, strain, pending = [], [], []

    def flush():
        p, s = rig.features(torch.stack(pending, 1).flatten(0, 1))
        pca.append(p.reshape(b, -1, p.shape[-1]))
        strain.append(s.reshape(b, -1, s.shape[-1]))
        pending.clear()

    for vertices in replay_batch(realized, valid, rig, config):
        pending.append(vertices)
        if len(pending) == chunk:
            flush()
    if pending:
        flush()
    return torch.cat(pca, 1), torch.cat(strain, 1)


def check_episode_rig(episode, rig_hash):
    retarget_rig = episode.metadata.get("retarget_rig_sha256")
    if retarget_rig and rig_hash is not None and retarget_rig != rig_hash:
        raise ValueError(
            "Retargeted episode rig changed; rerun face prepare-data with the corrected/calibrated rig"
        )
    report_rig = episode.metadata.get("self_report_rig_sha256")
    if report_rig and rig_hash is not None and report_rig != rig_hash:
        raise ValueError(
            "Self-report preview rig changed; re-review the observer labels"
        )


def features_from_episode(episode, rig, config):
    """Missing geometry/commands remain explicit; callers mask unsupported losses.

    Replay features come from the arrays, then a rig-keyed replay store, then a
    fresh replay through ``rig``.
    """
    check_episode_rig(episode, rig.rig_hash if rig is not None else None)
    a = episode.arrays
    realized = a["realized"]
    observed = a.get("observed", realized)
    if "pca" in a and "strain" in a:
        pca, strain = a["pca"].float(), a["strain"].float()
    elif "pca" in episode.derived:
        pca, strain = episode.derived["pca"], episode.derived["strain"]
    elif rig is not None:
        # Replay realized trajectories through tissue dynamics, never actuator commands.
        pca, strain = replay_features(realized[None], a["valid"][None], rig, config)
        pca, strain = pca[0].to(realized.device), strain[0].to(realized.device)
    else:
        raise ValueError("Episode requires PCA/strain arrays or a calibrated FLAME rig")
    velocity = torch.cat(
        (torch.zeros_like(observed[:1]), (observed[1:] - observed[:-1]) * 60)
    )
    velocity[~a["valid"]] = 0
    velocity[1:][~a["valid"][:-1]] = 0
    commands = a.get("commands")
    if commands is None:
        # Unknown command inputs are explicitly recorded in metadata, never used as
        # zero command targets or inferred from a human's observed facial motion.
        commands = torch.zeros_like(realized)
        episode.metadata["command_history_available"] = False
    else:
        episode.metadata["command_history_available"] = True
    previous = torch.cat((torch.zeros_like(commands[:1]), commands[:-1]))
    return torch.cat((observed, velocity, previous, pca, strain), -1)
