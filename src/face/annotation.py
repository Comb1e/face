"""Human causal-prefix labeling; no generated text is promoted into supervision."""

from collections import Counter, defaultdict, deque
from datetime import datetime, timezone
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path
import tomllib

import numpy as np
import torch

from .config import GROUPS, file_fingerprint, fingerprint
from .data import EpisodeDataset, replay_vertices
from .geometry import RigGeometry
from .training import TrainMode, windows


def read_jsonl(path):
    return [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def write_jsonl(path, rows):
    with Path(path).open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def settings_from_file():
    return tomllib.loads(Path(__file__).with_name("annotation.toml").read_text())


def prepare_queue(manifest, rig_path, out, config, *, tasks_per_dataset=None):
    torch.set_num_threads(min(4, torch.get_num_threads()))
    out, manifest = Path(out).resolve(), Path(manifest).resolve()
    if out.exists():
        raise FileExistsError(f"Use a new annotation directory: {out}")
    settings = settings_from_file()
    count = (
        settings["tasks_per_dataset"]
        if tasks_per_dataset is None
        else tasks_per_dataset
    )
    if count < 1:
        raise ValueError("Task count must be positive")
    rig = RigGeometry(rig_path)
    dataset = EpisodeDataset(manifest, split=None)
    candidates = defaultdict(lambda: defaultdict(deque))
    # Rank clips independently of directory iteration and avoid caption exposure.
    order = sorted(
        range(len(dataset)),
        key=lambda i: fingerprint([settings["seed"], dataset.rows[i]["id"]]),
    )
    for i in order:
        row = dataset.rows[i]
        if row["split"] not in settings["splits"]:
            continue
        episode = dataset[i]
        if episode.metadata.get("retarget_rig_sha256", rig.rig_hash) != rig.rig_hash:
            raise ValueError(
                "Retargeted episode rig changed; regenerate data before labeling"
            )
        # Select a complete real training window, so reports are never orphaned
        # by text/validity boundaries or non-overlapping trunk window boundaries.
        available = [
            (a, b)
            for a, b in windows(episode, config, TrainMode.ALIGNMENT)
            if b - a == config["model"]["window"]
        ]
        if not available:
            continue
        selection = int(fingerprint([settings["seed"], row["id"], "window"]), 16) % len(
            available
        )
        begin, end = available[selection]
        last = episode.arrays.get("observed", episode.arrays["realized"])[
            end - 1
        ].numpy()
        strengths = [float(last[list(ids)].mean()) for ids in GROUPS]
        bucket = (
            int(np.argmax(strengths))
            if max(strengths) >= config["labels"]["group_on"]
            else -1
        )
        array_path = (manifest.parent / row["arrays"]).resolve()
        array_hash = file_fingerprint(array_path)
        task = {
            "task_id": fingerprint([row["id"], end - 1, array_hash, rig.rig_hash])[:24],
            "episode_id": row["id"],
            "split": row["split"],
            "dataset": row.get("dataset", "unknown"),
            "frame": end - 1,
            "time": float(episode.arrays["time"][end - 1]),
            "context_start_frame": begin,
            "context_start_time": float(episode.arrays["time"][begin]),
            "arrays": str(array_path),
            "array_sha256": array_hash,
            "activity_group": bucket,
        }
        candidates[(task["dataset"], task["split"])][bucket].append(task)
    selected, shortages = [], []
    datasets = sorted({key[0] for key in candidates})
    for source in datasets:
        quotas = [int(count * w) for w in settings["split_weights"]]
        quotas[0] += count - sum(quotas)
        for split, quota in zip(settings["splits"], quotas):
            groups = candidates[(source, split)]
            picked = []
            while len(picked) < quota and any(groups.values()):
                for group in sorted(groups):
                    if groups[group] and len(picked) < quota:
                        picked.append(groups[group].popleft())
            selected.extend(picked)
            if len(picked) < quota:
                shortages.append(
                    {
                        "dataset": source,
                        "split": split,
                        "requested": quota,
                        "available": len(picked),
                    }
                )
    if not selected:
        raise ValueError("No complete valid alignment windows")
    out.mkdir(parents=True)
    write_jsonl(out / "tasks.jsonl", selected)
    metadata = {
        "version": 1,
        "manifest": str(manifest),
        "manifest_sha256": file_fingerprint(manifest),
        "rig": str(Path(rig_path).resolve()),
        "rig_sha256": rig.rig_hash,
        "config_hash": fingerprint(config),
        "settings": settings,
        "tasks": len(selected),
        "tasks_sha256": file_fingerprint(out / "tasks.jsonl"),
        "splits": dict(Counter(t["split"] for t in selected)),
        "shortages": shortages,
        "provenance": "Pending human-observer descriptions of visible causal prefixes; not participant feelings or recorded subjective self-report",
    }
    (out / "queue.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    (out / "README.txt").write_text(
        "Run from the project: python -m face label-reports --queue " + str(out) + "\n"
        "Open http://127.0.0.1:8765 . Enter a reviewer alias. Watch ONLY the supplied prefix.\n"
        "Write one short first-person description of visible CURRENT facial state, optionally its change within this prefix.\n"
        "Do not infer feelings, causes, intentions, future motion, teeth or tongue. MMHead gaze is canonicalized: omit gaze.\n"
        "Skip ambiguous/unnatural tracking. Save only labels you reviewed. No auto-generated suggestions are provided.\n"
        "Stop the server with Ctrl+C. Responses persist in responses.jsonl; resuming preserves them.\n"
        "Then: python -m face import-reports --queue "
        + str(out)
        + " --out data/alignment-reviewed\n"
        "Only accepted human-written responses enter self_reports. Test/validation labels remain held out.\n",
        encoding="utf-8",
    )
    return metadata


def load_queue(path, config):
    path = Path(path).resolve()
    meta = json.loads((path / "queue.json").read_text())
    for file, expected in [
        (meta["manifest"], meta["manifest_sha256"]),
        (meta["rig"], meta["rig_sha256"]),
        (path / "tasks.jsonl", meta["tasks_sha256"]),
    ]:
        if file_fingerprint(file) != expected:
            raise ValueError(f"Annotation source changed: {file}")
    if meta["config_hash"] != fingerprint(config):
        raise ValueError("Annotation configuration changed")
    return meta, read_jsonl(path / "tasks.jsonl")


def responses(path, tasks):
    file = Path(path) / "responses.jsonl"
    known = {task["task_id"] for task in tasks}
    result = {}
    if file.exists():
        for row in read_jsonl(file):
            if row["task_id"] not in known:
                raise ValueError("Unknown task in responses")
            result[row["task_id"]] = row
    return result


def validate_response(row, task, token_count):
    if row.get("status") not in {"accepted", "skipped"}:
        raise ValueError("Response status must be accepted or skipped")
    if not isinstance(row.get("annotator"), str) or not row["annotator"].strip():
        raise ValueError("Enter a reviewer alias")
    if not isinstance(row.get("text", ""), str):
        raise ValueError("Report text must be a string")
    if row.get("status") == "accepted":
        if row.get("reviewed_prefix") is not True:
            raise ValueError("Confirm review of the causal prefix")
        if not isinstance(row.get("text"), str) or not row["text"].strip():
            raise ValueError("Accepted responses require human-written text")
        if token_count(row["text"]) > 64:
            raise ValueError("Keep the report within 64 Qwen tokens, including EOS")
    return {
        "task_id": task["task_id"],
        "status": row["status"],
        "annotator": row["annotator"].strip(),
        "text": row.get("text", "").strip(),
        "reviewed_prefix": row.get("reviewed_prefix", False),
        "reviewed_at": row.get("reviewed_at") or datetime.now(timezone.utc).isoformat(),
    }


def token_counter(config):
    from transformers import AutoTokenizer

    m = config["model"]
    tokenizer = AutoTokenizer.from_pretrained(
        m["checkpoint"], revision=m["revision"], local_files_only=True
    )
    return lambda text: len(
        tokenizer.encode(text + tokenizer.eos_token, add_special_tokens=False)
    )


def preview_task(task, rig, config):
    if file_fingerprint(task["arrays"]) != task["array_sha256"]:
        raise ValueError("Episode arrays changed since queue creation")
    with np.load(task["arrays"], allow_pickle=False) as source:
        # Slice before any replay; future samples never enter the preview pipeline.
        realized = torch.from_numpy(source["realized"][: task["frame"] + 1].copy())
        valid = (
            torch.from_numpy(source["valid"][: task["frame"] + 1].copy()).bool()
            if "valid" in source
            else torch.ones(len(realized), dtype=torch.bool)
        )
    begin, end = task["context_start_frame"], task["frame"] + 1
    if begin < 0 or end > len(realized) or not valid[begin:end].all():
        raise ValueError("Annotation prefix no longer has valid observations")
    stride = max(1, 60 // settings_from_file()["preview_hz"])
    frames = set(range(begin, end, stride)) | {end - 1}
    vertices = []
    with torch.no_grad():
        for t, v in enumerate(replay_vertices(realized, valid, rig, config)):
            if t in frames:
                vertices.append(v[0].numpy().round(6).tolist())
    return {
        "vertices": vertices,
        "faces": rig.faces.tolist(),
        "times": [task["time"] + (t - task["frame"]) / 60 for t in sorted(frames)],
        "hz": settings_from_file()["preview_hz"],
        "time": task["time"],
        "context_start_time": task["context_start_time"],
        "dataset": task["dataset"],
    }


def serve_queue(path, config, port=None):
    path = Path(path).resolve()
    meta, tasks = load_queue(path, config)
    rig = RigGeometry(meta["rig"])
    torch.set_num_threads(min(4, torch.get_num_threads()))
    by_id = {t["task_id"]: t for t in tasks}
    count_tokens = token_counter(config)
    cached_preview = lru_cache(maxsize=2)(
        lambda task_id: preview_task(by_id[task_id], rig, config)
    )

    class Handler(BaseHTTPRequestHandler):
        def send(self, status, content, kind="application/json"):
            raw = (
                content.encode()
                if isinstance(content, str)
                else json.dumps(content, allow_nan=False).encode()
            )
            self.send_response(status)
            self.send_header("Content-Type", kind + "; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            try:
                if self.path == "/":
                    self.send(
                        200,
                        Path(__file__)
                        .with_name("annotation.html")
                        .read_text(encoding="utf-8"),
                        "text/html",
                    )
                elif self.path == "/mesh.js":
                    self.send(
                        200, Path(__file__).with_name("mesh.js").read_text(encoding="utf-8"),
                        "text/javascript",
                    )
                elif self.path == "/tasks":
                    saved = responses(path, tasks)
                    self.send(
                        200,
                        [
                            {k: t[k] for k in ("task_id", "split", "dataset", "time")}
                            | {"response": saved.get(t["task_id"])}
                            for t in tasks
                        ],
                    )
                elif self.path.startswith("/preview/") and self.path[9:] in by_id:
                    self.send(200, cached_preview(self.path[9:]))
                else:
                    self.send(404, {"error": "Unknown resource"})
            except (ValueError, KeyError, OSError) as error:
                self.send(400, {"error": str(error)})

        def do_POST(self):
            try:
                if self.path != "/response":
                    self.send(404, {"error": "Unknown resource"})
                    return
                origin = self.headers.get("Origin")
                if origin and origin != "http://" + self.headers.get("Host", ""):
                    raise ValueError("Use the local labeling page")
                size = int(self.headers.get("Content-Length", 0))
                if not 0 < size <= 8192:
                    raise ValueError("Invalid response size")
                row = json.loads(self.rfile.read(size))
                accepted = validate_response(row, by_id[row["task_id"]], count_tokens)
                with (path / "responses.jsonl").open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(accepted, ensure_ascii=False) + "\n")
                    stream.flush()
                self.send(200, accepted)
            except (ValueError, KeyError, OSError) as error:
                self.send(400, {"error": str(error)})

        def log_message(self, *args):
            pass

    port = port or meta["settings"]["port"]
    server = HTTPServer(("127.0.0.1", port), Handler)
    print(
        f"Label at http://127.0.0.1:{server.server_port} ; Ctrl+C stops. No training is running.",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def import_reports(path, out, config, *, count_tokens=None):
    path, out = Path(path).resolve(), Path(out).resolve()
    if out.exists():
        raise FileExistsError(f"Use a new output directory: {out}")
    meta, tasks = load_queue(path, config)
    saved = responses(path, tasks)
    reports = defaultdict(list)
    counter = count_tokens or token_counter(config)
    for task in tasks:
        row = saved.get(task["task_id"])
        if not row:
            continue
        row = validate_response(row, task, counter)
        if row["status"] != "accepted":
            continue
        if file_fingerprint(task["arrays"]) != task["array_sha256"]:
            raise ValueError("Episode arrays changed since labeling")
        reports[task["episode_id"]].append(
            {
                "time": task["time"],
                "text": row["text"],
                "provenance": "human_observer_causal_prefix",
                "task_id": task["task_id"],
                "annotator": row["annotator"],
                "reviewed_at": row["reviewed_at"],
                "context_start_time": task["context_start_time"],
                "rig_sha256": meta["rig_sha256"],
                "array_sha256": task["array_sha256"],
            }
        )
    if not reports:
        raise ValueError(
            "No accepted human reports; pending/skipped tasks cannot supervise alignment"
        )
    source = Path(meta["manifest"])
    rows, aligned = read_jsonl(source), []
    for row in rows:
        row["arrays"] = os.path.relpath(
            (source.parent / row["arrays"]).resolve(), out
        ).replace("\\", "/")
        if row["id"] in reports:
            existing = row.get("self_reports", [])
            if any(
                r.get("task_id") in {t["task_id"] for t in reports[row["id"]]}
                for r in existing
            ):
                raise ValueError("Report task already imported")
            row["self_reports"] = sorted(
                existing + reports[row["id"]], key=lambda r: r["time"]
            )
            row.setdefault("supervision", {})["self_reports"] = True
            row["self_report_rig_sha256"] = meta["rig_sha256"]
        if row.get("self_reports"):
            aligned.append(row)
    out.mkdir(parents=True)
    write_jsonl(out / "episodes.jsonl", rows)
    write_jsonl(out / "alignment_episodes.jsonl", aligned)
    report = {
        "human_reports": sum(map(len, reports.values())),
        "alignment_episodes": len(aligned),
        "splits": dict(Counter(row["split"] for row in aligned)),
        "rig_sha256": meta["rig_sha256"],
        "queue_sha256": meta["tasks_sha256"],
        "source_manifest_sha256": meta["manifest_sha256"],
        "limitation": "Observer descriptions supervise visible-state narration; participant subjective reports remain unavailable",
    }
    (out / "import.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
