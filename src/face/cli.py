from __future__ import annotations
import argparse
import importlib.metadata
import json
from pathlib import Path
import sys
import numpy as np
import torch
from .config import load_config, CONTROLS, fingerprint


def emit(value):
    print(json.dumps(value, indent=2, default=str))


def doctor(args, config):
    packages = {}
    for name in ("torch", "transformers", "peft", "numpy", "scipy", "safetensors"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = "missing"
    from huggingface_hub import try_to_load_from_cache

    model = config["model"]
    cached = try_to_load_from_cache(
        model["checkpoint"], "model.safetensors", revision=model["revision"]
    )
    rig_status = None
    if args.rig:
        try:
            from .validation import validate_rig

            rig_status = validate_rig(args.rig, config)
        except (ValueError, FileNotFoundError, OSError, KeyError) as error:
            rig_status = {"error": str(error), "ready": False}
    emit(
        {
            "python": sys.version.split()[0],
            "packages": packages,
            "cuda": torch.cuda.is_available(),
            "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
            "qwen_revision": model["revision"],
            "qwen_cached": isinstance(cached, str),
            "rig": str(args.rig) if args.rig else None,
            "rig_exists": bool(args.rig and Path(args.rig).is_file()),
            "geometry_status": rig_status
            or "requires local FLAME research model, 68-landmark embedding, masks and calibrated rig",
            "config_hash": fingerprint(config),
        }
    )


def build_system(args, config, *, qwen=True):
    from .geometry import RigGeometry
    from .training import ResearchSystem
    from .qwen import QwenBridge

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    rig = RigGeometry(args.rig).to(device) if getattr(args, "rig", None) else None
    bridge = (
        QwenBridge(
            config,
            device=device,
            local_files_only=args.offline,
            cache_dir=Path(".cache") / "text",
        )
        if qwen
        else None
    )
    return ResearchSystem(config, bridge, rig).to(device)


def simulate(args, config):
    from .dynamics import ActuationPlant
    from .geometry import RigGeometry
    from .types import OscillatorState

    if args.seconds <= 0 or round(args.seconds * 60) < 1:
        raise ValueError("--seconds must cover at least one 60 Hz tick")
    command = torch.zeros(1, 51)
    for item in args.controls:
        name, value = item.split("=", 1)
        if name not in CONTROLS:
            raise ValueError(f"Unknown control {name}")
        value = float(value)
        if not 0 <= value <= 1:
            raise ValueError("Manual controls must be in [0,1]")
        command[0, CONTROLS.index(name)] = value
    if args.actuator_only:
        plant = ActuationPlant(config)
        state = OscillatorState(torch.zeros_like(command), torch.zeros_like(command))
        frames = []
        for _ in range(round(args.seconds * 60)):
            state = plant.actuator_step_only(command, state)
            frames.append(state.position[0].detach().numpy())
        arrays = {
            "realized": np.stack(frames),
            "commands": np.repeat(command.numpy(), len(frames), axis=0),
        }
        meta = {
            "geometry_verified": False,
            "actuator_only": True,
            "trained_controller": False,
        }
    else:
        if not args.rig:
            raise ValueError(
                "Supply --rig for full FLAME simulation, or choose --actuator-only for a numerical actuator diagnostic"
            )
        rig = RigGeometry(args.rig)
        plant = ActuationPlant(config, rig)
        state = plant.reset()
        frames = []
        features = []
        vertices = []
        generator = torch.Generator().manual_seed(config["training"]["seed"])
        with torch.no_grad():
            for _ in range(round(args.seconds * 60)):
                state, obs = plant.step(command, state, generator=generator)
                frames.append(obs.clean_controls[0].numpy())
                features.append(obs.features[0].numpy())
                vertices.append(obs.vertices[0].numpy())
        arrays = {
            "realized": np.stack(frames),
            "features": np.stack(features),
            "observed": np.stack(features)[:, :51],
            "pca": np.stack(features)[:, 153:185],
            "strain": np.stack(features)[:, 185:],
            "vertices": np.stack(vertices),
            "commands": np.repeat(command.numpy(), len(frames), axis=0),
        }
        meta = {
            "rig_hash": rig.rig_hash,
            "actuator_only": False,
            "trained_controller": False,
        }
    arrays["time"] = (np.arange(len(frames)) + 1) / 60
    arrays["metadata"] = np.array(json.dumps(meta))
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, **arrays)
    emit({"output": output, "frames": len(frames), **meta})


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="FLAME/Qwen facial expression research prototype"
    )
    parser.add_argument("--config", help="TOML overrides")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("doctor")
    p.add_argument("--rig")
    p = sub.add_parser("download-qwen")
    p.add_argument("--local-dir")
    sub.add_parser("download-reflex", help="Download pinned Qwen3.5-2B for v2")
    p = sub.add_parser("prepare-reflex", help="Build a v2 Stage 0 motion replay manifest")
    p.add_argument("--source", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--limit-per-split", type=int)
    p = sub.add_parser("prepare-rig")
    for name in ("model", "landmarks", "masks", "out"):
        p.add_argument("--" + name, required=True)
    p = sub.add_parser("calibrate")
    p.add_argument("--rig", required=True)
    p.add_argument("--frames", type=int)
    p = sub.add_parser("validate-rig")
    p.add_argument("--rig", required=True)
    p = sub.add_parser("export-shapes")
    p.add_argument("--rig", required=True)
    p.add_argument("--out", required=True)
    p = sub.add_parser("import-shapes")
    p.add_argument("--rig", required=True)
    p.add_argument("--folder", required=True)
    p.add_argument("--out", required=True)
    p = sub.add_parser("simulate")
    p.add_argument("--rig")
    p.add_argument(
        "--controls", nargs="*", default=["mouthSmileLeft=0.6", "mouthSmileRight=0.6"]
    )
    p.add_argument("--seconds", type=float, default=2)
    p.add_argument("--actuator-only", action="store_true")
    p.add_argument("--out", default="runs/manual.npz")
    p = sub.add_parser("qwen-check")
    p.add_argument("--device")
    p.add_argument("--offline", action="store_true")
    p.add_argument("--tokens", type=int, default=3)
    p = sub.add_parser(
        "prepare-data", help="Convert local Express4D/MMHead to EPISODES.md"
    )
    p.add_argument("--source", default="data")
    p.add_argument("--out", default="data/prepared")
    p.add_argument("--settings", help="Dataset preparation TOML overrides")
    p.add_argument("--mmhead-model", help="Trusted local FLAME 2020 generic_model.pkl")
    p.add_argument("--rig")
    p.add_argument("--landmarks")
    p.add_argument("--device")
    p.add_argument(
        "--limit", type=int, help="Development-only maximum clips per source"
    )
    p = sub.add_parser(
        "validate-data", help="Check all episode arrays and split groups"
    )
    p.add_argument("--manifest", required=True)
    p.add_argument("--out", help="Optional JSON report (must not exist)")
    p = sub.add_parser(
        "prepare-reports", help="Prepare a human causal-prefix labeling queue"
    )
    p.add_argument("--manifest", required=True)
    p.add_argument("--rig", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--tasks-per-dataset", type=int)
    p = sub.add_parser("label-reports", help="Serve the local human labeling interface")
    p.add_argument("--queue", required=True)
    p.add_argument("--port", type=int)
    p = sub.add_parser(
        "import-reports", help="Import accepted human responses into new manifests"
    )
    p.add_argument("--queue", required=True)
    p.add_argument("--out", required=True)
    for name in ("train", "evaluate", "infer", "chat"):
        p = sub.add_parser(name)
        p.add_argument("--rig", required=name == "chat")
        p.add_argument("--device")
        p.add_argument("--offline", action="store_true")
        p.add_argument("--checkpoint", required=name in ("evaluate", "infer"))
        if name in ("train", "evaluate"):
            p.add_argument("--manifest", required=True)
            p.add_argument(
                "--settings", help="Throughput/schedule TOML overrides (training.toml)"
            )
            p.add_argument("--split", default="train" if name == "train" else "test")
        if name == "train":
            p.add_argument(
                "--mode",
                choices=["sensing", "control", "alignment", "regulation", "joint"],
                required=True,
            )
            p.add_argument("--epochs", type=int, default=1)
            p.add_argument("--max-steps", type=int)
            p.add_argument("--out", default="runs/checkpoint.pt")
            p.add_argument("--resume")
        if name == "infer":
            p.add_argument("--text", required=True)
            p.add_argument("--seconds", type=float, default=2)
            p.add_argument("--out", default="runs/inference.npz")
        if name == "chat":
            p.add_argument("--port", type=int, default=8766)
            p.add_argument("--reflex", action="store_true", help="Use reflex–regulation v2")
            p.add_argument("--reflex-settings", help="Optional v2 timing and training TOML")
    for name in ("train-reflex", "evaluate-reflex"):
        p = sub.add_parser(name)
        p.add_argument("--rig", required=True)
        p.add_argument("--manifest", required=True)
        p.add_argument("--checkpoint", required=name == "evaluate-reflex")
        p.add_argument("--device")
        p.add_argument("--offline", action="store_true")
        p.add_argument("--reflex-settings", help="Optional v2 timing and training TOML")
        p.add_argument("--split", default="train" if name == "train-reflex" else "test")
        if name == "train-reflex":
            p.add_argument("--stage", choices=("0", "A", "B", "C"), required=True)
            p.add_argument("--replay")
            p.add_argument("--resume")
            p.add_argument("--out", required=True)
            p.add_argument("--epochs", type=int, default=1)
            p.add_argument("--max-steps", type=int)
        else:
            p.add_argument("--limit", type=int, default=200)
    args = parser.parse_args(argv)
    try:
        config = load_config(args.config)
        if args.command == "doctor":
            doctor(args, config)
        elif args.command == "download-qwen":
            from huggingface_hub import snapshot_download

            emit(
                {
                    "snapshot": snapshot_download(
                        config["model"]["checkpoint"],
                        revision=config["model"]["revision"],
                        local_dir=args.local_dir,
                        allow_patterns=["*.json", "*.safetensors", "*.txt", "LICENSE"],
                        max_workers=2,
                    )
                }
            )
        elif args.command == "download-reflex":
            from huggingface_hub import snapshot_download
            from .reflex_qwen import MODEL, REVISION

            emit({"snapshot": snapshot_download(
                MODEL, revision=REVISION,
                allow_patterns=["*.json", "*.jinja", "*.safetensors", "*.txt", "LICENSE"],
            )})
        elif args.command == "prepare-reflex":
            from .reflex_data import prepare_reflex

            emit(prepare_reflex(args.source, args.out, args.limit_per_split))
        elif args.command in ("train-reflex", "evaluate-reflex") or (
            args.command == "chat" and args.reflex
        ):
            from .geometry import RigGeometry
            from .reflex import ReflexModel
            from .reflex_qwen import ReflexQwen
            from .reflex_training import evaluate, fit, load
            from .training import seed_everything

            seed_everything(config["training"]["seed"])
            device = torch.device(args.device or "cuda")
            if device.type == "cuda" and not torch.cuda.is_available():
                raise ValueError("CUDA is unavailable. Select --device cpu for an 8-bit CPU run.")
            torch.set_num_threads(min(4, torch.get_num_threads()))
            rig = RigGeometry(args.rig).to(device)
            if not rig.metadata["calibrated"]:
                raise ValueError("Reflex–regulation requires a calibrated FLAME rig")
            bridge = ReflexQwen(device, offline=args.offline)
            model = ReflexModel(config, bridge, rig, overrides=args.reflex_settings)
            if args.command == "train-reflex":
                emit(fit(model, args))
            else:
                if args.checkpoint:
                    load(args.checkpoint, model, allow_settings_override=bool(args.reflex_settings))
                if args.command == "evaluate-reflex":
                    emit(evaluate(model, args))
                else:
                    from .chat_server import serve_chat

                    serve_chat(model, args.port)
        elif args.command == "prepare-rig":
            from .geometry import prepare_rig

            report = prepare_rig(
                args.model, args.landmarks, args.masks, args.out, config
            )
            emit(
                {
                    "output": args.out,
                    "calibrated": False,
                    "landmark_rms_m": report["landmark_rms_m"],
                    "jaw_poses": report["jaw_poses"],
                    "corrective_max_m": report["corrective_max_m"],
                }
            )
        elif args.command == "calibrate":
            from .geometry import calibrate_rig

            meta = calibrate_rig(args.rig, config, args.frames)
            emit(
                {
                    "rig": args.rig,
                    "calibrated": True,
                    "informativeness_r2": meta["informativeness_r2"],
                }
            )
        elif args.command == "validate-rig":
            from .validation import validate_rig

            report = validate_rig(args.rig, config)
            emit(report)
            return 0 if report["passed"] else 1
        elif args.command == "export-shapes":
            from .mesh_io import export_shapes

            export_shapes(args.rig, args.out)
            emit({"output": args.out})
        elif args.command == "import-shapes":
            from .mesh_io import import_shapes

            emit(
                {
                    "updated": import_shapes(args.rig, args.folder, args.out),
                    "output": args.out,
                    "requires_recalibration": True,
                }
            )
        elif args.command == "simulate":
            simulate(args, config)
        elif args.command == "prepare-data":
            from .preparation import prepare_data

            emit(
                prepare_data(
                    args.source,
                    args.out,
                    settings_path=args.settings,
                    mmhead_model=args.mmhead_model,
                    rig=args.rig,
                    landmarks=args.landmarks,
                    device=args.device,
                    limit=args.limit,
                    progress=lambda message: print(
                        message, file=sys.stderr, flush=True
                    ),
                )
            )
        elif args.command == "validate-data":
            from .preparation import validate_manifest

            report = validate_manifest(
                args.manifest,
                config,
                progress=lambda message: print(message, file=sys.stderr, flush=True),
            )
            if args.out:
                path = Path(args.out)
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("x", encoding="utf-8") as stream:
                    json.dump(report, stream, indent=2)
            emit(report)
        elif args.command == "prepare-reports":
            from .annotation import prepare_queue

            emit(
                prepare_queue(
                    args.manifest,
                    args.rig,
                    args.out,
                    config,
                    tasks_per_dataset=args.tasks_per_dataset,
                )
            )
        elif args.command == "label-reports":
            from .annotation import serve_queue

            serve_queue(args.queue, config, args.port)
        elif args.command == "import-reports":
            from .annotation import import_reports

            emit(import_reports(args.queue, args.out, config))
        elif args.command == "qwen-check":
            from .qwen import QwenBridge

            bridge = QwenBridge(
                config,
                device=args.device or ("cuda" if torch.cuda.is_available() else "cpu"),
                local_files_only=args.offline,
            ).eval()
            tokens = bridge.tokenize("Describe a small smile.", chat=True)
            with torch.no_grad():
                original = bridge.base(**tokens, use_cache=False).logits
                split = bridge.split_logits(
                    tokens["input_ids"], tokens["attention_mask"]
                )
                expected = bridge.base.generate(
                    **tokens,
                    do_sample=False,
                    max_new_tokens=args.tokens,
                    use_cache=False,
                )
                actual = bridge.greedy_without_body(tokens["input_ids"], args.tokens)
            passed = torch.equal(original.argmax(-1), split.argmax(-1)) and torch.equal(
                expected, actual
            )
            emit(
                {
                    "passed": passed,
                    "max_logit_error": float((original - split).abs().max()),
                    "greedy_match": torch.equal(expected, actual),
                    "identity": bridge.identity,
                }
            )
            return 0 if passed else 1
        else:
            from .training import (
                seed_everything,
                load_checkpoint,
                initialize_stage,
                fit,
            )
            from .batches import load_settings
            from .data import EpisodeDataset

            if args.command == "chat" and not args.checkpoint:
                raise ValueError("Pass --reflex for Qwen3.5-2B or --checkpoint for legacy chat")
            seed_everything(config["training"]["seed"])
            saved = (
                torch.load(
                    args.checkpoint or args.resume,
                    map_location="cpu",
                    weights_only=True,
                )
                if (args.checkpoint or getattr(args, "resume", None))
                else None
            )
            if args.command == "chat" and saved.get("version") == "reflex-regulation-v2":
                raise ValueError("Use face chat --reflex with a v2 checkpoint")
            if saved is not None and args.config is None:
                config = saved["config"]
            mode = args.mode if args.command == "train" else saved["mode"]
            if args.command == "chat" and saved["qwen_identity"] is None:
                raise ValueError(
                    "Live chat requires a checkpoint with Qwen, such as a control checkpoint"
                )
            system = build_system(
                args,
                config,
                qwen=mode != "sensing"
                or (saved is not None and saved["qwen_identity"] is not None),
            )
            system.configure_mode(mode)
            if args.command == "train":
                if args.checkpoint and args.resume:
                    raise ValueError(
                        "Choose --checkpoint for a new stage or --resume for the same stage"
                    )
                if args.resume and saved["mode"] != mode:
                    raise ValueError(
                        "Resume must use the saved training mode; use --checkpoint for a new stage"
                    )
                if args.checkpoint:
                    initialize_stage(args.checkpoint, system)
                records = fit(
                    system,
                    EpisodeDataset(args.manifest, args.split),
                    args.out,
                    epochs=args.epochs,
                    max_steps=args.max_steps,
                    resume=args.resume,
                    settings=load_settings(args.settings),
                )
                emit(
                    {
                        "checkpoint": args.out,
                        "optimizer_steps": system.optimizer_steps,
                        "last_losses": records[-1] if records else {},
                        "status": "updated" if records else "already_complete",
                    }
                )
            else:
                load_checkpoint(args.checkpoint, system)
                if args.command == "evaluate":
                    from .validation import evaluate

                    emit(
                        evaluate(
                            system,
                            EpisodeDataset(args.manifest, args.split),
                            load_settings(args.settings),
                        )
                    )
                elif args.command == "chat":
                    from .chat_server import serve_chat

                    serve_chat(system, args.port)
                else:
                    from .runtime import ClosedLoopRuntime

                    if args.seconds <= 0 or round(args.seconds * 60) < 1:
                        raise ValueError("--seconds must cover at least one 60 Hz tick")
                    runtime = ClosedLoopRuntime(system)
                    runtime.update_text(args.text)
                    frames = []
                    features = []
                    for _ in range(round(args.seconds * 60)):
                        observation, _, _ = runtime.tick()
                        frames.append(observation.clean_controls[0].cpu().numpy())
                        features.append(observation.features[0].cpu().numpy())
                    out = Path(args.out)
                    out.parent.mkdir(parents=True, exist_ok=True)
                    meta = {
                        **system.run_metadata(),
                        "summary_updates": runtime.summary_updates,
                        "reports": runtime.reports,
                        "brain_wall_seconds": runtime.latencies,
                        "qwen_revision": config["model"]["revision"],
                    }
                    np.savez_compressed(
                        out,
                        realized=np.stack(frames),
                        features=np.stack(features),
                        metadata=np.array(json.dumps(meta)),
                    )
                    emit({"output": out, **meta})
    except (ValueError, FileNotFoundError, RuntimeError, ImportError, OSError) as error:
        parser.exit(2, f"face: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
