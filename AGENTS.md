# Working rules

- Explore bold approaches; verify key mathematics with independent controls, boundary cases, and counterexamples.
- Prefer explicit state machines, shared interfaces, configuration files for reused constants, and parallel independent tool calls.
- Keep one official design; the latest field layouts in `docs/face-mesh.md` override older dimensions elsewhere.
- Do not change `docs/` unless explicitly asked. Preserve user datasets, licensed assets, and existing design files.
- Keep tests lean. Test successful cases, known failures, and boundaries together; avoid repeated full-suite runs and tests of trivial constants.
- Update README after functional changes. Keep it a quick-start guide with links to implementation details.
- Use Conventional Commits, including individual parameter adjustments. Never push unless asked; never push directly to main. Use a PR for remote merges and resolve conflicts first.
- When a remote exists, branch from the latest main. With no remote, keep the local feature branch for review.
- Keep checkpoints, model weights, generated rigs, datasets, caches, and logs out of Git. Clean task-owned temporary artifacts at session end.
- Never label fixture geometry, random heads, or untrained outputs as validated face behavior.

# Code structure

- `src/face/config.py`, `defaults.toml`, `types.py`: shared conventions, configuration, and typed state.
- `geometry.py`, `mesh_io.py`, `dynamics.py`: trusted FLAME preparation (jaw-joint controls, arc and interaction correctives), shape round trips, and differentiable simulation.
- `model.py`, `qwen.py`: causal expression trunk, numerical heads, real checkpoint split, and late body injection.
- `labels.py`, `data.py`, `losses.py`, `training.py`: causal targets, episode loading, per-window objectives, stage freezing, batched fitting, and resumable checkpoints.
- `batches.py`, `training.toml`: worker episode preparation, replay store, padded window batches, and throughput/schedule settings outside the configuration hash.
- `preparation.py`, `preparation.toml`, `retarget.py`: read-only source conversion, deterministic grouped splits, subject-neutral baselines, sparse bounded FLAME 2020-to-rig fitting, provenance, quality gates and semantic diagnostics.
- `annotation.py`, `annotation.html`, `annotation.toml`: causal-prefix human review, local mesh previews, and provenance-checked language-target imports.
- `scheduler.py`, `runtime.py`, `validation.py`, `cli.py`: timed brain transitions, offline closed-loop runs, checks, and commands.
- `chat.py`, `chat_server.py`, `chat.html`, `mesh.js`: live session, text-only Qwen cache, current-frame conditioning, token and vertex streams, and shared WebGL preview.
- `reflex.py`, `reflex.toml`, `reflex_qwen.py`, `reflex_chat.py`: shared felt and displayed controller, regional regulator, 8-bit Qwen3.5 text cache, and deliberation state machine.
- `reflex_data.py`, `reflex_training.py`: paired synthetic targets from existing motion, staged training, v2 checkpoints, and evaluation.
- `tools/blender_rig.py`, `blender_inspect.py`: dedicated Solid-shaded Blender scene, evaluated shape/topology verification and front/side previews; no live MCP dependency.
- `tools/retarget_sweep.py`, `retarget_acceptance.py`: L1-weight sweep with a SciPy solver check, and pre-registered checks of a rebuilt bundle.
- `tests/`: independent numerical controls and opt-in real-model/real-asset integration checks.
