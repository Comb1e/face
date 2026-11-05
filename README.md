# Face research prototype

A closed-loop facial expression research system: a FLAME face plant, a causal expression controller, realized-state sensing, and the real Qwen3-0.6B language model. The numerical heads and body interface are initially untrained. No participant capture or dataset collection is included.

## Requirements

- Python 3.11+; development verified on Windows with Python 3.13 and PyTorch 2.12.
- A compatible PyTorch installation. The GPU profile uses BF16 and targets an 8 GB NVIDIA GPU; CPU operation is available but slower.
- Internet access once to download the pinned Qwen checkpoint, or a populated Hugging Face cache.
- Full mesh operation requires your licensed **FLAME 2023 research model**, a 68-landmark embedding, and FLAME vertex masks. These files and derived rigs stay outside Git. The FLAME Open variant is not substituted automatically.

## Installation

PowerShell, using the existing Python environment's PyTorch installation:

```powershell
python -m venv --system-site-packages .venv
.\.venv\Scripts\python -m pip install --index-url https://pypi.org/simple -e '.[dev]'
.\.venv\Scripts\python -m face doctor
```

For a fresh environment, install the appropriate build from [PyTorch](https://pytorch.org/get-started/locally/) first. Transformers, PEFT and the Qwen checkpoint revision are pinned in the package configuration.

## First useful command

Inspect actuator lag without a mesh or trained controller:

```powershell
.\.venv\Scripts\python -m face simulate --actuator-only --controls jawOpen=0.5 --seconds 2 --out runs/actuator.npz
```

This saves control trajectories only; it does not create a replacement face or mesh features.

For the full face, supply trusted local research assets, then prepare and inspect the rig:

```powershell
python -m face prepare-rig --model assets/flame2023.pkl --landmarks assets/landmark_embedding.npy --masks assets/FLAME_masks.pkl --out assets/rig.npz
python -m face calibrate --rig assets/rig.npz
python -m face validate-rig --rig assets/rig.npz
python -m face simulate --rig assets/rig.npz --controls jawOpen=0.3 mouthSmileLeft=0.5 --out runs/mesh.npz
```

Run these commands with the virtual environment activated, or replace `python` with `.\.venv\Scripts\python`. Preparation accepts `.pkl`/`.npy`/`.npz` embeddings and `.pkl`/`.json` masks; point the arguments at your actual filenames. Pickle and object-array inputs must be trusted. Preparation reports unreachable landmark targets. Use `export-shapes` and `import-shapes` to correct them; imported corrections require recalibration.

The training entry point consumes user-prepared episodes:

```powershell
python -m face validate-data --manifest data/prepared/episodes.jsonl
python -m face train --mode sensing --manifest data/prepared/episodes.jsonl --rig assets/rig.npz --out runs/sensing.pt
```

Other modes are `control`, `alignment`, `regulation`, and `joint`. Use `--checkpoint` to initialize a later stage and `--resume` to resume optimizer/progress state. `infer` and `evaluate` require a checkpoint. Run `python -m face --help` or the relevant subcommand's `--help` for arguments.

Local Express4D and MMHead releases can be converted with `prepare-data`; see [conversion commands, split policies and supervision limits](EPISODES.md#prepare-the-local-releases). The prepared manifests are in `data/prepared/`. Text-conditioned imitation uses `text_episodes.jsonl`. Timestamped self-report targets are still absent, so alignment training is not yet supervised.

## Common checks

```powershell
python -m pytest tests/test_numerics.py -q
python -m face download-qwen
python -m face qwen-check --offline --device cuda
$env:FACE_TEST_QWEN='1'
python -m pytest tests/test_qwen_integration.py -q
$env:FACE_TEST_RIG='assets/rig.npz'
python -m pytest tests/test_flame_integration.py -q
```

The real-model test performs bounded forward/backward checks in all five modes without optimizer training. Geometry tests skip explicitly when a rig is absent. Rig validation includes lip landmark clearance as a proxy; Blender surface inspection is also required before claiming anatomical quality. Simulation time and measured inference latency are reported separately.

On the supplied local FLAME assets, three jaw fits remain above the unchanged 2 mm target: jawLeft 2.12 mm, jawOpen 3.39 mm, jawRight 2.12 mm. `validate-rig` therefore exits with failure until those shapes are corrected. The remaining numerical geometry checks pass. Tests verify that failed acceptance is reported honestly; passing implementation tests does not imply that every fitted shape passes acceptance.

The bounded integration check ran the real Qwen backend, full FLAME runtime and a delayed 120-tick differentiable regulation window on the 8 GB GPU, with about 1.44 GiB peak allocated memory. No learned expression quality or real-time throughput claim follows from this component check.

Blender 5.4.0 Alpha was also checked with the supplied executable: the saved rig preserves topology, all 64 evaluated neutral/control/corrective cases match the simulator, and front/side previews render. Open `runs/face-inspection.blend`; see [Blender commands and correction steps](NEXT_STEPS.md#correct-and-inspect-the-rig). The three jaw fitting failures still require correction.

## Detailed references

- [Face conventions, labels, head layouts, and mesh design](docs/face-mesh.md)
- [Qwen split and controller architecture](docs/model.md)
- [Experiment design](docs/experiment.md)
- [Your remaining work, tools and stage commands](NEXT_STEPS.md)
- [Episode format and supervision contract](EPISODES.md)
- [Episode loader and frozen-text cache](src/face/data.py)
- [Default numerical configuration](src/face/defaults.toml)
- [Blender inspection script](tools/blender_rig.py)
- [Blender export verification and previews](tools/blender_inspect.py)
- [Papers, upstream projects and asset provenance](docs/references.md)
