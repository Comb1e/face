# Face research prototype

A closed-loop facial expression research system with a FLAME face plant, a causal expression controller, and realized-state sensing. Reflex–regulation v2 pairs separate felt and shown states with 8-bit Qwen3.5-2B. Fresh numerical heads and face feedback require training.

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
python -m face prepare-rig --model assets/flame2023.pkl --landmarks assets/landmark_embedding.npy --masks assets/FLAME_masks.pkl --out assets/rig_v2.npz
python -m face calibrate --rig assets/rig_v2.npz
python -m face validate-rig --rig assets/rig_v2.npz
python -m face simulate --rig assets/rig_v2.npz --controls jawOpen=0.3 mouthSmileLeft=0.5 --out runs/mesh.npz
```

Run these commands with the virtual environment activated, or replace `python` with `.\.venv\Scripts\python`. Preparation accepts `.pkl`/`.npy`/`.npz` embeddings and `.pkl`/`.json` masks; point the arguments at your actual filenames. Pickle and object-array inputs must be trusted. Preparation reports unreachable landmark targets. Use `export-shapes` and `import-shapes` to correct them; imported corrections require recalibration. Version 1 rigs (`assets/rig.npz`, `assets/rig_corrected.npz`) no longer load.

The training entry point consumes user-prepared episodes:

```powershell
python -m face validate-data --manifest data/prepared-v2/episodes.jsonl
python -m face train --mode sensing --manifest data/prepared-v2/episodes.jsonl --rig assets/rig_v2.npz --out runs/sensing.pt
```

Other modes are `control`, `alignment`, `regulation`, and `joint`. Use `--checkpoint` to initialize a later stage and `--resume` to resume optimizer/progress state. `infer` and `evaluate` require a checkpoint. Run `python -m face --help` or the relevant subcommand's `--help` for arguments.

Start reflex–regulation v2 with 8-bit Qwen3.5-2B and your calibrated FLAME rig:

```powershell
python -m pip install -e ".[reflex]"
python -m face download-reflex
python -m face chat --reflex --rig assets/rig_v2.npz --device cuda --offline
```

On Windows with Python 3.13 and PyTorch 2.12.0+cu132, Qwen's optional CUDA kernels were verified with `triton-windows==3.7.1.post27`, `flash-linear-attention==0.6.0`, and the [matching community causal-conv1d wheel](https://huggingface.co/Wildminder/AI-windows-whl/blob/7aac99465117f28ed7ff5c22fc1b678770f9bbd6/causal_conv1d/causal_conv1d-1.6.2.post1%2Bd20260509.cu132torch2.12.0cxx11abi1-cp313-cp313-win_amd64.whl). Install them with the project interpreter. Triton compiles kernels on first use.

Open [http://127.0.0.1:8766](http://127.0.0.1:8766). Fill in **Character**, **Experience**, and **Hobbies**, then describe an external event. **Compare felt and shown** displays both simulations. **Full Qwen prompt** shows the cached text. The current face feedback and internal deliberation are transient. **New session** clears the conversation and simulator state and retains the profile fields.

Add `--checkpoint runs/reflex-c.pt` to load trained v2 weights. Fresh runs are flagged as untrained in the browser. The v2 controller starts from scratch and has its own checkpoint format. See [v2 episode format and training commands](EPISODES.md#reflexregulation-v2).

Each optimizer step runs its `accumulation` windows as one padded batch, with BF16 compute over FP32 master weights. The first run on a split replays each episode through the rig once and stores the replayed features under `.cache/replay/`; later stages and `evaluate` reuse them. Workers, the cache location, activation recomputation, shuffling, and the checkpoint and log intervals are set in [`training.toml`](src/face/training.toml), and `--settings` overrides them. These settings are outside the configuration fingerprint. Progress goes to stderr and to `<out>.metrics.jsonl`.

Local Express4D and MMHead releases can be converted with `prepare-data`; see [conversion commands, split policies and supervision limits](EPISODES.md#prepare-the-local-releases). The current manifests are in `data/prepared-v2/`, bound to `assets/rig_v2.npz`. Text-conditioned imitation uses `text_episodes.jsonl`. No timestamped facial self-reports were found in the local releases. Review the prepared causal-prefix queue before alignment training:

```powershell
python -m face label-reports --queue data/self-report-queue-v2
# Open http://127.0.0.1:8765, review prefixes, write and save descriptions.
python -m face import-reports --queue data/self-report-queue-v2 --out data/alignment-reviewed
```

See [language-target instructions](EPISODES.md#timestamped-language-targets) for provenance, held-out splits and alignment commands. Human observer labels describe visible state; participant feelings require new recordings. No additional annotation software is needed.

## Common checks

```powershell
python -m pytest tests/test_numerics.py -q
python -m face download-qwen
python -m face qwen-check --offline --device cuda
$env:FACE_TEST_QWEN='1'
python -m pytest tests/test_qwen_integration.py -q
$env:FACE_TEST_RIG='assets/rig_v2.npz'
python -m pytest tests/test_flame_integration.py -q
$env:FACE_TEST_REFLEX='1'
python -m pytest tests/test_reflex.py -q
```

The real-model test performs bounded forward/backward checks in all five modes without optimizer training. Geometry tests skip explicitly when a rig is absent. Rig validation includes lip landmark clearance as a proxy; Blender surface inspection is also required before claiming anatomical quality. Simulation time and measured inference latency are reported separately.

`assets/rig_v2.npz` passes every numerical geometry check. Its jaw controls are FLAME jaw-joint rotations, and the expression shapes are fitted within FLAME's expression space; see [rig status](NEXT_STEPS.md#correct-and-inspect-the-rig).

The earlier Qwen3-0.6B integration check ran FLAME and a delayed 120-tick differentiable regulation window on the 8 GB GPU, with about 1.44 GiB peak allocated memory.

Blender 5.4.0 Alpha was checked with the supplied executable: all 70 evaluated shape cases match the simulator. Open `runs/rig-v2-review/face-v2.blend`; front/side previews are in `runs/rig-v2-review/inspection/`.

## Detailed references

- [Face conventions, labels, head layouts, and mesh design](docs/face-mesh.md)
- [Qwen split and controller architecture](docs/model.md)
- [Experiment design](docs/experiment.md)
- [Your remaining work, tools and stage commands](NEXT_STEPS.md)
- [Episode format and supervision contract](EPISODES.md)
- [Episode loader and frozen-text cache](src/face/data.py)
- [Default numerical configuration](src/face/defaults.toml)
- [Training throughput and schedule settings](src/face/training.toml)
- [Blender inspection script](tools/blender_rig.py)
- [Blender export verification and previews](tools/blender_inspect.py)
- [Papers, upstream projects and asset provenance](docs/references.md)
