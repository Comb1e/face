# Using the initial implementation

The local `.venv` is installed, the pinned real Qwen3-0.6B checkpoint is cached, and the supplied FLAME 2023/2020 assets, companion landmarks and masks are available. Your raw dataset files remain unchanged. Version 2 retargets and a human language-label queue are prepared; no training campaign was performed.

Start in `E:\Projects\face`:

```powershell
.\.venv\Scripts\Activate.ps1
python -m face doctor --rig assets/rig_v2.npz
python -m face simulate --rig assets/rig_v2.npz --controls jawOpen=0.3 --seconds 2 --out runs/manual-v2.npz
```

The output is a numerical trajectory and mesh sequence. It is not a trained facial expression. The bounded real-GPU integration report is saved in `runs/integration.json`.

## Correct and inspect the rig

Your Blender installation at `E:\Tools\blender-5.4.0-alpha+main.6f4fc760c138-windows.amd64-release\blender.exe` has been verified. The Python package does not require Blender, its add-on, Unreal Engine, or a live MCP connection. The export and inspection scripts run with Blender's bundled Python and NumPy.

Open `runs/rig-v2-review/face-v2.blend` in Blender. It has a dedicated inspection scene, a correctly oriented Solid viewport, 5,023 vertices, 9,976 triangles and 70 shape keys (neutral, 51 controls, 18 corrective residuals). All 70 evaluated shape cases match the simulator rig to within 0.00003 mm. Front and side previews are in `runs/rig-v2-review/inspection/`.

`assets/rig_v2.npz` passes every numerical geometry check. **Design change from v1:** jawOpen, jawLeft and jawRight are pure FLAME jaw-joint rotations solved for 30 mm chin drop (0.391 rad) and 10 mm lateral chin travel (0.114 rad), so the lips follow the jaw. This replaces the v1 target of a 30 mm chin drop with only a 12 mm lip drop, and the off-manifold jaw edit that met it. A jawOpen self-pair corrective makes half-open exactly FLAME at half the angle. Blink, squint and wide now have distinct lid targets, and dimple and stretch distinct corner targets, so no two shapes are exact multiples (largest cosine 0.973, funnel/pucker). The 18 correctives are the jaw pairs with at least 1 mm of measured FLAME interaction. Expression shapes are fitted within FLAME's expression space and reach only part of their hand-set landmark targets; MMHead's at-bound diagnostics show where this limits range.

Human review is still needed for actual lip contact and surface appearance. Inspect jawOpen at 0.25/0.5/1, jawLeft/right, jawOpen+mouthClose, blink/squint/wide and dimple/stretch in the previews. Landmark clearance and exported shape parity do not prove absence of triangle intersections.

```powershell
python -m face export-shapes --rig assets/rig_v2.npz --out runs/shapes-for-review
$blender = 'E:\Tools\blender-5.4.0-alpha+main.6f4fc760c138-windows.amd64-release\blender.exe'
& $blender --background --factory-startup --python-exit-code 1 --python tools/blender_rig.py -- --rig assets/rig_v2.npz --out runs/new-face.blend
& $blender --background runs/new-face.blend --python-exit-code 1 --python tools/blender_inspect.py -- --rig assets/rig_v2.npz --out runs/new-inspection --render
```

Outputs must use fresh paths; the scripts refuse to overwrite an existing file or inspection folder. The inspection file contains a `FaceResearch.README` text block. In Object Data Properties, adjust the named shape-key values from 0 to 1. Corrective weights are the product of their two associated controls; their names are recorded in the head object's `corrective_pairs` custom property. Gaze keys intentionally contain no deformation because eye rotation is a separate runtime joint.

Use the exported named OBJ shapes for correction in Blender, preserving vertex and triangle order and the neutral identity. Export the corrected shapes with the same filenames into a separate folder. Corrective files contain `neutral + corrective residual`, not the fully combined expression; the full jawOpen pose is the jawOpen key plus its self-pair corrective.

```powershell
python -m face import-shapes --rig assets/rig_v2.npz --folder runs/corrected --out assets/rig_reviewed.npz
python -m face calibrate --rig assets/rig_reviewed.npz
python -m face validate-rig --rig assets/rig_reviewed.npz
```

Keep the original targets when correcting shapes. A change to intended movement magnitude is a research design decision and must be recorded explicitly, rather than changing a tolerance to make a failed check pass. Regenerate simulator features after correcting the rig. Teeth, tongue and photorealistic materials are outside this prototype; inspect texture licensing separately if you add rendering assets.

## Prepare your data

Your local Express4D and MMHead motions, retargeted to `assets/rig_v2.npz`, are in `data/prepared-v2/episodes.jsonl`, with a text-conditioned subset in `text_episodes.jsonl`. Read `preparation.json` for counts, split changes, quality masks, per-family semantic diagnostics and source limitations; `runs/rig-v2-review/acceptance-v2.json` records the retargeting acceptance targets. The version 1 bundles (`data/prepared/`, `data/prepared-corrected/`) are retained for comparison but no longer load. The source files remain unchanged. Use the [episode contract](EPISODES.md) when adding recordings or rebuilding after further rig changes.

The exhaustive local text/annotation audit found no timestamped facial self-report targets. Human work: run `python -m face label-reports --queue data/self-report-queue-v2`, open the local URL, and write short descriptions based only on the displayed prefixes. Start with the prepared 240-task queue; skip unclear reconstructions. The labels already saved in `data/self-report-queue/` are bound to the version 1 rig and cannot be imported, so review those clips again in the v2 queue. No additional installation is required. These labels describe visible state, not participant subjective experience. Follow [the labeling/import instructions](EPISODES.md#timestamped-language-targets); use the resulting `alignment_episodes.jsonl` for alignment and the imported complete manifest for joint training. Genuine feelings/sensations would require new participant recordings.

For capture tools, inspect [Apple's ARKit face-tracking sample and blend-shape interface](https://developer.apple.com/documentation/arkit/tracking-and-visualizing-faces) and [Epic's Live Link Face setup](https://dev.epicgames.com/documentation/en-us/unreal-engine/recording-face-animation-on-ios-device-in-unreal-engine). A supported iOS depth-camera device and Live Link Face are one practical capture route. Unreal Engine is optional for this Python project; install it only if you choose Epic's engine-side recording workflow.

Express4D is mapped by named ARKit channels. MMHead is retargeted using your installed `E:\Tools\FLAME2020\generic_model.pkl`; low-quality fits are masked or excluded. Known actors/source videos remain in a single split, while missing participant identities remain an explicit evaluation limitation. The KeyframeFace folder has only code and generated examples; its actual captured-motion release is still absent. Dataset licenses remain applicable.

## Train and evaluate when the data is ready

The version 2 rig has been calibrated and the local data rebuilt. MMHead controls and observer labels are bound to their respective rig hashes, so further rig changes require retargeting and label review. Run stages with a matching manifest and rig. Each later stage initializes from the previous checkpoint. These commands are examples; no training campaign has been run. Complete the human annotation/import step before alignment.

```powershell
python -m face train --mode sensing --manifest data/prepared-v2/episodes.jsonl --rig assets/rig_v2.npz --out runs/sensing.pt
python -m face train --mode control --manifest data/prepared-v2/text_episodes.jsonl --rig assets/rig_v2.npz --checkpoint runs/sensing.pt --out runs/control.pt --offline
# First complete the review queue, then import-reports into data/alignment-reviewed.
python -m face train --mode alignment --manifest data/alignment-reviewed/alignment_episodes.jsonl --rig assets/rig_v2.npz --checkpoint runs/control.pt --out runs/alignment.pt --offline
python -m face train --mode regulation --manifest data/prepared-v2/text_episodes.jsonl --rig assets/rig_v2.npz --checkpoint runs/alignment.pt --out runs/regulation.pt --offline
python -m face train --mode joint --manifest data/alignment-reviewed/episodes.jsonl --rig assets/rig_v2.npz --checkpoint runs/regulation.pt --out runs/joint.pt --offline
python -m face evaluate --manifest data/prepared-v2/episodes.jsonl --split test --rig assets/rig_v2.npz --checkpoint runs/joint.pt --offline
python -m face infer --rig assets/rig_v2.npz --checkpoint runs/joint.pt --text 'Give a restrained smile.' --seconds 2 --offline
```

Checkpoints are written every `checkpoint_minutes` (see `src/face/training.toml`) and at the end. Use `--resume` instead of `--checkpoint` to continue the same stage with optimizer, scheduler, progress and RNG state. Keep `shuffle` unchanged across a resume; worker counts and intervals may change. Do not change asset/configuration fingerprints during a resume. Model metadata identifies which stages were actually trained and which interfaces remain untrained. Numerical losses and component checks do not establish naturalness; evaluate that after training using your existing experiment design.
