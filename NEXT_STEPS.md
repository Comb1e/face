# Using the initial implementation

The local `.venv` is installed, the pinned real Qwen3-0.6B checkpoint is cached, and the supplied FLAME 2023/2020 assets, companion landmarks and masks are available. Your raw dataset files remain unchanged. Corrected retargets and a human language-label queue are prepared; no training campaign was performed.

Start in `E:\Projects\face`:

```powershell
.\.venv\Scripts\Activate.ps1
python -m face doctor --rig assets/rig_corrected.npz
python -m face simulate --rig assets/rig_corrected.npz --controls jawOpen=0.3 --seconds 2 --out runs/manual-corrected.npz
```

The output is a numerical trajectory and mesh sequence. It is not a trained facial expression. The bounded real-GPU integration report is saved in `runs/integration.json`.

## Correct and inspect the rig

Your Blender installation at `E:\Tools\blender-5.4.0-alpha+main.6f4fc760c138-windows.amd64-release\blender.exe` has been verified. The Python package does not require Blender, its add-on, Unreal Engine, or a live MCP connection. The export and inspection scripts run with Blender's bundled Python and NumPy.

Open `runs/face-corrected.blend` in Blender. It has a dedicated inspection scene, a correctly oriented Solid viewport, 5,023 vertices, 9,976 triangles and 64 shape keys (neutral, 51 controls, 12 corrective residuals). All evaluated shape cases match the corrected simulator rig to within 0.000022 mm. Front and side previews and the export comparison are in `runs/blender-corrected/`.

`assets/rig_corrected.npz` passes every numerical geometry criterion, including jawLeft/open/right errors of **0.59/1.36/0.57 mm**, with unchanged targets and a 2 mm limit. The correction uses a screened differential-coordinate edit after the bounded FLAME fit; it is not restricted to FLAME's expression space. The jawOpen+mouthClose corrective preserves the previously constrained closed surface. Full validation is in `runs/jaw-correction-validation.json`. Original `assets/rig.npz` remains available for comparison.

Human review is still needed for actual lip contact and surface appearance. Inspect the front, side and three-quarter views of jawLeft/right, jawOpen, mouthClose and jawOpen+mouthClose at intermediate strengths. Landmark clearance and exported shape parity do not prove absence of triangle intersections. The surface comparison records normal-direction changes and small triangle areas as diagnostics, not anatomical acceptance.

```powershell
python -m face export-shapes --rig assets/rig_corrected.npz --out runs/shapes-for-review
$blender = 'E:\Tools\blender-5.4.0-alpha+main.6f4fc760c138-windows.amd64-release\blender.exe'
& $blender --background --factory-startup --python-exit-code 1 --python tools/blender_rig.py -- --rig assets/rig_corrected.npz --out runs/new-face.blend
& $blender --background runs/new-face.blend --python-exit-code 1 --python tools/blender_inspect.py -- --rig assets/rig_corrected.npz --out runs/new-inspection --render
```

Outputs must use fresh paths; the scripts refuse to overwrite an existing file or inspection folder. The inspection file contains a `FaceResearch.README` text block. In Object Data Properties, adjust the named shape-key values from 0 to 1. Corrective weights are the product of their two associated controls; their names are recorded in the head object's `corrective_pairs` custom property. Gaze keys intentionally contain no deformation because eye rotation is a separate runtime joint.

Use the exported named OBJ shapes for correction in Blender, preserving vertex and triangle order and the neutral identity. Export the corrected shapes with the same filenames into a separate folder. Corrective files contain `neutral + corrective residual`, not the fully combined expression.

```powershell
python -m face import-shapes --rig assets/rig_corrected.npz --folder runs/corrected --out assets/rig_reviewed.npz
python -m face calibrate --rig assets/rig_reviewed.npz
python -m face validate-rig --rig assets/rig_reviewed.npz
```

Keep the original targets when correcting shapes. A change to intended movement magnitude is a research design decision and must be recorded explicitly, rather than changing a tolerance to make a failed check pass. Regenerate simulator features after correcting the rig. Teeth, tongue and photorealistic materials are outside this prototype; inspect texture licensing separately if you add rendering assets.

## Prepare your data

Your local Express4D and regenerated MMHead motions are in `data/prepared-corrected/episodes.jsonl`, with a text-conditioned subset in `text_episodes.jsonl`. Read `preparation.json` for counts, split changes, quality masks and source limitations. The original prepared bundle is retained for comparison. The source files remain unchanged. Use the [episode contract](EPISODES.md) when adding recordings or rebuilding after further rig changes.

The exhaustive local text/annotation audit found no timestamped facial self-report targets. Human work: run `python -m face label-reports --queue data/self-report-queue`, open the local URL, and write short descriptions based only on the displayed prefixes. Start with the prepared 240-task queue; skip unclear reconstructions. No additional installation is required. These labels describe visible state, not participant subjective experience. Follow [the labeling/import instructions](EPISODES.md#timestamped-language-targets); use the resulting `alignment_episodes.jsonl` for alignment and the imported complete manifest for joint training. Genuine feelings/sensations would require new participant recordings.

For capture tools, inspect [Apple's ARKit face-tracking sample and blend-shape interface](https://developer.apple.com/documentation/arkit/tracking-and-visualizing-faces) and [Epic's Live Link Face setup](https://dev.epicgames.com/documentation/en-us/unreal-engine/recording-face-animation-on-ios-device-in-unreal-engine). A supported iOS depth-camera device and Live Link Face are one practical capture route. Unreal Engine is optional for this Python project; install it only if you choose Epic's engine-side recording workflow.

Express4D is mapped by named ARKit channels. MMHead is retargeted using your installed `E:\Tools\FLAME2020\generic_model.pkl`; low-quality fits are masked or excluded. Known actors/source videos remain in a single split, while missing participant identities remain an explicit evaluation limitation. The KeyframeFace folder has only code and generated examples; its actual captured-motion release is still absent. Dataset licenses remain applicable.

## Train and evaluate when the data is ready

The corrected rig has been recalibrated and the local data rebuilt. MMHead controls and observer labels are bound to their respective rig hashes, so further rig changes require retargeting and label review. Run stages with a matching manifest and rig. Each later stage initializes from the previous checkpoint. These commands are examples; no training campaign has been run. Complete the human annotation/import step before alignment.

```powershell
python -m face train --mode sensing --manifest data/prepared-corrected/episodes.jsonl --rig assets/rig_corrected.npz --out runs/sensing.pt
python -m face train --mode control --manifest data/prepared-corrected/text_episodes.jsonl --rig assets/rig_corrected.npz --checkpoint runs/sensing.pt --out runs/control.pt --offline
# First complete the review queue, then import-reports into data/alignment-reviewed.
python -m face train --mode alignment --manifest data/alignment-reviewed/alignment_episodes.jsonl --rig assets/rig_corrected.npz --checkpoint runs/control.pt --out runs/alignment.pt --offline
python -m face train --mode regulation --manifest data/prepared-corrected/text_episodes.jsonl --rig assets/rig_corrected.npz --checkpoint runs/alignment.pt --out runs/regulation.pt --offline
python -m face train --mode joint --manifest data/alignment-reviewed/episodes.jsonl --rig assets/rig_corrected.npz --checkpoint runs/regulation.pt --out runs/joint.pt --offline
python -m face evaluate --manifest data/prepared-corrected/episodes.jsonl --split test --rig assets/rig_corrected.npz --checkpoint runs/joint.pt --offline
python -m face infer --rig assets/rig_corrected.npz --checkpoint runs/joint.pt --text 'Give a restrained smile.' --seconds 2 --offline
```

Use `--resume` instead of `--checkpoint` to continue the same stage with optimizer, scheduler, progress and RNG state. Do not change asset/configuration fingerprints during a resume. Model metadata identifies which stages were actually trained and which interfaces remain untrained. Numerical losses and component checks do not establish naturalness; evaluate that after training using your existing experiment design.
