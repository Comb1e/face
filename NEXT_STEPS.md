# Using the initial implementation

The local `.venv` is installed, the pinned real Qwen3-0.6B checkpoint is cached, and FLAME files supplied from `E:\Tools\FLAME2023` are copied into ignored `assets/`. Companion landmarks and masks are also present. No data collection or training campaign was performed. Your existing dataset directory was left untouched.

Start in `E:\Projects\face`:

```powershell
.\.venv\Scripts\Activate.ps1
python -m face doctor --rig assets/rig.npz
python -m face simulate --rig assets/rig.npz --controls jawOpen=0.3 --seconds 2 --out runs/manual.npz
```

The output is a numerical trajectory and mesh sequence. It is not a trained facial expression. The bounded real-GPU integration report is saved in `runs/integration.json`.

## Correct and inspect the rig

Your Blender installation at `E:\Tools\blender-5.4.0-alpha+main.6f4fc760c138-windows.amd64-release\blender.exe` has been verified. The Python package does not require Blender, its add-on, Unreal Engine, or a live MCP connection. The export and inspection scripts run with Blender's bundled Python and NumPy.

Open `runs/face-inspection.blend` in Blender. It has a dedicated inspection scene, a correctly oriented Solid viewport, 5,023 vertices, 9,976 triangles and 64 shape keys (neutral, 51 controls, 12 corrective residuals). The evaluated neutral, individual controls and corrective pairs match the simulator rig to within 0.000022 mm. Front and side previews are in `runs/blender-inspection-verified/`, with the numerical comparison in `report.json`. This verifies export fidelity; it does not resolve the jaw fitting failures below.

The current bounded fit passes displacement, mirrored motion, gaze isolation, neutral strain, lip-landmark clearance and informativeness checks. **Geometry acceptance still fails**: `jawLeft`, `jawOpen` and `jawRight` have landmark RMS errors of 2.12, 3.39 and 2.12 mm against the unchanged 2 mm requirement. These are explicit fit limitations, not successful geometry acceptance. Lip landmarks are only a contact proxy; inspect actual surfaces and combinations before showing rendered faces to people.

```powershell
python -m face export-shapes --rig assets/rig.npz --out runs/shapes
$blender = 'E:\Tools\blender-5.4.0-alpha+main.6f4fc760c138-windows.amd64-release\blender.exe'
& $blender --background --factory-startup --python-exit-code 1 --python tools/blender_rig.py -- --rig assets/rig.npz --out runs/new-face.blend
& $blender --background runs/new-face.blend --python-exit-code 1 --python tools/blender_inspect.py -- --rig assets/rig.npz --out runs/new-inspection --render
```

Outputs must use fresh paths; the scripts refuse to overwrite an existing file or inspection folder. The inspection file contains a `FaceResearch.README` text block. In Object Data Properties, adjust the named shape-key values from 0 to 1. Corrective weights are the product of their two associated controls; their names are recorded in the head object's `corrective_pairs` custom property. Gaze keys intentionally contain no deformation because eye rotation is a separate runtime joint.

Use the exported named OBJ shapes for correction in Blender, preserving vertex and triangle order and the neutral identity. Export the corrected shapes with the same filenames into a separate folder. Corrective files contain `neutral + corrective residual`, not the fully combined expression.

```powershell
python -m face import-shapes --rig assets/rig.npz --folder runs/corrected --out assets/rig_corrected.npz
python -m face calibrate --rig assets/rig_corrected.npz
python -m face validate-rig --rig assets/rig_corrected.npz
```

Keep the original targets when correcting shapes. A change to intended movement magnitude is a research design decision and must be recorded explicitly, rather than changing a tolerance to make a failed check pass. Regenerate simulator features after correcting the rig. Teeth, tongue and photorealistic materials are outside this prototype; inspect texture licensing separately if you add rendering assets.

## Prepare your data

Your local Express4D and MMHead motions are prepared in `data/prepared/episodes.jsonl`, with a text-conditioned subset in `data/prepared/text_episodes.jsonl`. Read `data/prepared/preparation.json` for counts, split changes, quality masks and source limitations. The source files remain unchanged. Use the [episode contract and conversion commands](EPISODES.md) when adding recordings or rebuilding with a corrected rig. Timestamped causal self-report targets are still missing; whole-clip source descriptions must not be reused as self-report targets.

For capture tools, inspect [Apple's ARKit face-tracking sample and blend-shape interface](https://developer.apple.com/documentation/arkit/tracking-and-visualizing-faces) and [Epic's Live Link Face setup](https://dev.epicgames.com/documentation/en-us/unreal-engine/recording-face-animation-on-ios-device-in-unreal-engine). A supported iOS depth-camera device and Live Link Face are one practical capture route. Unreal Engine is optional for this Python project; install it only if you choose Epic's engine-side recording workflow.

Express4D is mapped by named ARKit channels. MMHead is retargeted using your installed `E:\Tools\FLAME2020\generic_model.pkl`; low-quality fits are masked or excluded. Known actors/source videos remain in a single split, while missing participant identities remain an explicit evaluation limitation. The KeyframeFace folder has only code and generated examples; its actual captured-motion release is still absent. Dataset licenses remain applicable.

## Train and evaluate when the data is ready

After accepting a corrected rig, rebuild the prepared data with that rig into a fresh folder. MMHead controls are bound to their retargeting rig's hash, so changing the rig requires retargeting again. Run stages with that matching manifest and rig. Each later stage initializes from the previous checkpoint. These are example commands; they have not been run as training campaigns. The alignment stage requires self-report targets that are not currently present.

```powershell
python -m face prepare-data --source data --out data/prepared-corrected --mmhead-model E:/Tools/FLAME2020/generic_model.pkl --rig assets/rig_corrected.npz --landmarks assets/landmark_embedding.npy --device cuda
python -m face train --mode sensing --manifest data/prepared-corrected/episodes.jsonl --rig assets/rig_corrected.npz --out runs/sensing.pt
python -m face train --mode control --manifest data/prepared-corrected/text_episodes.jsonl --rig assets/rig_corrected.npz --checkpoint runs/sensing.pt --out runs/control.pt --offline
# Alignment requires adding genuine timestamped self-report targets first.
python -m face train --mode alignment --manifest data/prepared-corrected/episodes.jsonl --rig assets/rig_corrected.npz --checkpoint runs/control.pt --out runs/alignment.pt --offline
python -m face train --mode regulation --manifest data/prepared-corrected/text_episodes.jsonl --rig assets/rig_corrected.npz --checkpoint runs/alignment.pt --out runs/regulation.pt --offline
python -m face train --mode joint --manifest data/prepared-corrected/episodes.jsonl --rig assets/rig_corrected.npz --checkpoint runs/regulation.pt --out runs/joint.pt --offline
python -m face evaluate --manifest data/prepared-corrected/episodes.jsonl --split test --rig assets/rig_corrected.npz --checkpoint runs/joint.pt --offline
python -m face infer --rig assets/rig_corrected.npz --checkpoint runs/joint.pt --text 'Give a restrained smile.' --seconds 2 --offline
```

Use `--resume` instead of `--checkpoint` to continue the same stage with optimizer, scheduler, progress and RNG state. Do not change asset/configuration fingerprints during a resume. Model metadata identifies which stages were actually trained and which interfaces remain untrained. Numerical losses and component checks do not establish naturalness; evaluate that after training using your existing experiment design.
