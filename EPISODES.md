# Episode interface

The loader consumes prepared data. `face prepare-data` converts the supported local Express4D and MMHead releases; it does not record participants. Keep recordings, numerical arrays and manifests in ignored `data/`.

Each UTF-8 JSONL line points to one `.npz` file, relative to the manifest:

```json
{"id":"clip-001","split":"train","arrays":"clip-001.npz","participant_id":"subject-01","source_motion_id":"motion-001","scenario_family":"restrained-smile","text":[{"time":0.0,"text":"Give a restrained smile."}],"self_reports":[{"time":1.5,"text":"My mouth corners are raised slightly."}]}
```

Use unique episode IDs. A participant, source motion, or scenario family must not appear in multiple splits when its grouping ID is supplied. Valid split names are selected by the CLI's `--split` argument. Text events append their text; `revision: true` replaces the current text. Times use the same seconds clock as the numerical arrays. A self-report supervises only observations available by its timestamp.

| Array | Shape | Meaning |
| --- | --- | --- |
| `time` | `[T]` | Strictly increasing seconds at 60 Hz, at least two frames |
| `realized` | `[T,51]` | Required realized control trajectory, finite values in `[0,1]` |
| `observed` | `[T,51]` | Optional noisy measurement; defaults to `realized` |
| `commands` | `[T,51]` | Optional actuator commands; missing history uses explicitly flagged neutral input placeholders |
| `display_targets` | `[T,51]` | Optional desired realized display, required for control/regulation losses |
| `pca`, `strain` | `[T,32]`, `[T,16]` | Optional **standardized** mesh features from the exact calibrated rig |
| `valid` | `[T]` | Optional boolean mask; defaults to true; gaps reset causal labels |
| `display_valid`, `gain_valid` | `[T]` | Optional masks for their respective targets |
| `gain_targets` | `[T,12]` | Optional desired intent gains |
| `trigger`, `brain_response` | `[T]` | Optional boolean event flags |

Missing supervision removes its loss. Missing PCA/strain requires a calibrated FLAME rig; realized controls are replayed through tissue dynamics. Supplied PCA/strain must be regenerated after rig corrections or calibration changes. Unknown NPZ keys, including simulation metadata and vertices, are ignored.

Channels use `face.config.CONTROLS`: ARKit alphabetical order, excluding `tongueOut`. Provide a manifest `control_order` list to remap a named source order. A 100-dimensional FLAME expression vector or a mesh is not a 51-channel control vector; it needs separate fitting/retargeting before loading. Do not fabricate missing actuator commands from captured human motion.

Resample and synchronize captures before writing the arrays. Use validity masks for tracking loss and unavailable targets; invalid numerical values must still be replaced with finite placeholders. Labels use clean realized controls, while the controller consumes observations and causal backward-difference velocities. Forecasts crossing a gap or episode boundary are masked; a truncated final second is not treated as a complete no-apex window.

Training windows begin at text-arrival and validity boundaries. Regulation uses a 36-tick simulated response delay and then up to 120 supervised actuator steps. Commands at tick `t` advance the plant toward the target at `t+1`. The initial implementation learns from recorded feature histories while differentiating the actuator rollout; deployed closed-loop behavior must be evaluated separately with `infer` after training.

## Prepare the local releases

From the project directory, with the virtual environment activated:

```powershell
python -m face prepare-data --source data --out data/prepared --mmhead-model E:/Tools/FLAME2020/generic_model.pkl --rig assets/rig.npz --landmarks assets/landmark_embedding.npy --device cuda
python -m face validate-data --manifest data/prepared/episodes.jsonl
```

The output directory must be new. `episodes.jsonl` is the complete usable manifest; `text_episodes.jsonl` references the same arrays but selects clips with source text and imitation targets. `preparation.json` records source hashes, settings, split changes, supervision coverage and limitations. `excluded.jsonl` records rejected clips; low-quality MMHead arrays remain available for inspection but are omitted from the usable manifests. No training is performed.

A usable clip contains at least one consecutive pair of valid frames; only valid runs contribute supervision. Coverage counts include available forecast starting frames at each horizon, complete one-second windows, and complete delayed regulation windows. `source_coverage` includes excluded clips and exposes differences in retention across the MMHead source families.

Express4D channels are mapped by CSV name to the canonical 51 controls and checked against companion NPY files. Live Link timecodes include fractional **frames**, not fractional seconds. Trajectories are linearly resampled onto the 60 Hz clock; recording gaps and samples beyond the final source timestamp are masked. Available source captions become instructions at clip start. Captions' POS tags are discarded. The 325 locally uncaptioned clips can supervise sensing, without invented text. Exact normalized captions and duplicate motion groups stay in one split. Original test clips stay held out, and validation comes from training groups. Participant IDs are absent, so participant independence remains unverified.

MMHead's 25 Hz motion is resampled to 60 Hz. Its source FLAME 2020 geometry is evaluated with zero identity, head/neck rotation and gaze; expression and jaw displacement relative to its own neutral are fitted to the current rig's bounded controls and nonlinear pair correctives. Fitting uses 68 landmarks and samples from all 16 skin regions. Both landmark RMS and the RMS over **all** skin vertices must be at most 2 mm for a frame to be valid. Neutral gaze is an explicit canonicalization assumption, not a measured gaze label. The two task lists overlap: each underlying motion is converted once, with all original split assignments retained.

MMHead splits are regenerated by source video and known MEAD/Multiface/RAVDESS actor, with a fixed seed. These are **not** its published benchmark splits; celebrity identity across different videos is unavailable. Full-clip action/emotion/expression descriptions are instructions, not causal self-reports. Other source annotations remain metadata. The local KeyframeFace clone contains generated inference examples rather than the captured dataset and is excluded.

Recorded/retargeted motion is used as a desired imitation display where text exists. No actuator commands, gain targets, self-reports, denoised ground truth, or synthetic noise are invented. PCA and strain are computed by the loader using the calibrated rig. Summary-to-language alignment still requires separately timestamped self-report targets. Source dataset licenses continue to apply to derived arrays.

MMHead controls depend on the exact destination rig: its hash is checked before feature construction. After correcting and calibrating the rig, rerun preparation into a fresh directory with the corrected rig. The current rig's three failed jaw targets are not repaired by data preparation or its per-frame quality masks. Numeric preparation defaults are in [preparation.toml](src/face/preparation.toml); `--settings` accepts explicit overrides, and `--limit` is reserved for development checks.
