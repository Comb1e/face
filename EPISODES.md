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

Missing supervision removes its loss. Missing PCA/strain requires a calibrated FLAME rig; realized controls are replayed through tissue dynamics. Training stores these replays in `.cache/replay/`, keyed by the rig, the plant/label configuration and the array file hashes, so a changed input is replayed again rather than reused. Supplied PCA/strain must be regenerated after rig corrections or calibration changes. Unknown NPZ keys, including simulation metadata and vertices, are ignored.

Channels use `face.config.CONTROLS`: ARKit alphabetical order, excluding `tongueOut`. Provide a manifest `control_order` list to remap a named source order. A 100-dimensional FLAME expression vector or a mesh is not a 51-channel control vector; it needs separate fitting/retargeting before loading. Do not fabricate missing actuator commands from captured human motion.

Resample and synchronize captures before writing the arrays. Use validity masks for tracking loss and unavailable targets; invalid numerical values must still be replaced with finite placeholders. Labels use clean realized controls, while the controller consumes observations and causal backward-difference velocities. Forecasts crossing a gap or episode boundary are masked; a truncated final second is not treated as a complete no-apex window. After an episode start or a gap, history-dependent labels are masked until known: an active stage (and its emotion) needs a full derivative window and a median of known stages (9 frames at the defaults), a neutral stage needs only the median, intensity inside the neutral hysteresis band leaves the stage unknown, and a group flag is unknown until its group leaves its hysteresis band. A clip that starts mid-expression therefore gets no invented onset.

Training windows begin at text-arrival and validity boundaries. Regulation uses a 36-tick simulated response delay and then up to 120 supervised actuator steps. Commands at tick `t` advance the plant toward the target at `t+1`. The initial implementation learns from recorded feature histories while differentiating the actuator rollout; deployed closed-loop behavior must be evaluated separately with `infer` after training.

## Prepare the local releases

From the project directory, with the virtual environment activated:

```powershell
python -m face prepare-data --source data --out data/prepared-v2 --mmhead-model E:/Tools/FLAME2020/generic_model.pkl --rig assets/rig_v2.npz --landmarks assets/landmark_embedding.npy --device cuda
python -m face validate-data --manifest data/prepared-v2/episodes.jsonl
python tools/retarget_acceptance.py --before data/prepared-corrected --after data/prepared-v2 --out runs/rig-v2-review/acceptance-v2.json
```

The output directory must be new. `episodes.jsonl` is the complete usable manifest; `text_episodes.jsonl` references the same arrays but selects clips with source text and imitation targets. `preparation.json` records source hashes, settings, split changes, supervision coverage and limitations. `excluded.jsonl` records rejected clips; low-quality MMHead arrays remain available for inspection but are omitted from the usable manifests. No training is performed.

A usable clip contains at least one consecutive pair of valid frames; only valid runs contribute supervision. Coverage counts include available forecast starting frames at each horizon, complete one-second windows, and complete delayed regulation windows. `source_coverage` includes excluded clips and exposes differences in retention across the MMHead source families.

Express4D channels are mapped by CSV name to the canonical 51 controls and checked against companion NPY files. Live Link timecodes include fractional **frames**, not fractional seconds. Trajectories are linearly resampled onto the 60 Hz clock; recording gaps and samples beyond the final source timestamp are masked. Available source captions become instructions at clip start. Captions' POS tags are discarded. The 325 locally uncaptioned clips can supervise sensing, without invented text. Exact normalized captions and duplicate motion groups stay in one split. Original test clips stay held out, and validation comes from training groups. Participant IDs are absent, so participant independence remains unverified.

MMHead's 25 Hz motion is resampled to 60 Hz. Its source FLAME 2020 geometry is evaluated with zero identity, head/neck rotation and gaze. Expression and jaw parameters are measured from each subject's **neutral baseline**: per known MEAD/RAVDESS/Multiface participant, or per CelebV source video. The baseline is the per-parameter median of the group's calmest 10% of frames, pooled from its neutral, calm or `E003_Neutral` clips (all clips when none exist), and read in a pre-pass that includes gated-out clips. Groups under 50 source frames keep a zero baseline; every row records its group, method and baseline. The displacement is fitted to the rig's bounded controls and nonlinear pair correctives by a two-metric projected Newton solver with an L1 term. Fitting uses 68 landmarks and samples from all 16 skin regions. A frame is valid when landmark RMS and the RMS over **all** skin vertices are at most 2 mm, and, when the source moves at least 1 mm RMS, the surface residual is at most half of that motion, so a zero fit cannot pass a moving face. Neutral gaze is an explicit canonicalization assumption, not a measured gaze label. The two task lists overlap: each underlying motion is converted once, with all original split assignments retained.

`preparation.json` reports per-family semantic diagnostics: retention, retention by source jaw pitch, the share of frames below the labeler's neutral threshold, mean controls and share at the upper bound, antagonist co-activation and baseline magnitudes. `tools/retarget_sweep.py` chose the L1 weight 4e-7 on 20,000 seeded frames: the smallest swept weight with antagonist co-activation under 1% (0.15%). It raises median landmark RMS by 0.35 mm, beyond the 0.1 mm sweep criterion, and lowers retention on that sample from 69% to 43%; this trade-off is recorded, not tuned away. On 200 of those frames the solver matches SciPy L-BFGS-B to within 0.04 µm landmark RMS at the 95th percentile.

MMHead splits are regenerated by source video and known MEAD/Multiface/RAVDESS actor, with a fixed seed. These are **not** its published benchmark splits; celebrity identity across different videos is unavailable. Full-clip action/emotion/expression descriptions are instructions, not causal self-reports. Other source annotations remain metadata. The local KeyframeFace clone contains generated inference examples rather than the captured dataset and is excluded.

Recorded/retargeted motion is used as a desired imitation display where text exists. No actuator commands, gain targets, self-reports, denoised ground truth, or synthetic noise are invented. PCA and strain are computed by the loader using the calibrated rig. Summary-to-language alignment still requires separately timestamped self-report targets. Source dataset licenses continue to apply to derived arrays.

MMHead controls depend on the exact destination rig: its hash is checked before feature construction. After changing and calibrating the rig, rerun preparation into a fresh directory. Data preparation and its quality masks do not perform rig correction. Numeric preparation defaults are in [preparation.toml](src/face/preparation.toml); `--settings` accepts explicit overrides, and `--limit` is reserved for development checks.

The local v2 rebuild has 34,270 usable episodes (28,257 train, 2,770 validation, 3,243 test) and 2,838 excluded clips, against 21,915 and 15,193 in `data/prepared-corrected/`. Valid-frame retention by family is Express4D 99.6%, CelebV-HQ 47.6%, CelebV-Text 40.9%, MEAD 45.7%, RAVDESS 35.7% and Multiface 26.3% (v1: 36.4%, 19.4%, 4.7%, 25.8% and 58.0%). Multiface fell because its median motion is only 2.2 mm and the relative gate alone rejects 51% of its frames. The acceptance targets pass: Express4D is unchanged, the largest antagonist co-activation is 0.05% (v1: 84% for jawLeft+jawRight), 59.9% of frames above 0.142 rad source jaw pitch are kept (v1: 0%), and all 6 emotions raise their prototype channels against the same actor's neutral clips. That last check also passed on v1, so it guards against regressions without showing the baseline helps. A usable clip may still contain masked frames; it only guarantees at least one valid consecutive pair. Bundles built with version 1 rigs (`data/prepared/`, `data/prepared-corrected/`) cannot be loaded with the v2 rig.

## Timestamped language targets

The local source audit is in `data/self-report-source-audit.json`. All 179,515 MMHead text annotations and local text/JSON files were inspected; none supplies timestamped facial self-report targets. The audio archive contains speech without report transcripts and was indexed, not transcribed. KeyframeFace's example model responses are generated coefficients, not self-reports.

The prepared human-review queue is `data/self-report-queue-v2/`. It selects up to 120 clips per dataset, split 80%/10%/10% across train/validation/test, with round-robin coverage of available current activity groups. These are starter annotation counts, not a claim of sufficient training data. Each task ends at the last frame of a complete 60-tick alignment window. Source captions and future frames are hidden; previews replay causal realized motion through the same tissue dynamics as feature construction. These previews are reconstructions, so skip tracking failures or implausible deformation.

```powershell
python -m face label-reports --queue data/self-report-queue-v2
# Open http://127.0.0.1:8765 in your browser. Ctrl+C stops the server.
```

The earlier `data/self-report-queue/` responses are bound to the version 1 rig and cannot be imported; review those clips again in the v2 queue.

Enter a reviewer alias, replay the prefix, and write one short first-person description of the **current visible face state**, optionally including a change visible within that prefix. Do not infer intentions, causes, future actions, subjective feelings or sensations. Do not describe teeth or tongue. MMHead gaze was canonicalized, so omit it. Skip ambiguous cases. Confirm that you reviewed the prefix, then save; accepted/skipped responses persist in `responses.jsonl` and can be revised. The pinned Qwen tokenizer enforces the 64-token target limit, including EOS; no replacement language model or generated label suggestion is used.

These are **human observer descriptions**, recorded with `human_observer_causal_prefix` provenance. They can supervise the model's narration of its visible state; they cannot establish participant subjective or proprioceptive reports. Such reports would require new participant recordings. Pending tasks never count as supervision.

After reviewing some tasks:

```powershell
python -m face import-reports --queue data/self-report-queue-v2 --out data/alignment-reviewed
python -m face validate-data --manifest data/alignment-reviewed/alignment_episodes.jsonl
# After sensing/control training, initialize alignment from the matching control checkpoint:
python -m face train --mode alignment --manifest data/alignment-reviewed/alignment_episodes.jsonl --rig assets/rig_v2.npz --checkpoint runs/control.pt --out runs/alignment.pt --offline
```

Import creates a new complete `episodes.jsonl` and an `alignment_episodes.jsonl` view containing labeled episodes; numerical arrays and original splits stay unchanged. Each accepted report retains its exact timestamp, prefix start, reviewer, review time and rig/array hashes. Changed sources, rigs or configuration require a fresh queue and review. Use the imported complete manifest for joint training so it retains the new report targets. Validation/test reports stay held out. Empty instruction streams remain empty; they do not crash Qwen or gain invented instructions. When an alignment window lacks instruction text, projector RMS calibration can use its training report as an ordinary-text reference, without supplying that target to the expression trunk.

To prepare another batch, choose a new directory:

```powershell
python -m face prepare-reports --manifest data/prepared-v2/episodes.jsonl --rig assets/rig_v2.npz --out data/another-report-queue --tasks-per-dataset 240
```

Selection is deterministic; a larger queue contains some previously selected clips. Keep one response record per task using the interface, and avoid importing the same task twice. The importer refuses an empty set of accepted reports and never starts training.

## Reflex–regulation v2

V2 uses canonical 60 Hz motion from the prepared releases. Start by preparing a replay manifest and training the felt controller.

```powershell
python -m face prepare-reflex --source data/prepared-v2/text_episodes.jsonl --out data/reflex/observed.jsonl
python -m face train-reflex --stage 0 --manifest data/reflex/observed.jsonl --rig assets/rig_v2.npz --out runs/reflex-0.pt --device cuda --offline
```

For regulation, create a second JSONL manifest with one authored scenario per row. Each row pairs a felt source with a calm or attentive source. Paths resolve relative to this manifest. The NPZ files use the existing `time`, `realized` and optional `valid` arrays with the canonical control order. Keep each source clip and each scenario ID in one split. Pair variants by changing persona and tier while keeping their scenario ID and split.

```json
{"id":"accusation-naive-01","split":"train","family":"accusation","scenario":"found-keys","profile":"You are nervous under pressure and try to sound composed.","persona":{"reactivity":0.8,"guilt_sensitivity":0.9,"self_control":0.4,"deception_skill":0.2},"event":"An officer says they found your keys at the scene.","key_token":6,"felt":"motion/alarm.npz","calm":"motion/attentive.npz","tier":"partial","onset_tick":10,"decision_ticks":[46,51,58],"frames":120,"trace":"The mention of the keys catches me off guard. I should answer calmly.","reply":"Where exactly did you find them?"}
```

- **Scenario families** include `accusation`, `bad_news`, `bluff`, `polite_disappointment`, `suppressed_anger`, `suppressed_laughter`, `innocent_confusion`, and `reassurance`. For a genuine reaction without a mask, set `tier` to `none`. Mask tiers are `success`, `partial`, and `failure`.
- **Timing** uses 60 Hz ticks. `key_token` is zero-based in the tokenized event. Optional `event_tick` defines when that token arrives. `onset_tick`, `peak_tick` and values in `decision_ticks` are relative to that arrival. Supply observed decision durations in `decision_ticks` to sample from them. Optional `felt_start` and `calm_start` select the source frames. To train afterglow, add an absolute `release_tick` and include enough ticks after it.
- **Targets** are compiled during training with regional ramps, timing jitter, affect leakage, lip pressure and blink cues. Optional `amplitudes` maps v2 group names to peak values. `leak`, `lip_press`, `effort_seconds`, and `afterglow_seconds` override synthetic target defaults.
- **Deliberation** uses a reviewed Qwen3.5 thinking trace in `trace` and the public response in `reply`. Keep the two text fields separate and omit model delimiters. Use a consistent persona and decision across the trace and motion specification. Trace review and scenario authoring are external inputs. Stage C requires a trace and uses a public reply for language alignment when supplied. Optional `sentence_targets` gives `after_reply_token` (a one-based token count), 115 `delta` values, and one `arousal` value, bounded to ±0.1.

```powershell
python -m face train-reflex --stage A --manifest data/reflex/scenarios.jsonl --checkpoint runs/reflex-0.pt --rig assets/rig_v2.npz --out runs/reflex-a.pt --device cuda --offline
python -m face train-reflex --stage B --manifest data/reflex/scenarios.jsonl --replay data/prepared-v2/text_episodes.jsonl --checkpoint runs/reflex-a.pt --rig assets/rig_v2.npz --out runs/reflex-b.pt --device cuda --offline
python -m face train-reflex --stage C --manifest data/reflex/scenarios.jsonl --checkpoint runs/reflex-b.pt --rig assets/rig_v2.npz --out runs/reflex-c.pt --device cuda --offline
python -m face evaluate-reflex --manifest data/reflex/scenarios.jsonl --checkpoint runs/reflex-c.pt --rig assets/rig_v2.npz --device cuda --offline
```

Use `--resume` with the same stage, split and manifests to restore optimizer and progress state. For Stage D, tune regional values using a TOML override passed as `--reflex-settings` to chat and evaluation. Compare held-out clips and review the felt and shown faces together. Stage D does not update model weights. Optional Qwen LoRA is outside the frozen 8-bit training stages.

Phase 3 thought feedback is off by default. Set `thinking_feedback = true` under `[regulator]` in the v2 settings for training and chat to let later thinking tokens feed the felt controller after the initial reflex window. The sentence head activates in chat after Stage C has seen explicit sentence targets.
