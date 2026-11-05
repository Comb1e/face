# Episode interface

The implementation consumes prepared data. It does not record participants or convert external datasets automatically. Keep recordings, numerical arrays and manifests in ignored `data/`.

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
