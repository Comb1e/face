## Fixed choices

- **Model:** FLAME 2023, for research use only. Per the FLAME site, the FLAME 2023 Open model was released under CC-BY-4.0, while earlier versions remain non-commercial research only, and conversion code for the expression parameters is provided. If a commercial need ever arises, you can convert later.
- **Identity:** the generic model with β=0, one fixed face.
- **Head:** fixed, with global rotation and neck at zero. FLAME has 4 joints (neck, jaw, eyeballs) and returns 5023 vertices. One paper reports that FLAME 2023 includes deformations due to jaw rotation within the expression blendshapes. Check in your file whether expression components alone can open the mouth. If they can, leave the jaw joint at zero.
- **Eyes:** only the eyeball joints move, driven by the eyeLook coefficients.

## AU vector (51 dims, ARKit naming, minus tongueOut)

The 12 gain groups from the intent head partition these exactly:

| Group          | Coefficients                                                                             | Count |
| -------------- | ---------------------------------------------------------------------------------------- | ----- |
| Brow raise     | browInnerUp, browOuterUp L/R                                                             | 3     |
| Brow lower     | browDown L/R                                                                             | 2     |
| Lids           | eyeBlink, eyeWide, eyeSquint L/R                                                         | 6     |
| Cheeks         | cheekSquint L/R                                                                          | 2     |
| Gaze           | eyeLook Down/In/Out/Up L/R                                                               | 8     |
| Nose           | noseSneer L/R                                                                            | 2     |
| Smile          | mouthSmile, mouthDimple L/R                                                              | 4     |
| Frown/press    | mouthFrown, mouthPress, mouthStretch L/R                                                 | 6     |
| Jaw/mouth open | jawOpen, jawForward, jawLeft, jawRight, mouthClose, mouthLowerDown L/R, mouthUpperUp L/R | 9     |
| Pucker/funnel  | mouthPucker, mouthFunnel, mouthLeft, mouthRight                                          | 4     |
| Lip roll/shrug | mouthRollLower/Upper, mouthShrugLower/Upper                                              | 4     |
| Cheek puff     | cheekPuff                                                                                | 1     |

## Building the AU-to-mesh mapping

1. **Landmark targets:** for each AU (mirror the L/R pairs), specify displacement vectors on the 68 landmarks that FLAME tooling extracts from the mesh via landmark embeddings. Starting guesses: jawOpen is about 30 mm of chin drop, smile about 10–15 mm of corner lift, brow raise about 8–12 mm. These are my assumptions, to be tuned visually.
2. **On-manifold solve:** for each AU, find expression coefficients by ridge regression that reproduce those landmark displacements. Use bounded coefficients and a small L2 prior, so the shapes stay realistic. Then define ΔV_i as the resulting vertex offsets.
3. **Hand correction:** polish the worst shapes in Blender. The FLAME site mentions a FLAME Blender add-on for this.
4. **Correctives:** add 10–20 pairwise corrective shapes for the strongest nonlinear combinations, for example jawOpen with mouthClose or pucker.

## Runtime stack per tick

Command → actuation plant → realized AUs a → V_blend = V0 + ΣaᵢΔVᵢ + correctives → eyeball rotation from eyeLook → secondary dynamics → final mesh V → features.

For the secondary dynamics, partition the face into 16 patches: forehead, both brows, both eyes, both cheeks, nose, both nasolabial regions, upper lip, lower lip, both mouth corners, and chin. Each vertex follows its displacement from the neutral mesh through a second-order filter. The stiffness is my guess: ω about 15–20 Hz for lips and corners, 8–12 Hz for cheeks, and 6–10 Hz for the chin, with ζ around 0.5–0.9. Compute strain from V, not from V_blend.

Teeth are not part of FLAME. Add simple rigid upper and lower tooth meshes if you render open-mouth frames for humans. Skip the tongue.

## Dimension updates

- **State stem input:** 51 realized AUs + 51 velocities + 51 previous commands + 32 PCA + 16 strain = 201.
- **Expression head:** outputs 51.
- **Forecast head:** 4×51 + 1 + 12 = 217 outputs.
- **Next-state head:** predicts 99 dims.
- **Unchanged:** the state head (25), the intent head (109), and the total parameter count at the precision I've given.

## Acceptance tests

1. Landmark RMS error per AU under about 2 mm against its targets.
2. Left/right pairs mirror each other.
3. No lip penetration when mouthClose is active.
4. Pairwise combinations stay within a vertex-displacement bound.
5. The plant's step response matches its configured bandwidth.
6. Regressing strain and PCA on the 51 realized AUs gives R² clearly below 1 (I'd start with 0.9 as a threshold). If it's near 1, strengthen the secondary dynamics.

## Rendering for human studies

FLAME's textures have their own license (the site lists a separate Texture License), so check it before use. Eyeballs need a simple iris texture. For automatic evaluation, stay in AU space, as before.

If teeth or licensing become a problem later, Google's GNM Head might be an alternative. A blog write-up describes it as Apache 2.0, with 383 expression blend shapes and separate teeth components. I haven't checked that against the official release.

Below are the complete field layouts. All thresholds and prototype values are starting values to tune by inspecting label histograms, not validated settings.

## Shared conventions

- **AU order (51):** ARKit alphabetical, minus tongueOut. Indices 0–4 are brow (browDownL/R, browInnerUp, browOuterUpL/R), 5–7 cheek (cheekPuff, cheekSquintL/R), and 8–21 eye (eyeBlink, LookDown, LookIn, LookOut, LookUp, Squint, Wide, each L then R). Indices 22–25 are jaw (jawForward, jawLeft, jawOpen, jawRight), 26–48 are mouth, and 49–50 are noseSneerL/R. The mouth block is in this order: mouthClose, DimpleL/R, FrownL/R, Funnel, Left, LowerDownL/R, PressL/R, Pucker, Right, RollLower, RollUpper, ShrugLower, ShrugUpper, SmileL/R, StretchL/R, UpperUpL/R.
- **Groups (G1–G12):**
  - G1 brow raise {2,3,4}
  - G2 brow lower {0,1}
  - G3 lids {8,9,18–21}
  - G4 cheeks {6,7}
  - G5 gaze {10–17}
  - G6 nose {49,50}
  - G7 smile {27,28,43,44}
  - G8 frown/press {29,30,35,36,45,46}
  - G9 jaw/mouth open {22–26,33,34,47,48}
  - G10 pucker/funnel {31,32,37,38}
  - G11 lip roll/shrug {39–42}
  - G12 cheek puff {5}
- **Group activation:** A_g = max of the realized AUs in group g.
- **Intensity:** I(t) = L2 norm of the 41 realized AUs, excluding gaze (10–17) and blink (8, 9).
- **Labels:** all computed from the noise-free realized simulator state. The trunk sees noisy observations, so the heads also learn denoising.

## State head (25)

| Idx   | Field                                                                             | Activation | Label definition                                                 | Loss (weight)                              |
| ----- | --------------------------------------------------------------------------------- | ---------- | ---------------------------------------------------------------- | ------------------------------------------ |
| 0–3   | Stage: neutral, onset, apex, offset                                               | softmax    | See stage rule below                                             | CE, label smoothing 0.05 (1.0)             |
| 4–11  | Emotion: neutral, happiness, sadness, anger, fear, surprise, disgust, mixed/other | softmax    | See prototype rule below                                         | CE (1.0)                                   |
| 12–23 | Group-active flags, G1…G12                                                        | sigmoid    | On when A_g ≥ 0.20, off when < 0.12 (hysteresis)                 | BCE, pos_weight (1−p)/p capped at 10 (1.0) |
| 24    | Asymmetry                                                                         | sigmoid    | Σ_p \|a_L − a_R\| / (Σ_p max(a_L, a_R) + 0.05) over 14 L/R pairs | MSE (0.5)                                  |

- **Pairs for asymmetry:** (0,1), (3,4), (6,7), (8,9), (18,19), (20,21), (27,28), (29,30), (33,34), (35,36), (43,44), (45,46), (47,48), (49,50). Gaze is excluded.
- **Stage rule:** neutral when I drops below 0.10 (leaving neutral at 0.15, with hysteresis). Otherwise, with dI/dt smoothed over 100 ms, onset when dI/dt > +0.5 s⁻¹, offset when < −0.5 s⁻¹, and apex when |dI/dt| ≤ 0.5 s⁻¹. A 3-frame median filter removes flicker.
- **Emotion rule:** neutral when the stage is neutral. Otherwise take the cosine similarity between the 41 non-gaze, non-blink AUs and each prototype, and choose the best. If the best similarity is below 0.5 or beats the runner-up by less than 0.1, label it mixed/other.
- **Prototypes (coarse FACS-style, my approximations):**
  - happiness: smile 0.8 + cheekSquint 0.6
  - sadness: browInnerUp 0.7 + mouthFrown 0.6 + mouthShrugLower 0.4
  - anger: browDown 0.8 + eyeSquint 0.3 + mouthPress 0.6
  - fear: browInnerUp 0.7 + browOuterUp 0.5 + eyeWide 0.8 + mouthStretch 0.5 + jawOpen 0.3
  - surprise: browInnerUp 0.8 + browOuterUp 0.8 + eyeWide 0.7 + jawOpen 0.6
  - disgust: noseSneer 0.7 + mouthUpperUp 0.6 + browDown 0.3

## Forecast head (217)

| Idx     | Field                                                                                                                                                 | Activation                                                     | Label definition                                                           | Loss (weight)                                           |
| ------- | ----------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------- | -------------------------------------------------------------------------- | ------------------------------------------------------- |
| 0–203   | Future realized AUs at four horizons. Index = h·51 + i, with h = 0…3 for +100, +200, +300, +500 ms (6, 12, 18, 30 frames at 60 Hz) and i the AU index | â = clip(a_t + tanh(o), 0, 1), a residual on the current state | Realized a\_{t+h}, masked past episode end                                 | Huber (δ=0.1); horizon weights 1.0, 1.0, 0.8, 0.6       |
| 204     | Time-to-apex                                                                                                                                          | sigmoid × 1.0 s                                                | Time until the next apex-labeled frame, capped at 1.0 s; 0 if already apex | Huber; one-sided hinge when no apex occurs within 1.0 s |
| 205–216 | Peak group activation over the next 1.0 s, G1…G12                                                                                                     | sigmoid                                                        | max of A_g over [t, t+1 s]                                                 | MSE (1.0)                                               |

Fields 205–216 replace the vaguer "per-group apex amplitude" in my earlier wording. This definition is well-defined at every tick.

## Intent head (109)

| Idx    | Field          | Activation  | How it is used                                                                           | Neutral value | Regularization                                       |
| ------ | -------------- | ----------- | ---------------------------------------------------------------------------------------- | ------------- | ---------------------------------------------------- |
| 0–95   | z_int          | linear      | Feeds six per-block Linear(96→1024) FiLM maps, each giving a scale and shift of 512 dims | 0             | L2 1e-3; zeroed with probability 0.2 during training |
| 96     | g_lang         | sigmoid     | Multiplies the output of the three cross-attention layers (2, 4, 6)                      | 1             | prior 0.01·(g−1)²                                    |
| 97–108 | Gains m_1…m_12 | 1.5·sigmoid | Per-group multiplier: c*i = clip(m*{g(i)}·a\*\_i, 0, 1)                                  | 1             | prior 0.01·(m−1)²                                    |

- **Neutral intent:** fixed constants z=0, g=1, m=1. Stage B trains with them, so they don't come from the head.
- **Initialization:** final-layer weights near zero, g_lang bias +6 (σ≈0.9975), gains bias ln 2 (so 1.5σ = 1).
- **Training signal:** no direct labels for z_int. It is trained end-to-end through the differentiable plant with a regulation loss, a Huber loss between the realized AU trajectory and the target display over the 2 s after a brain response, plus a jerk penalty and the priors above. Where a dataset provides a target gain profile (suppress ≤ 0.3, amplify 1.2–1.5), add it as an optional auxiliary loss.
- **Timing:** held between brain calls and low-pass filtered with τ=100 ms.

## The other two heads

- **Expression head (51):** index = AU index, sigmoid, giving the pre-gain target a*. The command is c*i = clip(m*{g(i)}·a*\_i, 0, 1). The loss is L1 against the target trajectory through the plant, weighted 2× in the first 300 ms after a trigger.
- **Next-state head (99):** indices 0–50 are a\_{t+1} (sigmoid), 51–82 are the 32 PCA displacement coefficients, and 83–98 are the 16 strain values. The last two blocks are standardized by training-set mean and standard deviation, with linear outputs. Loss weights are 1.0, 0.5, and 0.5, with Huber.

## Event triggers in terms of these fields

1. **Stage change:** the argmax of the stage logits changes class with probability above 0.5.
2. **Mismatch:** mean |c_i − a_i| over AUs with c_i > 0.2 exceeds 0.15.
3. **Imminent apex:** forecast field 204 × 1.0 s falls below 0.15 s.

I can fold all of this into the spec spreadsheet if you want one place for it.
