\## Setup



\- \*\*Face model:\*\* an ARKit-style blendshape mesh (or FLAME) with an actuation plant between command and realized state. The plant adds lag, smoothing, saturation, cross-AU coupling, asymmetry, and noise.

\- \*\*Later upgrade:\*\* a muscle-driven soft-tissue sim. There is precedent for a network that maps FACS AUs to muscle and jaw activations driving a biomechanical face simulation.

\- \*\*Rates:\*\* trunk at render rate (60–120 Hz), brain lag simulated at 0.3–1 s, summary tokens at 10 Hz plus event triggers (onset, apex, offset). Model sizes and tap depth k=4 are starting points, as before.

\- \*\*Fast-route targets:\*\* emotion and AU trajectories labeled from text. Express4D offers ARKit blendshape motion driven by LLM-generated natural-language instructions, and another work provides blendshape coefficients paired with detailed textual descriptions plus an LLM-driven text-to-animation baseline.

\- \*\*Plant dynamics:\*\* learned by self-play in simulation. Emo's team had the robot move randomly in front of a camera to learn its self-model, and this is the same idea without the camera.

\- \*\*Event labels:\*\* rule-derived from realized state (onset, apex, offset, asymmetry, AU co-activation such as AU6+AU12 for a smile). Self-report captions are templated from the logs, and an LLM may paraphrase the wording only.

\- \*\*Regulation data:\*\* context and reaction pairs with a target display (polite smile, suppressed startle, blended surprise and amusement), annotated by an LLM and checked by human raters. Held-out paraphrases and contexts are kept separate.



\## Experiments



| ID | Question | Setup | Metrics |

|---|---|---|---|

| F1 | Does the language stack hurt expression control? | Control-only expression controller vs. full model on LLM-labeled targets | AU tracking error, onset/apex/offset timing error, smoothness, saturation violations |

| F2 | Is the fast route fast and reliable? | Streamed text, including revisions. Baselines: brain-only route, full-sentence text-to-expression model | Word-onset-to-first-AU-change latency, AU F1, false triggers on prefixes, retraction behavior |

| F3 | Is the shared language front better than a small encoder? | Tap depth k in {0, 2, 4, 8} plus a learned layer mix; frozen vs. LoRA; vs. a 20–50M encoder | Accuracy on held-out paraphrases, latency, memory, LLM ability regression |

| F4 | Does the slow route improve appropriateness? | Suppress, damp, blend, and mask tasks. Baselines: fast-only, slow-only (LLM to AU after lag), fast+slow without FiLM | Regulation success, human-rated appropriateness, time-to-regulate, over-regulation rate |

| F5 | Does leakage emerge realistically? (exploratory) | Vary brain lag over {0.1, 0.3, 0.6, 1.0} s | Leakage duration and amplitude, human-rated naturalness |

| F6 | Does sensing realized state help self-report? | Input variants: commanded AUs only, realized state only, both. Baseline: zero-shot LLM on text-serialized AU values | Event F1, hallucination rate, abstention calibration |

| F7 | Can it forecast its own expression? | Predict trajectory at 100–500 ms horizons from onset | Trajectory error, apex-timing lead time |

| F8 | Which design choices matter? | Shared trunk vs. separate encoders; modular vs. monolithic backbone; concatenation vs. cross-attention vs. FiLM; plant fidelity sweep (ideal to noisy and coupled) | F1 and F6 metrics, latency, parameter count |

| F9 | Is it robust to tricky text? | Negation, sarcasm, conflicting emotions, rapid streams | False-trigger rate, AU jerk, anatomical plausibility, time to settle |

| F10 | Do people find it natural? | 30–40 raters, diverse, comparing full model with fast-only, slow-only, and no-leakage variants | Naturalness, appropriateness, timing, trust, preference |

| F11 | Does it survive a plant upgrade? (optional) | Swap the actuation layer for muscle-driven soft tissue; zero-shot vs. fine-tuned trunk | F1 and F6 metrics |



F6 and F8 test the central claim. If realized state doesn't beat commanded-only input, the sensing loop adds nothing.



\## Ablations

\- α scale for language-loss gradients into the trunk

\- fixed-rate vs. event-triggered summaries (onset, apex, offset)

\- summary tokens K = 4, 8, 16

\- trunk window length

\- next-state loss on or off

\- AU representation: 52 blendshapes vs. FLAME parameters

\- plant parameter sweeps (lag, noise, coupling)



\## Phases and go/no-go

1\. \*\*P1:\*\* build the plant and train the expression controller, F1. Proceed if tracking within plant limits is reproduced.

2\. \*\*P2:\*\* F6, F7, F8. Proceed if self-report F1 is high (I'd start at 0.9, an illustrative threshold), hallucinations are low, and realized-state input beats commanded-only.

3\. \*\*P3:\*\* F2–F5 and F9. Proceed if the fast route beats the brain-only route on latency, paraphrase generalization beats the small-encoder baseline, and regulation improves appropriateness over fast-only without added jitter.

4\. \*\*P4:\*\* F10, plus F11 if pursued. No gate defined.



\## Main risks

\- \*\*Subjective targets:\*\* the "correct" reaction to a sentence is subjective, and acted or LLM-generated datasets inherit biases.

\- \*\*Trivial sensing loop:\*\* a too-clean plant makes realized state equal to commanded state, so sharing the trunk would add nothing. The plant sweep in F8 tests this.

\- \*\*Text edge cases:\*\* negation, sarcasm, and revised prefixes are the likeliest place for the fast route to fail (F2, F9).

\- \*\*Evaluation:\*\* naturalness needs diverse human raters, since display rules vary across cultures.

\- \*\*Misuse:\*\* regulated or masked expressions could be used to mislead. I'd keep research and demos transparent about what the system is doing.

