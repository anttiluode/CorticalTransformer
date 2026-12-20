# CorticalTransformer — from routing to learned self-regulation

A continuous, cinematic Manim explainer of the repository through Phase 4A. Bioluminescent vectors and isometric modules, moving camera, sequential routing, quantitative result reveals, original schematic cortical circuits, and a final proposed Phase 4B experiment.

Color language: **cyan** = content/routing; **gold** = context/control; **violet** = persistent state; **coral** = outcome error; **green** = successful outcome or preserved structure.

## Build it on Windows

From the repository root in Command Prompt, install Manim Community (tested against the 0.19.0 Python API; use Python 3.11 or 3.12 if your current Python has dependency installation issues). A separate virtual environment is recommended if your training environment has other pinned libraries.

```bat
python -m pip install -r manim\requirements.txt
manim\render.bat preview
manim\render.bat
```

The preview is low-resolution. The second command renders 1080p60. You can also invoke Manim directly:

```bat
python -m manim -ql --media_dir manim/media manim/cortical_film.py CorticalFilm
python -m manim -qh --media_dir manim/media manim/cortical_film.py CorticalFilm
```

Expected final output: `manim/media/videos/cortical_film/1080p60/CorticalFilm.mp4` (if Manim's default quality profiles are used). Preview is in `480p15`. Add `--save_sections` to obtain chapter clips and an index for editing. All artwork is created by Manim. **No images, no external assets, no LaTeX or audio files are needed.** The film is designed to work silently, with a companion optional narration script in [NARRATION.md](NARRATION.md). Keep repository result files in place; the script loads them by paths relative to itself.

If you have not installed Manim before, see the [Manim Community installation guide](https://docs.manim.community/en/stable/installation.html). The source uses the Cairo renderer; no OpenGL/GPU required.

## The film

| Chapter | Visual story |
|---|---|
| 01 | A vertical stack unfolds into a real six-neighbor 2×2×2 lattice. |
| 02 | Two gated units write a residual direction; common/contrast vectors and ridge versus Procrustes geometry. |
| 03 | Laminar cortical hypothesis: contextual Q, lateral K, feedforward V; compatibility → competitive gain → value gating and local recoding. |
| 04 | Separate controller, synchronous spatial routing, and the measured fixed-norm cue-direction intervention. |
| 05 | The proposed L5–higher-order-thalamus loop and L6b's two functional roles; depressing versus facilitating synapses illustrated qualitatively. |
| 06 | Phase 3: state-only command transplant and measured persistence curves. |
| 07 | Phase 4A: the hidden rule changes; the controller sees action/outcome error only. A replay of its actual learned scalar update distinguishes single from repeated contradictions. |
| 08 | Measured held-layout rule inference, false switches, genuine reversal recovery and clean-feedback transfer. |
| 09 | Proposed 2×2 childhood/ecology experiment; no Phase 4B results implied. |

The film uses timed transitions, camera motion, path animation and readable holds rather than narration-dependent timing. Expect roughly a few minutes (duration depends on render settings and section options).

## Receipts and accuracy of the comparisons

- The Phase 3 cue scores, memory transplant, and horizon numbers are read directly from `results/phase3/frozen_audit.json`, `memory_transfer.json`, and `memory_horizon.json`.
- Phase 4A bar charts and reversal curves are computed from all three runs in `results/phase4a/summary.json`. Values are means across the three seed/body pairs, not error bars or trial-level independence claims. The controlled replay is computed using the saved seed-0 adaptive weights and the exact signed error update in `reversal.py`, with a scripted action and reward history; it is a counterfactual replay, not an observed trial trajectory. An actual sign change means a change in the preferred action, not an executed switch in that fixed-action demonstration.
- The small normalization strip is a worked **illustrative** example: positive unnormalized route strengths 2, 1, 0.5 and null strength 1. Their shares sum to 1 (the actual route sum is <1 when the null share is excluded), not a measured neural activity trace. The code uses softplus scores, whereas the paper discusses the functional sequence, generally not the identical equations.
- The introductory geometry uses the seed-1 ratios/cosines reported in Antti's supplied *Platonic operations and the cortex* synthesis (ratio .22→.59; cosine −.09→+.94). Their arrows are constructed from those reported values with separate normalized common-vector magnitude; the chosen Procrustes rotation is illustrative. The raw originating bridge vectors are not in this repo. The 27/33 typed-state crossovers are from the [PortablePlatonicLLMoperations README](https://github.com/anttiluode/PortablePlatonicLLMoperations); do not conflate this patch with the lattice or claim a completed foreign weight transfer.
- The fast lattice's remembered command is a within-model state intervention. The slow state is an engineered leaky register, **not** L6b synaptic facilitation. The Phase 4A controller is a designed scalar binary evidence accumulator with learned update coefficients, not a learned general-purpose brain simulator or a sensory predictive-coding network. Fixed and adaptive accuracy are almost tied, and the adaptive controller is more conservative. The initialization/reset/shuffled baselines matter.
- Brain diagrams are original conceptual schematics, not reproduced paper figures, recordings, or anatomical models. The synaptic curves are qualitative; their axes are not calibrated by experimental physiology. The fast/slow roles are the authors' proposed interpretation.

## Scientific reading that motivated the film

These are links to the discussed literature, not claims that the brain executes our source code.

- König & Negrello (2026), [The neuroscience of transformers](https://doi.org/10.1007/s11571-026-10566-5). The proposed laminar correspondence and ordered three-stage motif; their own abstract explicitly frames the mapping as hypothetical.
- Zolnik, Eickholt, Molnár & Larkum (2026), [The layer 6b theory of attention](https://doi.org/10.1016/j.neuron.2025.11.024). Proposed L6b engagement and sustained attention via cortico-thalamo-cortical loops, activity-dependent facilitation, relative isolation from direct sensory thalamic input, and a possible circuit-level account of precision weighting. See their section on sustained attention and predictive coding. This is a Perspective, not direct proof of the complete theory.
- Mante et al. (2013), [Context-dependent computation by recurrent dynamics in prefrontal cortex](https://doi.org/10.1038/nature12742). Population dynamics can select and integrate noisy inputs depending on task context; inspiration for separating what is represented and how it is read.
- Haxby et al. (2011), [A common, high-dimensional model of the representational space in human ventral temporal cortex](https://doi.org/10.1016/j.neuron.2011.08.026). Hyperalignment in human fMRI provides a representational-geometry analogy to cross-model alignment; it does not demonstrate transferable biological operations.
- Carrillo-Reid et al. (2019), [Controlling Visually Guided Behavior by Holographic Recalling of Cortical Ensembles](https://doi.org/10.1016/j.cell.2019.05.045). Causal ensemble recall after stimulation of pattern-completion neurons; a conceptual contrast with two edited artificial units, not evidence that two neurons are a universal biological minimum.
- [Phase 2](../DEVELOPMENT.md), [Phase 3](../PHASE3.md), [Phase 4A](../PHASE4A.md). The measured artificial system and its limitations.

## Local validation

```bat
python -m py_compile manim/cortical_film.py manim/film_data.py
python manim/film_data.py
```

The numerical replay was independently checked against the controller's actual update method in `reversal.py`. The source was statically checked and Manim 0.19.0's relevant signatures inspected. The full film has **not** been rendered in the authoring environment because the Linux Manim install stopped at missing Pango development libraries; use the preview command for the first visual check.
