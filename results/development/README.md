# Phase 2 results — 20 December 2026

**Phase 3 correction:** the weak-cue rows below scale query/rule but not role flag, hence mix amplitude and direction. See [the corrected axis audit](../../PHASE3.md) for pure uniform scaling and fixed-norm direction-only tests. Historical receipts are unchanged.

**63 trained models, 3 seeds per arm per task.** NumPy CPU runs on the 2×2×2 lattice, width 24, 2 heads, 4 synchronous cycles; 48 examples/update, Adam lr 0.003. Lookup: 400 updates, 384 eval examples. Switch: 650 updates, 256 eval examples. Mixed: 900 updates, 256 eval examples. Test sets are fixed, not used to select checkpoints. Each row equally weights the three seeds. Original Phase 1 receipts are preserved.

Separate pilot-style tasks use independent distributions. Cross-task comparisons are descriptive; training lengths differ.

## Training receipts
| Task | Variant | Seeds | IID | Held layout | All payloads correct (held) | Both changed-rule answers (held) | Cue ×0.25 | Value ×4 | Off IID |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| lookup | original | 3 | 95.5% | 99.3% | 97.2% | — | 40.9% | 45.1% | — |
| lookup | no_recode | 3 | 99.6% | 99.7% | 98.8% | — | 52.8% | 41.2% | — |
| lookup | exposed | 3 | 99.2% | 99.9% | 99.6% | — | 53.1% | 40.8% | 31.2% |
| lookup | isolated | 3 | 99.9% | 100.0% | 100.0% | — | 28.1% | 37.1% | 31.0% |
| lookup | recurrent | 3 | 99.7% | 99.6% | 99.3% | — | 44.5% | 44.6% | 28.6% |
| lookup | develop | 3 | 99.6% | 99.9% | 100.0% | — | 44.2% | 42.4% | 30.4% |
| lookup | abrupt | 3 | 99.8% | 100.0% | 100.0% | — | 48.8% | 42.1% | 31.9% |
| switch | original | 3 | 80.2% | 86.7% | 53.9% | 71.3% | 35.3% | 30.2% | — |
| switch | no_recode | 3 | 80.9% | 78.6% | 33.9% | 46.4% | 35.0% | 31.2% | — |
| switch | exposed | 3 | 94.8% | 99.3% | 93.5% | 96.3% | 45.2% | 44.0% | 25.4% |
| switch | isolated | 3 | 99.3% | 99.9% | 98.8% | 99.2% | 23.0% | 35.5% | 21.4% |
| switch | recurrent | 3 | 98.0% | 99.9% | 98.2% | 99.7% | 38.4% | 37.2% | 22.0% |
| switch | develop | 3 | 97.4% | 99.3% | 96.2% | 97.6% | 42.2% | 34.8% | 26.6% |
| switch | abrupt | 3 | 95.1% | 98.6% | 89.5% | 94.3% | 40.4% | 36.5% | 28.4% |
| mixed | original | 3 | 45.8% | 46.5% | 31.5% | 4.3% | 29.2% | 31.6% | — |
| mixed | no_recode | 3 | 56.2% | 54.2% | 41.0% | 8.6% | 29.8% | 32.0% | — |
| mixed | exposed | 3 | 64.1% | 58.9% | 46.9% | 13.8% | 37.1% | 32.0% | 21.5% |
| mixed | isolated | 3 | 61.2% | 56.2% | 47.4% | 10.8% | 25.3% | 33.3% | 18.2% |
| mixed | recurrent | 3 | 61.2% | 56.2% | 47.4% | 11.8% | 31.4% | 33.9% | 22.9% |
| mixed | develop | 3 | 63.2% | 57.9% | 47.1% | 14.2% | 32.0% | 35.7% | 20.3% |
| mixed | abrupt | 3 | 64.5% | 59.6% | 47.3% | 14.2% | 29.6% | 34.0% | 19.8% |

- [Balanced lookup baseline](balanced_lookup.json)
- [Balanced lookup controller arms](balanced_control.json)
- [Switch](switch.json)
- [Mixed](mixed.json)
- [Frozen original exclusion diagnostic](exclusion_diagnostic.json)
- [Crossed rule and split amplitude audit](controller_audit.json)
- [Mixed per-rule replay](mixed_rule_replay.json)

## The strongest result: split control and content cues

Select two distinct rules with different correct answers on the exact same operands and held-out layout. Only include contexts where both congruent cue trials gave correct answers; report the number of eligible contexts. Cross the cues so that one stream receives rule A and the other rule B. No weights are changed. This measures the rule actually followed under conflict, rather than merely the ability to predict two congruent prompts.

| Switch arm | Both canonical correct (total contexts) | Follows changed controller only | Follows unchanged controller when content changes | Query branch only: follows alt rule | MLP gain branch only: follows alt rule |
|---|---:|---:|---:|---:|---:|
| exposed | 580 | 48.6% | 47.2% | 44.1% | 1.6% |
| isolated | 592 | **98.8%** | **98.5%** | 58.3% | 24.6% |
| recurrent | 599 | **92.9%** | **90.5%** | 45.2% | 31.2% |
| develop | 592 | 55.5% | 55.3% | 47.6% | 2.1% |
| abrupt | 579 | 59.0% | 56.3% | 53.8% | 2.5% |

Rates are means across seeds, not pooled. The receipt also records unconditional changed-answer pairs and follow-content/neither outcomes. Path-specific interventions replay the exact alternate controller state at every cycle in the query projection or scalar recode gate alone, allowing downstream consequences to propagate. The high full controller effects do not decompose additively into the two branch effects. This is causal evidence for controller-initiated rule selection **within the trained synthetic model**, not evidence of an equivalent neural circuit in humans.

Critically, the matching recurrent arms differ in training exposure: recurrent (never sensory-connected) strongly favors the controller versus exposed (always sensory-connected). The non-learned-recurrent isolated arm performs even better, so learned recurrence is not necessary here.

## Cue amplitude: frozen drive intervention

Held-layout switch test, fresh present-query examples. Reduce either the content input cue, the controller input cue, or both to 0.25×; restore the other input exactly. All weights and all sensory payloads remain unchanged.

| Arm | Both weak | Content cue weak only | Controller cue weak only |
|---|---:|---:|---:|
| exposed | 40.6% | 77.6% | 44.4% |
| isolated | 1.8% | **96.2%** | 2.6% |
| recurrent | 29.0% | **96.1%** | 19.5% |
| develop | 32.8% | 81.2% | 11.6% |
| abrupt | 41.3% | 82.6% | 26.0% |

The old ratio perturbation identifies dependence on the controller cue; it does not establish a pure amplitude defect. Phase 3 corrects this interpretation. The values above use present-only held-layout contexts, not the IID stress table (which includes absent cases).

## Harder mixed-task limitation

On held-layout mixed arithmetic, mean accuracy by rule, present queries:

| Arm | Copy A | (A+B) mod 5 | (A−B) mod 5 |
|---|---:|---:|---:|
| original | 92.4% | 25.8% | 18.6% |
| no_recode | 98.2% | 30.6% | 31.6% |
| exposed | 100.0% | 36.2% | 38.5% |
| isolated | 100.0% | 35.3% | 30.5% |
| recurrent | 100.0% | 34.9% | 30.8% |
| develop | 99.6% | 36.6% | 35.4% |
| abrupt | 100.0% | 39.2% | 37.7% |

The controllers learn copying, not reliable modular arithmetic. Rule control evidence from the successful copy-A/B task must not be extrapolated to arbitrary transformations. Crossed-cue conditional subsets in the mixed task are small, as the audit documents.

## Verdict, with failed predictions included

1. **The exclusion confound was consequential.** The old frozen lattice follows allowed target changes with 97.2% accuracy versus 30.5% on excluded targets. New balanced-layout retrieval works nearly perfectly across all arms. The new comparison does not isolate a particular part of the old MLP.
2. **Control/content separation works well on the new switch task.** Holding the content instruction fixed but changing the isolated controller's instruction produces the controller-selected result in 98.8% of correctly solved canonical changed-answer pairs. The controller-off intervention lowers switch IID accuracy from 99.3% to 21.4% for the isolated arm. The crossed intervention is more specific than the off intervention alone.
3. **No clear developmental advantage.** Gradual withdrawal can produce a capable adult circuit, but on switch it does not beat never-connected control, and in mixed arithmetic abrupt withdrawal is comparable or better. The specific developmental hypothesis is not supported by these runs. Nor is learned recurrence necessary on this static task.
4. **No amplitude robustness yet.** The controller controls, but a weakened cue can break it. Matching norms and training on amplitude variation should be separately tested.
5. The control arms use more parameters than the original, so the baseline gap is not a parameter-matched causal effect. Recurrent versus exposed versus develop versus abrupt are matched architecture comparisons. Static independent input ports are a useful engineered inductive bias, not evidence that an unconstrained network discovered that separation.
6. No evidence of autonomous activity or consciousness. Control state is local and reset on each trial.

## Reproduce the frozen audits

After training with the paths in [the guide](../../DEVELOPMENT.md):

```bat
python audit_controller.py runs/balanced_all runs/switch runs/mixed --out runs/controller_audit.json
python replay_rules.py runs/mixed --out runs/mixed_rule_replay.json
python summarize_development.py runs/balanced_all/summary.json runs/switch/summary.json runs/mixed/summary.json
```

All 11 unit tests in the original and new suites passed, including finite-difference controller gradients, exact operand isolation at zero exposure, crossed-cue control, identical-state replay, and the gain bound.
