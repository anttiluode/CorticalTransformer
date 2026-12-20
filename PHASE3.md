# Phase 3 — command geometry and persistent control

This phase responds to Claude's independent scratch-copy exclusion and cue-scale control runs supplied by Antti. The Phase 2 receipts remain unmodified. All numbers below are our independent runs on the prior checkpoints or freshly trained models, unless explicitly marked as Claude's supplied result. Python/NumPy on CPU.

## 1. Correction: cue direction, not amplitude

The old stress code multiplied only query and rule coordinates. It did **not** multiply the role flag, so it changed the direction of the cue vector. We withdraw the Phase 2 interpretation that it separately localized an amplitude failure. Claude's isolated-controller control (provided CSV) found 99.7% with all cue channels quartered versus 3.8% with query/rule alone quartered. Our independent frozen-checkpoint audit uses the exact original Phase 2 checkpoints and the same present-only evaluation RNG as the earlier crossed-cue audit. We additionally restore each altered cue vector's original L2 norm to isolate direction.

Held-layout accuracy, mean over 3 seeds, scale 0.25, controller only; content unchanged:

| Arm | Uniform all cue channels | Query/rule only (old) | Direction only, original norm | Flag alone |
|---|---:|---:|---:|---:|
| isolated | 99.2% | 2.6% | 2.5% | 97.1% |
| recurrent | 99.7% | 19.5% | 19.7% | 96.7% |
| exposed | 68.0% | 44.4% | 37.8% | 96.2% |
| develop | 99.6% | 11.6% | 11.3% | 97.0% |
| abrupt | 98.8% | 26.0% | 25.9% | 97.7% |

In exposed control, scaling only cue coordinates also changes their ratio to direct sensory drive, so even the uniform-cue manipulation is not a scaling of the whole controller input. Isolated control is mostly robust to moderate uniform scaling, not to changed cue/flag ratios. No inference about the SmolLM edit follows without a matched experiment in SmolLM.

The new task API names these interventions explicitly. New training reports contain cue_uniform, cue_direction and cue_ratio stress keys; legacy cue keys remain aliases of cue_ratio for old report readers.

## 2. Layout and capacity controls

The frozen layout audit takes the exact same held-layout example and swaps the sensory row for the queried source with one predetermined allowed location. Keys, payloads, query, rule, output location, weights and correct answer are identical. We record both accuracies, paired correctness and the true-payload logit minus the mean of other payload logits (excluding the absent class). This rules against one specific held-location avoidance shortcut, not every possible spatial shortcut.

| Task / arm | Held pairing | Same target moved to allowed location | Held minus allowed logit gap |
|---|---:|---:|---:|
| lookup original | 99.3% | 96.3% | +0.305 |
| lookup isolated | 100.0% | 100.0% | -0.080 |
| switch original | 85.6% | 71.0% | +0.624 |
| switch isolated | 99.9% | 99.9% | -0.072 |
| switch recurrent | 99.5% | 98.0% | +0.214 |

The move uses one allowed location per held example, not every allowed location. The high held scores are not hiding systematic avoidance of the held position in these comparisons.

Capacity control: original lattice width 28 gives 9,638 allocated parameters, near 9,822 for the controller; width 30 gives 10,986, above it. Matched task, optimizer, 650 updates, batch 48, seeds 0–2, eval size 256. The number of allocated parameters is only approximately matched and the effective used parameters / FLOPs differ.

| Arm | Parameters | Held layout | Both distinct-rule answers correct |
|---|---:|---:|---:|
| original width 24 | 7,206 | 86.7% | 71.3% |
| original width 28 | 9,638 | 92.3% | 84.2% |
| original width 30 | 10,986 | 94.3% | 87.2% |
| isolated controller width 24 | 9,822 | 99.9% | 99.2% |
| recurrent controller width 24 | 9,822 | 99.9% | 99.7% |

Extra capacity helps. The gap does not disappear in these near/bracketing capacity controls, but this is not proof that separation alone explains every advantage (different computation, active weights and optimization).

### Large-lattice shortcut pilot (27 columns)

Independent matched re-run of the original lookup benchmark, 3×3×3, width 32, 4 heads, 7 cycles, 1,000 updates, batch 48; **one seed**. Same evaluation sets for both train arms.

| Training | Original excluded IID | Forced q mod V class | Inclusive IID |
|---|---:|---:|---:|
| exclusion | 55.9% | 0.0% | 51.6% |
| inclusive | 22.7% | 39.5% | 31.2% |

Forced-qmod class gap -3.107 to +0.384. The original zero is reproduced, but removing the exclusion is not sufficient to make this larger lattice a competent retrieval model at this budget. The forced set is not OOD for inclusive training. Do not equate this pilot with Claude's much stronger result on the smaller lattice; optimization and task size remain issues. The original inspect() now records qmod prediction rate, true-qmod accuracy, and the logit gaps overall and on true-qmod examples for RoutingTask only.

## 3. Persistent rule memory

A new sequence experiment starts with the pretrained recurrent switch checkpoints from Phase 2. Each trial has **new independent keys, query, cue position and two target fields**. The rule appears only at the first write pulse and, usually, at a later randomly timed reversal. The content input never carries rule bits, even at writes. The controller gets fresh query and role data but no rule on silent trials. Content and input field reset; only the named controller memory is carried. No answer or rule metadata is passed on silent trials. Training uses 4-trial sequences, 450 updates, batch 24, lr .001, 3 seeds. Test sequences have 12, 32 or 128 trials, a pulse at midpoint, and held-out source/receiver pairing. Report silent and write trials separately.

**Fast**: the existing 9,822-parameter recurrent controller, with its final control tensor passed into the next trial; train through that boundary, no extra parameters. **Slow**: add a 24-vector memory; observed rule pulses enter a learned candidate embedding, gate is learned from the observed pulse vector. The update is m = (1-z)*m_previous + z*candidate. The memory is passed at the new cue port; the fast controller resets every frame. This is an explicitly engineered slow leaky memory, not a learned discovery of separation, a simulated synapse, or a new biological result. The rule-pulse candidate starts from the prior trained cue embedding. Gate initialized at write ≈0.88 / silent leak ≈0.047; trained end-to-end. Only 51 added parameters.

On silent trials, an unknown two-way rule with independently random five-valued A,B yields 60% optimal rule-blind accuracy if retrieval is perfect (50% on A≠B). The explicit latch reads and stores the **observed** rule pulse, then reinjects it into future input. It is an engineered positive control, not neural memory. Reset is the frozen same-weight causal deletion of prior state.

| Variant / state handling | Held silent mean, 12 trials | Held silent mean, 32 trials |
|---|---:|---:|
| fast before sequence tuning, carry | 38.2% | not evaluated |
| fast after tuning, reset | 60.6% | 60.3% |
| fast after tuning, carry | 79.3% | 66.1% |
| fast after tuning, explicit latch | 99.7% | 99.5% |
| slow before sequence tuning, carry | 94.7% | not evaluated |
| slow after tuning, reset | 59.4% | 59.8% |
| slow after tuning, carry | 100.0% | 99.4% |

In 12 trials, trained fast model follows the new rule on distinct answers at the mid-sequence switch at 96.0%; slow 99.8%. The fast memory is real but fades rapidly across unrelated queries. The slow memory is largely the benefit of the **designed dynamical state**: it was already good before fine-tuning; training improves it further. It is not spontaneous memory. At 128 trials (two writes 64 apart), fast mean silent accuracy is 60.8%, slow 82.5%; the slow vector also decays. Its measured silent amplitude half-life is about 13.8 trials (learned gates in the receipts). No mapping of a trial to biological seconds is assumed.

## 4. Transplant the remembered command

Both recipient and donor histories have independent query locations, keys and operands. They receive only the initial instruction, never a later pulse. Donor histories differ only in which of the two rules was originally pulsed. At a silent recipient trial, replace its previous control-memory tensor with the previous state from a donor with the same or opposite rule; keep recipient weight, query, new operands and all other input constant. Count only distinct target A/B values. The test is unconditional on canonical success, and no new instruction is injected. This is a more specific test than removing the state and checking accuracy.

| Delay after original pulse | Fast: follows opposite donor command | Slow: follows opposite donor command | Slow: reset |
|---|---:|---:|---:|
| 1 trial | 95.8% | 100.0% | 48.6% |
| 3 trials | 79.3% | 100.0% | 49.8% |
| 5 trials | 53.1% | 100.0% | 50.2% |
| 15 trials | 52.0% | 96.1% | 48.9% |

Both same- and opposite-rule donor directions correct at delay 15: fast 0.0%, slow 93.1%. This demonstrates causal transfer of a **remembered operation** across different sensory/query histories of the same model, not language-model weight transfer, autonomy or consciousness. For the slow model, the state is deliberately restricted to rule history; portability is partly an architectural consequence. The acquired fast state transfer at delay 1 is particularly interesting because that state also saw unrelated query histories, and has no separate rule register.

## Reproduce

```bat
python -m unittest -v test_cortical test_development test_persistence
python phase3_audit.py runs/develop_switch runs/balanced_lookup runs/balanced_control
python shortcut_control.py --out runs/shortcut27.json --seeds 0
python develop_experiment.py --task switch --variants original --width 28 --seeds 0 1 2 --train-steps 650 --out runs/capacity28
python develop_experiment.py --task switch --variants original --width 30 --seeds 0 1 2 --train-steps 650 --out runs/capacity30
python persistence.py --checkpoints runs/develop_switch --out runs/persistence
python persistence.py --memory slow --checkpoints runs/develop_switch --out runs/slow_persistence
python memory_transfer.py runs/persistence runs/slow_persistence
python memory_horizon.py runs/persistence runs/slow_persistence --length 128
```

The two persistence runs require the recurrent_seed0/1/2 weights from the Phase 2 switch experiment (generate with develop_experiment.py if necessary). The 15 tests include exact pulse removal, gradient crossing trial boundaries, slow-state update and scaling invariants, spatial swapping and the previous 11 tests. Checkpoints are saved locally in runs/ and excluded from Git.

Full machine-readable [receipts](results/phase3/) include every attempted run. Initial fast receipts predate addition of the memory label; scripts interpret missing label as fast.
