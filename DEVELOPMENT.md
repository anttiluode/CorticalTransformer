# Phase 2 — developing control circuitry

**Later correction:** [Phase 3](PHASE3.md) shows that the old weak-cue test changes cue-to-flag direction, not just amplitude, and adds matched spatial/capacity and persistent-memory controls.

**Research question:** Can a transformer-like lattice learn to route and transform content with a partly independent, recurrent controller, and does gradual sensory disconnection help it learn?

This is a computational experiment inspired by [Zolnik et al., *The layer 6b theory of attention* (2026)](https://doi.org/10.1016/j.neuron.2025.11.024), especially the developmental question in Box 3; see also their [2024 mouse circuit study](https://doi.org/10.1016/j.neuron.2023.11.021). It is not a physiological model of layer 6b, thalamus, or consciousness. The old architecture, task generators, and Phase 1 receipts are preserved exactly.

## First: fix the original benchmark

The original lookup task excluded every (key, payload) pair whose payload was key modulo 5. Thus the held-out answer class was always one that the training distribution taught the network to avoid for that query. The original rule task has a related exclusion in its field distribution. Attention itself is nonlinear, so the no-MLP network is not incapable of learning this prior; the experiment did not identify exactly where the prior lived.

`exclusion_diagnostic.py` compares the original trained checkpoint on identical present-query scenarios, first with the excluded payload, then with the allowed payload one class higher (mod 5). It also measures the held-class logit margin and toggles MLP recoding without refitting. A low excluded-class accuracy is not by itself a causal localization of the shortcut.

Our retained local checkpoints produced these paired-replay means (three seeds, 512 matched contexts each):

| Trained architecture | Excluded payload | Allowed payload | Both correct |
|---|---:|---:|---:|
| Original MLP lattice | 30.5% | 97.2% | 29.6% |
| Original no-recode lattice | 83.7% | 99.9% | 83.7% |

For the MLP lattice the mean held-class logit margin on the excluded trials was **positive** (+1.51), not negative; this is not evidence that the whole distribution always suppressed that class. Acute MLP removal damages normal performance too. The paired test establishes a substantial distribution-dependent accuracy difference, not a fully localized algorithm.

The new `BalancedTask` independently samples every payload, query identity, and operation. It holds out one balanced *source/receiver spatial pairing*, not any answer class. Training and IID evaluation use the other source positions; held-layout evaluation uses the withheld one. It verifies all answer classes occur for all query keys in both splits. This is a different, cleaner challenge, not the same OOD split with the confound magically removed. The held spatial relationship is still a distributional prior.

The original 8-column architecture, retrained for 400 updates with this generator, achieved 95.5% IID and 99.3% held-layout accuracy; the no-recode control achieved 99.6% and 99.7% respectively (three seeds). The large no-MLP generalization advantage did **not** persist. See [receipts](results/development/balanced_lookup.json).

## Architecture: content plus control

Each column has a content vector h and a control vector c. The original weight-tied adjacency and gain normalization are retained. The control stream has its own learned embedding, recurrent self/neighbor transforms, and a bounded recoding gain. Queries originate in the controller; keys and values originate in content. The controller does not get the selected source index or the correct answer.

```text
cue port ──→ control lattice c ──→ queries + sigmoid(MLP gain)
                      ↑
         exposure × sensory port     (withdrawn in development arms)

sensory/cue inputs ──→ content lattice h ──→ keys/values ──→ bounded attention
                                                 └────→ local SwiGLU (gated by c)
```

The two lattices communicate via control of the content computation; there is **no recurrent content-state input** to the controller. An explicit sensory connection gives it the bottom-port fields during early training only in the developmental arms. These ports are known from the toy task input schema. The original baseline gets exactly the same raw input features, not the benefit of separate learned embeddings. Controller variants have identical parameter shapes and initializations.

| Arm | Learned recurrent control | Sensory exposure during training | Default inference |
|---|---|---|---|
| original | no separate stream | mixed original input | original |
| no_recode | no separate stream | mixed original input | original without MLP |
| exposed | yes | 1 throughout | 1 |
| isolated | no learned recurrence across cycles; fixed cue diffusion | 0 throughout | 0 |
| recurrent | yes | 0 throughout | 0 |
| develop | yes | first 10% at 1, next 60% linear withdrawal, final 30% at 0 | 0 |
| abrupt | yes | first 40% at 1, then 0 | 0 |

Abrupt withdrawal has roughly the same integrated training exposure as gradual withdrawal. Comparing those arms tests a schedule effect, while comparing recurrent and develop tests the value of early sensory exposure. The exposed arm is also evaluated with its sensory connection severed; isolated arms with it reconnected. These are acute interventions, not additional training.

The hand-set exposure schedule is a developmental hypothesis, not a learned maturation process. The recurrent state resets for each example; this is not yet a persistent autonomous agent. All controller arms use a local fixed cue-diffusion field. The isolated control therefore distinguishes learned recurrent dynamics from simple input propagation, not recurrence from a purely feedforward network.

## Tasks and endpoints

* **lookup:** route the selected key's one payload.
* **switch:** choose between copying field A or B from the selected source. This separates cue-dependent selection from arithmetic difficulty.
* **mixed:** copy A, compute (A+B) mod 5, or compute (A-B) mod 5 depending on the operation cue.

The frozen paired panels intervene on one factor at a time: enumerate every target payload while holding query/operation/location/distractors fixed, or enumerate every rule while holding the operands fixed. Report all-alternatives accuracy and both-correct accuracy on pairs whose correct answers actually differ, not just prediction movement. Controller-state RMS change and recode-gain change are also logged. Zero payload-to-controller change when exposure is zero is **guaranteed by architecture**; it is not evidence of learned disentanglement. What matters is behavior on these pairs and performance after disconnection. Controller-off intervention tests whether the trained network depends on the control path at all.

Additional diagnostics: absent queries, stress on cue/payload scales, held-layout generalization, frozen acute exposure changes. The primary balanced lookup and rule-switch tests use new contexts and fixed seeds. No checkpoint selection or fitting on these test sets. The mixed arithmetic task is intentionally harder; low accuracy there limits interpreting the rule-control metrics.

## Run locally

Dependencies: NumPy, Python 3.10+; no downloaded model, CUDA or PyTorch required.

```bat
python -m pip install -r requirements.txt
python -m unittest -v test_cortical test_development

python develop_experiment.py --task lookup --variants original no_recode exposed isolated recurrent develop abrupt --seeds 0 1 2 --train-steps 400 --eval-size 384 --out runs/balanced_all
python develop_experiment.py --task switch --seeds 0 1 2 --train-steps 650 --eval-size 256 --out runs/switch
python develop_experiment.py --task mixed --seeds 0 1 2 --train-steps 900 --eval-size 256 --out runs/mixed
```

For the old exclusion diagnostic (requires original weights.npz saved by experiment.py):

```bat
python exclusion_diagnostic.py runs/OLD_RUN/lattice_seed0 runs/OLD_RUN/no_recode_seed0
```

Each completed arm saves a checkpoint and report; summary.json is updated after each arm. The original experiment.py and acute.py continue to work unchanged.

## Falsification criteria

1. **Isolation:** if zero-exposure control does not improve task performance or stress robustness relative to exposed control, structural isolation alone has no demonstrated behavioral benefit.
2. **Recurrence:** if isolated and recurrent achieve equivalent behavior, learned controller recurrence has no demonstrated benefit at this task scale.
3. **Development:** if develop does not reliably beat both recurrent (no early sensory exposure) and abrupt (same exposure budget), there is no evidence for the gradual developmental mechanism. Even good adult performance does not establish that development caused it.
4. **Operation:** if the model fails changed-answer rule pairs or keeps succeeding with the controller disabled, controller-mediated selection is not established.
5. The baseline comparisons are not parameter-matched to the controller; better performance could arise from capacity or factorization. The controller-vs-controller comparisons are the matched causal tests.

These are deliberately small synthetic experiments. No claims are made about novelty across the full literature, biological disease mechanisms, consciousness, or transfer to a pretrained LLM.

## Results and later frozen audits

[All 63 training runs and causal intervention results](results/development/README.md) are available. The switch experiment succeeds; gradual sensory withdrawal does not outperform the simpler always-isolated controller. The crossed-cue audit supplies independent conflicting instructions to the controller and content lattice and measures which one the output follows. An optional exact control-state replay into the query or recoding-gain branch further distinguishes those two routes. These interventions use frozen weights only.

```bat
python audit_controller.py runs/balanced_all runs/switch runs/mixed
python replay_rules.py runs/mixed
```
