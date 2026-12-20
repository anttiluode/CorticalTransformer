# Phase 4A — learn when to change an operation

No external instruction tells the controller which rule is active or when it changes. The world presents fresh keys, layouts, and operands. Only after the model selects an operation and emits an answer does the world return a binary success/failure bit. The bit is sometimes wrong.

**Result:** a tiny recurrent controller learns to maintain its chosen operation through isolated contradictory feedback and switch after repeated evidence. An adaptive gate is not materially more accurate than a learned constant gain. It is more conservative, with fewer false changes and slower legitimate changes. A Bayesian observer with known environment statistics remains the reference. This is feedback-driven latent-state inference, not a demonstration of cortical predictive coding or personality.

## Protocol

- Use the three frozen Phase 2 recurrent switch models, 2×2×2 columns, width 24, 4 settling cycles. No lattice weights are changed in Phase 4A.
- Each example has distinct correct A/B operands, obtained by rejecting only equality of the two queried fields. Both classes are balanced; no key/class exclusion. Sample 4,096 allowed-layout sensory examples and 4,096 independent held-layout examples per seed. The held layout is the same spatial holdout as Phase 2.
- Remove every externally generated rule bit from the content input. The controller's **chosen** operation is conveyed by a one-hot internal motor/control port, using the existing lattice implementation. Both possible frozen lattice executions are cached for each example; only the selected execution is scored and returned as feedback. Target values and both candidate predictions are private to the simulated environment. The controller does not receive sensory features, truth labels, hidden switches, or the execution cache.
- Initial latent rule is random per trajectory. At each subsequent trial it flips independently with probability 0.04. A separate random coin flips binary success feedback with probability 0.18. Even on the first trial no rule cue is supplied. Draw sensory examples independently with replacement. All controller arms use a common world schedule and sensory index sequence, not identical observed rewards (those depend on each arm's action).
- Training uses random balanced exploration actions and the actual observed success/failure bits, 500 updates × 128 sequences × 32 trials, Adam 0.015. The learning objective is **next observed outcome prediction**, binary cross-entropy, not a rule-classification or payload loss. At test time the weights are frozen and the model chooses the action with the greater predicted success probability. Ties use a seeded independent fair coin.
- Evaluation: 512 × 256 trials per seed per condition. Matched environment (0.04 reversal, 0.18 feedback corruption); a frozen stress test sets feedback corruption to zero but retains natural body execution errors. No second training ecology yet.
- Three seed/body pairs, 0–2, no selection. Report means across those pairs and per-seed results in the receipt. No biological time mapping.

## The learned controller

A scalar state s is a signed success-prediction logit for choosing rule 1 rather than 0. For the controller's action a in {0,1}, define u=2a−1:

- Predicted success p = sigmoid(u s) before observing the outcome.
- Prediction error e = r − p, with r the world feedback bit.
- Update s_new = retention × s + precision × u × e.
- Fixed controller learns two intercepts: retention = sigmoid(b), precision = 8 sigmoid(c).
- Adaptive controller learns four additional coefficients: separate dependence of b and c on |s| (confidence) and |e| (surprise). The upper precision bound of 8, signed evidence mapping and symmetric scalar interface are designed, not learned. Initial intercepts b=1, c=−1 (retention ~0.731, precision ~2.15), other coefficients zero; no initialization toward slow persistence.
- BPTT uses the repo's NumPy autodiff. All weights and loss curves are saved as plain JSON.

Baselines: same adaptive weights before training; last-evidence-only controller using the most recent action and feedback (confidence set to training noise rate); learned fixed-gain controller; trained adaptive with state reset or cross-batch shuffled feedback; Bayesian two-state marginal observer supplied the true reversal hazard and the empirically measured **population** reward likelihood P(r=1|action, rule) of the held-layout body, including corruption. It never sees the per-trial rule/target. This is a privileged known-statistics reference, not a fully Bayes-optimal exploration policy for an asymmetric body; it maximizes expected immediate success.

## Results: noisy world, held spatial layout

| Arm | Correct rule | Correct emitted payload | Reward log loss | False switch after isolated corruption | Correct new rule 1 trial after genuine reversal |
|---|---:|---:|---:|---:|---:|
| Initialized adaptive (no training) | 77.3% | 74.7% | 0.643 | 96.1% | 97.9% |
| Last evidence | 77.3% | 74.7% | 0.716 | 96.1% | 97.9% |
| Learned fixed gain | 85.2% | 82.0% | 0.596 | 6.0% | 6.2% |
| Learned adaptive gain | 85.3% | 82.1% | 0.591 | 3.1% | 3.0% |
| Bayesian reference | 85.5% | 82.3% | 0.590 | 4.0% | 3.8% |
| State reset | 50.0% | 49.0% | 0.693 | 50.4% | 48.8% |
| Shuffled outcomes | 50.4% | 49.4% | 0.753 | 22.5% | 23.9% |

State reset and shuffling each eliminate rule inference. The initial controller behaves like last-evidence at these settings; learning gives it persistence. Fixed and adaptive are close to the Bayesian reference on rule and payload accuracy in this environment. Adaptive has slightly better reward prediction and fewer false changes, but slower correction. It has six versus two parameters, so this is not a matched-capacity demonstration of adaptive-gain superiority.

**Event definitions:** after at least three prior clean, stable observations, an isolated corrupted feedback event is counted when the current action was correct and the rule remains unchanged for the following eight trials; next trial feedback is clean. False switch is choosing the wrong rule on the next trial; across seeds the adaptive arm has 19,421 eligible events. Genuine reversal curves condition on the preceding action being correct, the three prior observations stable/clean, and eight further trials without reversals or feedback corruption (also no corruption on reversal trial). This selects clean reversals, not all reversals. Adaptive: 905 eligible genuine reversals. The event conditions depend in part on an arm's prior correctness, so denominators are not identical between arms. Metrics are descriptive; no independence assumption across repeated time points.

| Trials after true reversal | Last evidence | Fixed | Adaptive | Bayesian |
|---|---:|---:|---:|---:|
| 1 | 97.9% | 6.2% | 3.0% | 3.8% |
| 2 | 95.2% | 61.3% | 36.3% | 85.6% |
| 3 | 96.1% | 94.1% | 94.3% | 91.3% |
| 4 | 95.7% | 96.1% | 96.5% | 98.1% |

Mean censored first-correct recovery delay (0–8 trials, 9 for failures): 0.98 last evidence, 2.36 fixed, 2.67 adaptive, 2.16 Bayesian. Random switching can give a short first-correct delay without maintaining the new rule, so read delay with accuracy curves and false switches.

### The body is imperfect

Mean probability of correct execution when the selected operation matches the real rule, on held-layout pools, by seed (A, B):

| Seed | A | B |
|---|---:|---:|
| 0 | 98.36% | 84.62% |
| 1 | 98.34% | 96.36% |
| 2 | 99.44% | 98.00% |

Seed zero is weaker, especially for B. Removing the rule copy from the previously trained content input changes its distribution; the existing recurrent checkpoints are not perfect actuators. Report actual payload performance separately from hidden rule selection. Feedback reflects actual answer correctness, including body mistakes, not simply whether the abstract operation matches the hidden rule. No body seed is excluded or repaired after seeing results.

### What changes in a clean-feedback world?

| Arm | Correct rule | Correct payload |
|---|---:|---:|
| Last evidence / initialized | 92.4% | 88.9% |
| Learned fixed | 90.0% | 86.5% |
| Learned adaptive | 89.7% | 86.2% |
| Bayesian (given new statistics) | 93.5% | 89.8% |

The policy learned in the noisy world is slower than necessary when feedback becomes more reliable; the controller is not told that the world changed. This is the reason to do Phase 4B, not grounds to claim distinct personalities now.

## Scope and next experiments

The binary problem intentionally provides a noisy clue to a single latent bit: in a perfect body, action plus feedback is just a noisy observation of the rule. The controller's output semantics, recurrence, error algebra, and bounds are supplied. The **update policy** is learned, not the set of operations, prediction representation, or L6b physiology. It is a small behavioral benchmark rather than an end-to-end developing neural cortex. The initialized, fixed, shuffled and Bayesian controls are essential, and adaptive superiority is not established. The binary symmetric success predictor cannot perfectly model asymmetric body errors. No local activity-dependent facilitation, risk preference, cross-model transfer, or consciousness is tested.

Phase 4B should train matched copies under separately varied hazard and feedback reliability (2×2), including common yoked histories and reciprocal learned-weight transfer, with more seeds. Test whether updates differ on identical evidence, not merely whether different worlds yield different accuracy. A later many-rule problem should remove the engineered binary signed-logit advantage.

## Reproduce

CPU, NumPy only. From the repository directory (Windows cmd or shell):

```bat
python -m pip install -r requirements.txt
python -m unittest discover
python develop_experiment.py --task switch --variants recurrent --seeds 0 1 2 --train-steps 650 --batch 48 --eval-size 256 --out runs/develop_switch
python reversal.py --out results/phase4a/summary.json
```

If the Phase 2 checkpoints already exist, skip the body-training command. The new script takes about 30 seconds in the tested CPU environment with OPENBLAS_NUM_THREADS=1. The source checkpoint hashes, all controller weights, per-seed event counts, curves, losses and settings are in [the complete receipt](results/phase4a/summary.json). Local run checkpoints remain ignored by Git. All 21 unit tests passed (including 6 Phase 4A tests).
