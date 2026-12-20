# First lattice experiment — December 20, 2026

**Measured on CPU with NumPy.** Eight columns (2 sheets × 2 rows × 2 columns), 24-dimensional state, two heads, four recurrent cycles, expansion factor 2. Three initialization/data seeds (0–2). The lookup task used 400 updates × 48 examples and the rule task used 900 updates × 64 examples. Each seed/arm used 384 independently generated IID trials and 384 held-combination OOD trials. There was no early stopping or model selection on test accuracy. Full JSON receipts for every attempted arm are in this directory.

Means below weight each seed equally. OOD requires a matching key with a deliberately held-out input combination. The lookup pilot receipts predate addition of the `--task` CLI and therefore lack the task-name field; these are all lookup runs, not changed results.

| Task | Variant | Seeds | IID accuracy | Absent accuracy | OOD accuracy | Max incoming gain |
|---|---|---:|---:|---:|---:|---:|
| lookup | dense | 3 | 100.0% | 100.0% | 43.3% | 0.966 |
| lookup | feedforward | 3 | 95.1% | 89.1% | 23.4% | 0.936 |
| lookup | independent | 3 | 96.5% | 88.4% | 32.6% | 3.279 |
| lookup | lattice | 3 | 96.4% | 92.5% | 34.3% | 0.958 |
| lookup | no_feedback | 3 | 95.7% | 91.2% | 26.2% | 0.941 |
| lookup | no_recode | 3 | 99.4% | 97.3% | 86.1% | 0.967 |
| lookup | softmax | 3 | 96.4% | 90.8% | 32.9% | 1.000 |
| lookup | stack | 3 | 37.7% | 76.5% | 5.4% | 0.894 |
| rule | dense | 3 | 99.3% | 98.6% | 68.3% | 0.977 |
| rule | lattice | 3 | 65.6% | 91.0% | 40.2% | 0.966 |
| rule | no_recode | 3 | 33.9% | 42.2% | 16.9% | 0.980 |

## What we learned

* **Lateral connectivity matters on this spatial task.** The lattice averages 96.4% IID lookup accuracy, compared with 37.7% in independent vertical stacks. The controlled isolation unit test changes the payload in a different vertical stack and checks that it cannot affect the stack-only model, but can affect the lattice. This is a designed information-access control rather than an efficiency comparison with a regular global-attention transformer.
* **Competitive normalization constrains the sum of incoming gains.** For the lattice, the maximum observed sum on held-out lookup trials is 0.958 across the three seeds. For independent gates it is 3.279. The bound is architectural, not a discovery about neurons. Accuracy is nearly identical for all three gain variants, and none of them is uniformly more robust to cue/value scaling.
* **Local recoding is task-dependent.** In lookup, retraining without the local MLP substantially improves generalization to held key/payload combinations (86.1% versus 34.3%). But in the arithmetic rule task, the MLP consistently improves the same training-budget comparison (65.6% versus 33.9% IID; the result points to a descriptive difference, not a formal significance test or proof of a universal requirement). The full lattice still fails to master the rule task. All-to-all recurrence does much better here and remains an important baseline.
* **Feedback is not proved necessary.** Removing descending query inputs or descending message bonds had modest effects on IID lookup, with lower mean OOD scores in this specific setup. Larger or explicitly feedback-dependent tasks are needed.
* **Reconfiguring a trained circuit is different from training a new circuit.** Removing the MLP suddenly from a trained lookup lattice devastates performance even though a separately trained no-MLP network generalizes better. See acute intervention receipts in the lattice directories.

## Amplitude stress, IID lookup

Mean accuracy over three seeds, same frozen weights and same trials within each seed. Only the indicated input or compatibility score is multiplied.

| Gain | Cue ×0.25 | Cue ×4 | Value ×4 | Score ×4 | Score ×8 |
|---|---:|---:|---:|---:|---:|
| lattice | 50.9% | 51.4% | 47.4% | 93.1% | 91.1% |
| independent | 48.1% | 58.9% | 43.1% | 93.1% | 90.3% |
| softmax | 51.4% | 57.0% | 46.4% | 91.4% | 87.8% |

Input robustness remains an open problem. A bounded attention budget does not bound the residual-state norm or the MLP contribution.

## Frozen circuit intervention

Mean IID accuracy over three seeds, taking the trained full lattice and switching off or replacing one mechanism **without any refit**.

| Task | Unchanged | Independent gain | Standard softmax | No recoding | No descending query | Vertical stacks |
|---|---:|---:|---:|---:|---:|---:|
| lookup | 96.4% | 92.4% | 95.2% | 26.8% | 93.1% | 39.0% |
| rule | 65.6% | 62.6% | 64.6% | 17.9% | 61.6% | 28.9% |

## Limits

These are small, constructed supervised tasks. The label definitions are programmatic but predictions are the result of end-to-end optimization through the network, not hardcoded retrieval, geometry, sorting, or arithmetic. The same number of nominal weight entries is allocated across variants, though ablated parameters are inactive. Different graph connectivity provides different information access and different computational costs. This is not a language model, a proof of biological mechanism, or a demonstration that the old SmolLM patch's leakage is repaired. There is no statistical claim from three seeds. The OOD split was deliberately designed to test held combinations; learning shortcuts and ordinary generalization still coexist.

Run `python summarize.py results` to recreate the table from the committed receipts. Exact trained checkpoints are saved by local training runs but are not checked into Git. For each task, the seed-0 full lattice includes a fixed trial's measured [lookup trace](lookup/lattice_seed0/trace.json) or [rule trace](rule/lattice_seed0/trace.json), with an offline HTML viewer beside it. Six automated tests passed, including finite-difference end-to-end gradient checks, graph and causality checks, normalization checks and task generation checks.
