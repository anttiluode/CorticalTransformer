# CorticalTransformer

Check out the video. CorticalFilm.mp4 - a manim animation created from the site data. 

**A battery of transformer-like cortical columns, not just a stack.**

Experimental architecture inspired by Antti Luode's idea of a three-dimensional lattice of connected transformer blocks and König & Negrello's [*The neuroscience of transformers*](https://doi.org/10.1007/s11571-026-10566-5) (2026). Each column carries a vector state, communicates with its neighbors, and performs a local nonlinear update. All columns settle synchronously over several recurrent cycles.

This is a research sandbox, not a reconstruction of biological cortex, a pretrained LLM, or evidence that neural tissue performs these exact equations. The first experiment trains everything from scratch on synthetic tasks. No downloaded data or model weights, no handcrafted answer policy, no GPU requirement.

## Manim explainer

[Build the cinematic animation](manim/README.md): the lattice, cortical-column and L6b hypotheses, persistent control, and measured Phase 4A results. Run `manim\render.bat preview` or `manim\render.bat` after installing the Manim dependencies.

## Phase 4A — feedback-driven reversal

[Phase 4A report](PHASE4A.md) and [full receipts](results/phase4a/summary.json): hidden, unsignalled reversals with noisy success/failure feedback. A frozen lattice executes internally selected operations. Learned persistent control reaches 85.3% rule selection versus 50.0% with state reset; the adaptive gate trades fewer false switches for slower real reversals.

## Phase 3 — persistent commands and corrected cue geometry

[Phase 3 report](PHASE3.md): balanced amplitude/direction interventions, capacity and layout controls, cross-trial command memory and frozen state transplantation. All historical experiment receipts remain intact.

## Phase 2 — developing control circuitry

The new [development experiment](DEVELOPMENT.md) repairs the original key/payload exclusion confound and adds a separate recurrent, L6b-inspired controller with gradual or abrupt sensory disconnection. The Phase 1 implementation and receipts below remain unchanged. Start with `python -m unittest -v test_cortical test_development` and see the new guide for reproducible commands.

## 1 → 2 → 3

For receiver column i, sender j, and attention head h:

1. **Compatibility**: form a query from the receiver's current state and a *separate* descending query input. Read keys from neighboring columns. Compute scaled dot-product compatibility.
2. **Competitive gain**: convert compatibility into nonnegative strengths r = softplus(score − threshold). Divide each by σ + sum(r); σ is the strength of a zero-payload null channel. This provides a bounded shared budget across incoming bonds, including an abstention channel. Standard softmax with a null channel is a separate baseline.
3. **Value gating + local recoding**: apply the weights to the sender values, mix heads, add the routed update, then apply a local SwiGLU FFN (gate × up → down). Preserve part of the old state and anchor a fraction to the initial input. Repeat from the new *simultaneously updated* population.

The independent-gate ablation uses r/(σ+r) for each sender: exactly the same response when only one sender is available, but no shared competition. Its total incoming gain can exceed one. The competitive and softmax gains sum to at most one by construction; **this does not bound the eventual FFN write or guarantee correct cue rejection**. Scalar post-division by the same denominator is algebraically equivalent, so the experiment does not claim that moving an identical scalar division after a sum produces a different computation.

The model has trainable Q/K/V, separate top-down query projection, output mixing, SwiGLU, and readout. Weights are tied across all nodes and settling cycles; the state is not. RMS normalization is a numerical choice, not a biological claim.

### Lattice topology

```text
             z=1   [ C ] ⇄ [ C ]    cue + readout on one top node
                      ↕       ↕
                   [ C ] ⇄ [ C ]
                     ↕       ↕         vertical + lateral bonds
             z=0   [ C ] ⇄ [ C ]    independent sensory input at each bottom node
                      ↕       ↕
                   [ C ] ⇄ [ C ]
```

The actual lattice uses six orthogonal neighbors (±x, ±y, ±z) plus self, with no wraparound or diagonal edges. The diagram is schematic. The top-down query pathway comes from the immediately higher node at the same x,y. All message reads use the previous cycle's snapshot, so no update can move through multiple edges in a single cycle. Depth here means stacked sheets; the internal three stages are conceptual analogues of within-column processing, not literal histological layers.

## Run on your PC

Python 3.10+ and NumPy. Works with Python 3.13 if a compatible NumPy wheel is installed. No CUDA or PyTorch installation necessary. All model and optimizer code is in this repo; reverse-mode gradients are checked by finite differences for all three gain modes.

Windows cmd:

```bat
python -m pip install -r requirements.txt
python -m unittest -v
start.bat
```

A short run:

```bat
python experiment.py --variants lattice independent softmax stack --train-steps 400
```

Full topology / mechanism comparison:

```bat
python experiment.py --variants lattice independent softmax stack no_recode no_feedback feedforward dense --seeds 0 1 2 --train-steps 400 --batch 48 --eval-size 384
```

Larger lattice (more routing cycles are needed as distances increase):

```bat
python experiment.py --depth 3 --rows 3 --cols 3 --steps 7 --width 32 --heads 4 --variants lattice independent stack --train-steps 1000
```

The prototype deliberately uses dense masked matrix products, even for sparse local bonds. This enforces the correct graph semantics but does **not** make a claim about sparse implementation efficiency. Bigger grids and more cycles cost more memory/time; the small default is meant to run on CPU.

## Tasks

- **Lookup**: four bottom nodes in the default grid receive unique random keys and independently sampled payload classes. A randomly placed top node receives a query key. The output must match the payload at the matching source, or report absent. The correct source can be in a different vertical stack. The network gets no target node index.
- **Rule**: each bottom source has two fields a,b. The top cue also specifies sum or difference modulo five. The output is the relation applied to the matching source's fields, or absent. Arithmetic is used only to generate supervision. It is not executed by the forward function. This task is harder and tests whether the MLP helps recombine the retrieved content.

```bat
python experiment.py --task rule --variants lattice no_recode dense --train-steps 900 --batch 64
```

For both tasks training, validation, IID test, and OOD test use separate seeded random generators. IID test examples are fresh draws (not guaranteed globally unique); OOD forces a key/field combination that was excluded from *every* training source, not just from the queried source. The OOD split contains present queries only. In IID, ~20% of cues request an absent but familiar key. This tests abstention on missing facts, **not** unseen token dispatch in a language model.

No results are selected by test accuracy: all planned runs train for a fixed number of updates. Validation is logged, not used for early stopping. The default models are tiny (thousands of parameters); topology variants share the same initialization scheme, seed, examples, update count and parameter tensors, though ablations leave some tensors inactive.

## Controls

| Arm | What changed? |
| --- | --- |
| lattice | 6-neighbor 3D graph, descending query pathway, shared competition, local MLP |
| independent | Shared competition removed, same one-source gain curve |
| softmax | Standard normalized attention with explicit null |
| stack | Vertical bonds only, no lateral communication (structurally restricted negative control) |
| no_recode | Local MLP disabled |
| no_feedback | Separate descending query pathway disabled; descending value/message edges remain |
| feedforward | No descending bonds or query feedback; lateral routing remains |
| dense | All-to-all connectivity; still recurrent and has an MLP (not a full conventional LLM baseline) |

Separate models are trained for these comparisons. To see the *acute* impact of a mechanism on an already trained network, run:

```bat
python acute.py runs\YOUR_RUN\lattice_seed0
```

Ablations of a trained model are distribution shifts and can reveal dependence, not superiority of the mechanism by themselves.

## Receipts and viewer

Each run writes:
- `report.json`: full config, RNG seeds, training curve, IID and OOD accuracy, present/absent split, loss, max/mean gain, average state norm, and amplitude stress tests.
- `weights.npz`: the actual learned parameters.
- `trace.json`: measured gain matrices, node norms and null mass from the **first** fixed IID test trial (not cherry-picked).
- `trace.html`: an offline interactive lattice viewer. Open it in your browser and advance the settling cycles. Click a node to isolate its incoming bonds.
- `acute.json`: frozen-weight interventions if the optional acute script is run.
- parent `summary.json`: all completed arms and seeds.

The stress test multiplies cue, value, or compatibility amplitude independently by 0.25, 0.5, 1, 2, 4 and 8. Normalized gains are bounded mathematically; whether this improves learned behavior is measured rather than assumed. The viewer's matching-source highlight is a ground-truth overlay, not an input used by the network.

## First measured results

[Read the full experimental ledger](results/README.md). Three seeds per arm; all planned runs retained. Lookup accuracy was 96.4% for the lattice versus 37.7% for isolated vertical stacks and 100% for all-to-all recurrence. Competitive gains stayed within the mathematically imposed budget, but did not clearly improve accuracy versus independent gates. Removing MLP recoding improved held-combination lookup generalization (86.1% versus 34.3%), whereas on the two-field arithmetic task it reduced IID accuracy from 65.6% to 33.9%. These are toy-task results, not evidence for biological equivalence.

## Research questions

- Does lateral connectivity let distant evidence influence a local column? The stack isolation test exercises this causally.
- Does shared gain competition improve absent-key detection or amplitude robustness compared with independent gates and standard softmax?
- Does descending context help select the proper computation?
- Does local MLP recoding help a task that requires synthesis rather than retrieval?
- What changes at each settlement cycle? Can we identify reusable low-rank control directions and eventually compile them, as in [PortablePlatonicLLMoperations](https://github.com/anttiluode/PortablePlatonicLLMoperations)?

The hypothesized analogy is useful because these mechanisms can be experimentally removed. The results are **not** evidence that the earlier SmolLM cue leaks or amplitude cliff are cured. That requires an intervention in the original model. It is also not a causal test on living brain data.

Related biological inspiration: Larkum [1999](https://doi.org/10.1038/18686), Rikhye et al. [2018](https://doi.org/10.1038/s41593-018-0269-z), and Carrillo-Reid et al. [2019](https://doi.org/10.1016/j.cell.2019.05.045). The exact neural mechanisms and anatomical correspondences remain hypotheses.
