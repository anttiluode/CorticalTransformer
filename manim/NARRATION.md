# Optional voiceover — CorticalTransformer

Read conversationally against the exported Manim sections. The film is silent by design; this is a suggested script, not a generated audio track. Leave pauses for the measured numbers and visual transitions. It can be shortened or edited to taste.

### 01 — From stack to lattice

Most transformers are built as a vertical stack. But the brain is not a single stack of processing stages. What if we treated a transformer block as a local computational module in a network of vertical and lateral connections? Antti's CorticalTransformer is a small, trainable battery of such modules. It's a way to ask what a different arrangement of computations can do.

### 02 — Directions

The project began with a different experiment: can a command be installed in a neural network as a gated change in its residual geometry? Two edited SwiGLU units carried competing factual operations. The two-unit patch was useful on typed state names, but its cue and scale were imperfect. Moving the operation between models exposed another problem. A map that preserves shared geometry is different from one that distorts a common part and its contrast. Hyperalignment across people is a related mathematical idea; context-dependent computations in prefrontal cortex offer another connection. Biological ensemble recall is evocative, but it is not the same mechanism.

### 03 — The column

König and Negrello suggest a computational correspondence between cortical layers and a transformer-like module. Top-down context arrives in the superficial cortex, lateral input supplies keys, and feedforward input supplies content. In their hypothesis, compatibility comes before inhibitory competition, and competitive gain comes before the routed content. Local interlaminar transformations recode it. In our artificial column, positive compatibility strengths share a bounded budget, including a null route. This is a mathematical implementation of a motif, not a reproduction of biological tissue.

### 04 — Control

The artificial lattice has a separate context-driven controller. While sensory content circulates locally, the controller changes queries and recoding gain. Phase Three teaches us that geometry matters: uniform cue scaling barely changed behavior, but a direction change at constant norm damaged it. RMS normalization contributes to that result. It is not proof of the same failure mode in language models.

### 05 — Attention over time

Zolnik and colleagues propose that the deepest cortical layer, layer six b, helps engage and maintain loops between layer five and the higher-order thalamus. A challenge is that reciprocal connections within those loops depress with activity. Their theory suggests that facilitating input from layer six b can support sustained activity. Context and neuromodulation converge on these neurons, and they have relatively little direct sensory thalamic drive. This is an intriguing analogy for a controller that holds an intention while sensory processing continues. It has not been demonstrated by our toy system.

### 06 — Persistent state

Can the command outlive the instruction that created it? We transplanted a remembered state into a different sensory history of the same trained network. The fast state carried the opposite donor's command after one trial in about ninety-six percent of distinct-answer tests. The slow state survived longer, but its dedicated rule memory was built in. Its retention is a leaky clock, not the biological activity-dependent facilitation described in the attention theory.

### 07 — Let the world teach the controller

Now remove the external rule pulse. The frozen lattice executes an action chosen by the controller. Only the result comes back — success or failure, sometimes incorrectly. The agent predicted a result before receiving feedback. Its prediction error can update a persistent state. A learned precision gain and retention decide how strongly that error changes the preference for an operation. In this controlled replay, the first contradictory outcome is the same in both paths. Repeated contradictions push the learned preference across zero. This is the binary outcome-feedback version of the question raised by predictive coding, not a cortical circuit proof.

### 08 — What we measured

Without persistent state or with shuffled outcomes, the controller is at chance. The trained controller approaches the known-statistics Bayesian reference in the noisy world. It becomes far less likely to switch after an isolated error. But the adaptive gain is not a clear accuracy improvement over a fixed learned gain: it trades fewer false switches for slower real reversals. And when the world no longer corrupts feedback, the previously learned persistence can become a disadvantage. These measurements are from the three saved models, not simulations of human behavior.

### 09 — The next experiment

What if two creatures started with the same network but lived in different worlds? One environment is stable and noisy; another changes quickly and is reliable. Vary those properties independently and test their learned controllers on the same evidence. It is a hypothesis, not a result yet. Perhaps some shared operations can coexist with different ways of deciding when to use them. The real question is whether a neural controller can learn how to govern its own computations through experience.
