# Minimal Automata and Fading Echoes: How Predictive Recurrent Networks Allocate Capacity

**Toviah Moldwin, Raneem Mahajne, and Idan Segev**  
Edmond and Lily Safra Center for Brain Sciences, The Hebrew University of Jerusalem

---

## Abstract

When a recurrent neural network (RNN) learns to predict the next character in an unsegmented stream of words, what internal representation does it actually build? Formal language theory offers two sharply different reference structures for a finite vocabulary: the **prefix tree (trie)**, which keeps a separate state for every partial word, and the **minimal deterministic finite automaton (minimal DFA)**, which merges any partial words that share the same legal continuations and collapses all completed words into a single boundary state. Here we study single-layer Elman RNNs trained solely with vanilla stochastic gradient descent (SGD; no dropout, no weight decay) across real-English and artificial vocabularies to separate what the network actively maintains from what merely lingers in its hidden state. Using a controlled five-vocabulary cross that varies minimal DFA size and trie size independently by 4×, we find that effective neural dimensionality and unit decorrelation grow with minimal DFA size, while staying nearly flat across a 4× increase in trie size; training time, by contrast, slows with both. Sweeping hidden size $H$ on a fixed vocabulary shows that when capacity is tight ($H < \text{DFA states}$), decoding of past letters peaks during learning and then drops back down onto the minimal-DFA baseline, while word identity is encoded across multi-step trajectories rather than single-step clusters. Finally, a square $100 \times 100$ sweep across 100 vocabularies and 2,500 SGD runs maps three distinct capacity regimes: an unsolvable region when $H$ is very small, an active-forgetting region below the $H = \text{DFA}$ diagonal where within-word history stays intact while previous-word history is wiped out, and an ample-capacity region above the diagonal where past letters linger in spare dimensions while effective dimensionality stops growing with $H$.

---

## 1. Introduction

If you train a recurrent neural network to predict the next symbol in a continuous, unspaced stream of words, it quickly learns to generate valid words and place uncertainty at word boundaries (Elman, 1990; Cleeremans et al., 1989). The harder question is what internal representation sits behind that behavior. This problem sits at the intersection of mechanistic interpretability—where recent work has asked whether sequence models recover minimal belief states or learn other finite-state representations (Crutchfield & Young, 1989; Liu et al., 2023; Shai et al., 2024)—and, as a classic motivation from cognitive science, unsupervised statistical learning, where listeners pick out words from continuous speech without pauses or feedback (Saffran et al., 1996; Aslin et al., 1998).

For any finite vocabulary of words, formal language theory defines two natural candidate representations (**Figure 1A**). At one extreme is the **prefix tree (trie)**, which assigns a unique state to every partial word (`p`, `pl`, `pla`, `plat`, `plate`). Knowing the trie state tells you the exact partial word so far, and at word end tells you which word just finished. At the other extreme is the **minimal deterministic finite automaton (minimal DFA)**, which merges any partial words that have the exact same legal future continuations—for instance merging `a`, `pla`, and `sla` because all three continue with `t → e → word end`—and merges all completed words into a single shared boundary state.

Looking at hidden activity with a linear classifier does not immediately tell these two structures apart. Even if a network only needs the minimal DFA to predict the next character, past inputs do not vanish instantaneously in a recurrent network; they can linger as fading echoes in spare dimensions of the hidden state. If a linear probe recovers an unmerged prefix, a past letter, or a word's identity from hidden activations, we have to ask: is the network actively allocating capacity to track the prefix tree, or are we just reading out a passive fading echo?

In this paper, we disentangle these two mechanisms using plain single-layer Elman RNNs trained strictly with vanilla SGD (no dropout, no weight decay) across four sets of experiments totaling over 2,700 runs. We start with a simple intuition for why the ratio between hidden width $H$ and minimal DFA size governs both dimensionality and forgetting (with formal statements and proofs deferred to **Appendix A**). We then test those predictions step by step: on a small diagnostic English lexicon, across 50 random vocabularies, on a controlled cross that separates minimal DFA size from trie size, across a hidden-size sweep with exact DFA baselines, and finally across a full $100 \times 100$ capacity phase diagram.

---

## 2. Setup and Theoretical Intuition

### 2.1 Streams, Reference Automata, and Model

Each training stream is formed by concatenating uniformly sampled words from a finite vocabulary $\mathcal{V}$ with no spaces or boundary tokens. At each character step $t$, we track two ground-truth discrete states: the current **trie state** (the exact partial word emitted so far) and the current **minimal DFA state** (obtained by looping every completed word back to the root and applying Hopcroft minimization). All completed words map to a single shared boundary state in the minimal DFA.

Every model in the paper is an identical single-layer Elman RNN with hidden size $H$:

$$
\mathbf{h}_t = \tanh(W_{xh}\mathbf{x}_t + W_{hh}\mathbf{h}_{t-1} + \mathbf{b}_h), \qquad \hat{\mathbf{p}}_{t+1} = \mathrm{softmax}(W_{\text{out}}\mathbf{h}_t + \mathbf{b}_y),
$$

where $\mathbf{x}_t$ is the one-hot current letter. Weights are initialized from $\mathcal{N}(0, 0.01^2)$ with zero biases and trained by truncated BPTT using vanilla SGD ($\eta = 0.01$, gradient clipping to $[-5, 5]$, no dropout, no $L_2$ regularization) to minimize next-character cross-entropy. Keeping the optimizer and architecture completely uniform avoids adaptive-optimizer transients and lets us compare hidden sizes and vocabularies directly.

### 2.2 Why Hidden Capacity Splits Behavior Into Three Regimes

Before turning to experiments, three simple observations explain why minimal DFA size—rather than trie size—controls dimensionality, and why $H = |\mathcal{Q}_{\min}|$ (where $|\mathcal{Q}_{\min}|$ is the number of minimal DFA states) acts as a dividing line for memory. Formal statements and derivations appear in **Appendix A**.

**Minimal DFA sets what prediction requires.** By definition, two partial words that belong to the same minimal DFA state have identical probabilities for every future character. Once the network predicts those distributions accurately, the cross-entropy loss puts no pressure on the network to keep merged prefixes apart. As a result, the output layer only needs enough dimensions to represent the distinct next-character distributions of the minimal DFA—not the full trie. Moreover, because $\tanh$ is nonlinear, a network can pack $|\mathcal{Q}_{\min}|$ states into far fewer than $|\mathcal{Q}_{\min}|$ dimensions, so the minimum hidden size needed simply to *solve* the task can be much smaller than $|\mathcal{Q}_{\min}|$.

**Spare dimensions create fading echoes; tight capacity forces active forgetting.** Consider the subspace spanned by the $|\mathcal{Q}_{\min}|$ minimal-DFA state representations inside $\mathbb{R}^H$. When $H > |\mathcal{Q}_{\min}|$, the minimal DFA cannot span all of $\mathbb{R}^H$, leaving spare directions that the output readout does not depend on. Information about earlier letters—such as which word just ended before the boundary—can drift into those unused directions without hurting next-character predictions, surviving as a passive fading echo. When $H < |\mathcal{Q}_{\min}|$, however, there are no spare directions left. Any leftover trace of the previous word now overlaps with the directions the network uses to predict the next word, adding prediction error at word boundaries. To lower the loss, SGD must actively contract those cross-boundary directions, wiping out previous-word history while keeping within-word transitions intact.

**Words are trajectories, not points.** Every word starts from the same boundary hub, walks through a sequence of states, and returns to that hub. Because the states belonging to a single word are spread across different parts of hidden space—and some are shared with other words—a single linear classifier applied at one timestep cannot easily group all steps of a word together. Reading out the full multi-step trajectory across the word, by contrast, recovers the path uniquely even when $H$ is very small.

### 2.3 Experiments and Measurements

We test these ideas across four suites of experiments:

1. **Diagnostic 7-word English lexicon (Figures 1–3):** `ate, cat, hat, plate, plum, slate, slum` (9 minimal DFA states, 23 trie states; $H = 50$, 6 seeds). Used to inspect single-unit activity, surface PCA geometry, and deeper readouts in detail.
2. **50 mixed-length English vocabularies (Figure 4, Appendix C):** Random draws of 1–25 words of lengths 3–6 from an 80-word English bank (4–49 minimal DFA states, 3–96 trie states; $H = 100$). Maps how learning time, dimensionality, and geometry scale in random vocabularies.
3. **Controlled 5-vocabulary English cross and capacity sweep (Figures 5–6, Appendix B):** Five 5-letter English vocabularies designed so one arm quadruples minimal DFA size (`13, 25, 49`) at fixed trie size (`60`, 12 words, matched per-character entropy) and the other arm quadruples trie size (`30, 60, 120`, 6 to 27 words) at fixed minimal DFA size (`25`). Trained across 5 seeds at $H = 100$ and $H = 32$. We then hold the central 25-state vocabulary fixed and sweep $H$ from 8 to 128 across 6 seeds with 24 training snapshots.
4. **Square $100 \times 100$ capacity sweep (Figure 7):** 100 artificial prefix-free vocabularies (lengths 4–6 over a 20-letter alphabet, 4 distinct vocabularies for every minimal DFA size from 4 to 100 in steps of 4) crossed with 25 hidden sizes ($H = 4$ to 100 in steps of 4), totaling 2,500 vanilla SGD runs (25,000 steps each). Artificial prefix-free vocabularies let us scale cleanly to 100 states without English nested-word collisions.

We measure **word accuracy** as the fraction of characters in free-generated rollouts that parse into valid vocabulary words (using $\le 3\%$ word error as our convergence criterion). Effective dimensionality is measured by the participation ratio $\mathrm{PR} = (\sum_i \lambda_i)^2 / \sum_i \lambda_i^2$ and $d_{90}$ (the number of PCs capturing 90% of variance), alongside mean absolute pairwise unit correlation $\langle\lvert r\rvert\rangle$. All linear probes use 3-fold cross-validated $L_2$-regularized logistic regression, reporting chance-corrected accuracy (0 = chance, 1 = perfect). Whenever we ask how much information goes beyond the minimal DFA, we compare against a **DFA oracle** computed by running the same linear probe on one-hot minimal DFA states.

---

## 3. Results

### 3.1 Minimal DFA at the Surface, Prefix Echoes Below It

On the 7-word lexicon, next-character prediction rapidly solves the unsegmented stream (**Figure 1C**): validation cross-entropy reaches the theoretical branching floor, free-generation word error drops below 3% within roughly 800 steps, and generated words match the uniform training distribution without dropping any words.

![Prefix tree and minimal DFA of the seven-word lexicon, Elman RNN and BPTT training setup, and unsupervised acquisition](../figures/demo/fig01_dfa_rnn_learning_c3_v3.jpg)

**Figure 1.** Reference automata, model setup, and acquisition on the 7-word English lexicon (`ate, cat, hat, plate, plum, slate, slum`). **A:** Unfolded prefix tree (23 partial words, left) compared to its color-matched minimal DFA (9 states, right), showing suffix merging and the shared word-boundary hub. **B:** Elman RNN and truncated BPTT training setup. **C:** Training/validation cross-entropy, free-generation word error, and total-variation distance from uniform word frequencies over training ($H = 50$, seed 1), with sample output before and after training.

Inspecting hidden activations alongside the model's output probabilities (**Figure 2**) shows how closely online activity tracks the minimal DFA. Inside deterministic stems, output probability locks near 1.0; at branching prefixes (`pl`, `sl`), probability splits evenly between `a` and `u`; and at the end of every word—regardless of whether the word had 3, 4, or 5 letters—probability spreads evenly over all valid word-starting letters (**Figure 2A**). Averaging hidden activity by partial word across all 23 prefixes produces clean blocks that line up directly with the 9 minimal DFA states (**Figure 2B**), grouping `{p, s}`, `{c, h}`, `{pl, sl}`, `{ca, ha}`, `{pla, sla}`, `{plu, slu}`, `{at, plat, slat}`, and all seven completed words into the same boundary pattern.

![Full-width sequential and prefix-condensed hidden activations and next-character predictions on the seven-word lexicon](../figures/demo/fig02_dfa_act_prob_c3_v5.jpg)

**Figure 2.** Hidden-unit activity and next-character predictions on the 7-word lexicon ($H = 50$, seed 1). **A:** Sequential stream excerpt with clustered hidden activations (top) aligned directly above next-character output probabilities (bottom; red dots = true next letter; tick colors = minimal DFA states from **Figure 1A**). **B:** Activations averaged across all 23 unique partial words (top) above matching averaged predictions (bottom), showing blocks aligned to minimal DFA states and a shared 7-word boundary band.

Looking closer at the population geometry (**Figure 3**) reveals the split between the high-variance surface and the deeper dimensions:

- **At the surface:** Partial words that share a minimal DFA state correlate strongly with one another (**Figure 3A**, average cosine 0.89 vs. −0.12 between different states; **Figure 3D**) and sit in tight clusters in the top two principal components (**Figure 3B**, 64% of variance). During free generation in that same 2D plane (**Figure 3C**), each word traces a repeatable loop leaving from and returning to the shared boundary hub, and a linear classifier recovers the minimal DFA state with 100% accuracy from just the top 3 PCs (**Figure 3E**).
- **Below the surface:** Because $H = 50$ is much larger than the 9 minimal DFA states, merged prefixes do not collapse to a single point. Exact repeats of the same prefix align even more tightly than distinct prefixes sharing a DFA state (cosine 0.99 vs. 0.89; **Figure 3D**), and adding deeper PCs lifts linear readout of the full trie from its 0.40 DFA-only baseline up to 0.64 (**Figure 3E**).

![Prefix correlation matrix, surface minimal-DFA geometry, closed-loop trajectories, cosine alignment, and condensed decoding on the 7-word diagnostic lexicon](../figures/demo/fig03_pca_and_decoding_c3_v6.jpg)

**Figure 3.** Population geometry and linear decoding on the 7-word lexicon ($H = 50$, seed 1). **A:** Pairwise correlation matrix across all 23 averaged partial words (ticks colored by minimal DFA state). **B:** 2D PCA of all 23 averaged prefix states. **C:** 160-step closed-loop rollout in the same PCA plane (dark teal = shared boundary hub; inset = full-space trajectory cosine for same vs. different words). **D:** Pairwise cosine similarity for exact prefix repeats vs. distinct prefixes sharing a minimal DFA state. **E:** Chance-corrected linear decoding of minimal DFA (blue) and trie state (indigo) from top-$k$ PCs (solid) and random $k$-unit subsets (dashed; dotted line = 0.40 DFA-only trie baseline).

---

### 3.2 Scaling Across 50 Mixed Vocabularies—and the Scaling Confound

Across 50 random mixed-length English vocabularies (4 to 49 minimal DFA states, $H = 100$), network behavior and geometry scale smoothly with lexicon size (**Figure 4**). Training time grows systematically with minimal DFA size ($R^2 = 0.95$ on a log scale; **Figure 4A–C**). As vocabularies get larger, the PCA spectrum flattens (**Figure 4D**) and hidden units break out of synchronized bands into more independent trajectories (**Figure 4E**), pushing average pairwise unit correlation down linearly from 0.63 to 0.18 ($R^2 = 0.80$; **Figure 4G**). Meanwhile, distinct prefixes sharing a minimal DFA state remain aligned while different DFA states drift from negative cosine similarity toward zero (**Figure 4F**), packing states into nearly perpendicular directions.

![Scaling of acquisition curves, dimensionality, activation rasters, minimal-DFA cosine geometry, and unit decorrelation across 50 mixed vocabularies](../figures/compare/fig_mixed_scaling_and_geom_v9.jpg)

**Figure 4.** Scaling across 50 mixed-length English vocabularies ($H = 100$, seed 1). **A:** $\log_{10}$ training steps to $\le 3\%$ word error vs. minimal DFA size ($R^2 = 0.95$). **B–C:** Validation cross-entropy and word-error curves colored by DFA size. **D:** Closed-loop PCA variance spectra. **E:** Representative 100-step hidden-unit rasters from 4 to 49 DFA states. **F:** Within-DFA, between-DFA, and $\Delta\cos$ population cosine similarity with linear fits. **G:** Mean absolute unit correlation $\langle\lvert r\rvert\rangle$ vs. minimal DFA size (linear fit, $R^2 = 0.80$).

There is, however, an obvious confound in random vocabularies: minimal DFA size and trie size are almost collinear ($r = 0.95$). From **Figure 4** alone, we cannot tell whether the network expands its dimensionality because the minimal DFA has more states, or simply because there are more words and prefixes in the trie.

---

### 3.3 Separating Minimal DFA Size From Trie Size

Our controlled five-vocabulary English cross breaks that confound (**Figure 5** at $H = 100$; full $H = 32$ results in **Appendix B**). Every seed reaches $\le 3\%$ word error on all five vocabularies, and the two axes of the cross separate cleanly:

- **Dimensionality tracks minimal DFA size, not trie size.** When we hold minimal DFA fixed at 25 and quadruple trie size from 30 to 120 (expanding the vocabulary from 6 words to 27 rhyming words), the PCA variance spectra stay tightly bunched (**Figure 5C**, bottom). At $H = 32$, all three curves sit virtually on top of one another (participation ratio stays around 5–6 and unit correlation stays flat); even at $H = 100$, quadrupling the trie changes effective dimensionality only slightly. By contrast, when we hold trie size fixed at 60 (exact same 12 words of length 5 and identical per-character entropy) and quadruple minimal DFA size from 13 to 49, the PCA spectra fan out widely (**Figure 5C**, top), roughly doubling effective dimensionality at both $H = 100$ and $H = 32$ and driving unit correlations down. Tracking dimensionality over training (**Figure 5B**) shows that every network first compresses from random initialization down to a few dimensions and then expands to the dimension demanded by its minimal DFA.
- **Training speed slows with *both* minimal DFA size and trie size.** Unlike dimensionality, convergence time slows substantially along both arms (**Figure 5A**): roughly 2–3× slower when quadrupling minimal DFA size, and 2.5–4× slower when quadrupling trie size. Intuitively, larger DFAs force the network to carve out and separate more predictive states, whereas larger tries at fixed DFA make individual words rarer and force the network to route more distinct word-initial letters into the same 25 states—taking longer to learn without needing extra population dimensions.
- **Surface vs. deeper PCs.** Across all five vocabularies, minimal DFA decoding hits 1.00 within the top 3–5 PCs (**Figure 5D**), while trie decoding lags well behind and drops further when hidden capacity shrinks from $H = 100$ to $H = 32$ (**Appendix B**).

![Controlled real-English cross at H=100 showing learning curves, dimensionality over training, PCA spectrum, and surface vs deeper PCs](../figures/compare/fig_dfa_vs_trie_cross_h100.jpg)

**Figure 5.** Controlled 5-vocabulary real-English cross ($H = 100$, mean ± s.e.m. over 5 seeds). **Top row:** Varying minimal DFA (`13, 25, 49`) at fixed trie size (`60`, 12 five-letter words). **Bottom row:** Varying trie size (`30, 60, 120`, 6 to 27 words) at fixed minimal DFA (`25`). **A:** Free-generation word accuracy over training (dashed = 97% criterion). **B:** Participation ratio ($\mathrm{PR}$) across training snapshots. **C:** Final cumulative PCA variance spectra (dashed = 90%; legend lists mean $\mathrm{PR}$ and unit correlation). **D:** Linear decoding of minimal DFA (solid) and trie state (dashed) from top-$k$ PCs.

---

### 3.4 Tight Capacity Triggers Active Forgetting; Words Live as Trajectories

If dimensionality only tracks the minimal DFA, why can we still decode past letters and unmerged prefixes from hidden activity? Holding the central vocabulary fixed (`DFA = 25`, `Trie = 60`) and sweeping only hidden capacity $H$ from 8 to 128 across 6 seeds reveals what happens below the surface (**Figure 6**).

To separate true memory of earlier letters from information already implied by the minimal DFA state, we plot the exact DFA-only baseline (dashed horizontal lines) for `1`, `2`, `3`, and `4` letters back. At tight capacity ($H = 12 < 25$, **Figure 6A**), decoding of all four lookbacks rises sharply early in training and then **decays straight back down toward the DFA-only baselines**, while trie decoding peels away from minimal DFA decoding even as word accuracy reaches 99%. At ample capacity ($H = 128 > 25$, **Figure 6B**), the network has plenty of unused dimensions, so all four lookbacks stay permanently well above the DFA baselines. Summarizing post-peak decay (`peak − final`) across all hidden sizes (**Figure 6C**) shows a clear transition: decay stays large across all four lookbacks whenever $H < 25$, and drops steadily once $H$ passes the 25-state mark.

The same sweep also tests whether networks form dedicated lexical clusters for words (**Figure 6D**). If you decode word identity from the **full 5-step hidden trajectory** across a word, accuracy stays near 0.93–1.00 even down at $H = 8$. If you instead train a **direct single-step linear word decoder** on $\mathbf{h}_t$, it performs worse than a two-stage decoder that first decodes the trie state and then maps each prefix to its most likely word—and at $H = 8$ it falls even below the single-step DFA baseline. On short words at large $H$, single-step word decoding only looks high because fading prefix echoes carry the trie state; the underlying representation of a word is a trajectory through the predictive state machine, not a static word cluster.

![2x2 Figure 6 showing pure H-sweep on DFA 25 mixed English vocab: A-B learning trajectories with 1-4 back and DFA oracles, C post-peak decay vs H, and D word-identity decoding via full trajectory vs single step](../figures/compare/fig06_capacity_forgetting_and_word_readout.jpg)

**Figure 6.** Pure hidden-size capacity sweep ($H = 8\text{–}128$) on `dfa25_trie60` (25 minimal DFA states, 60 trie states; 6 seeds, mean ± s.e.m.). **A–B:** Decoding of minimal DFA (red), trie state (pink), and `1`–`4` letters back (light green to blue) with matching-color DFA baselines (dashed), word accuracy (dashed black), and inverted validation cross-entropy (dotted orange, right axis) at tight ($H = 12$, **A**) vs. ample ($H = 128$, **B**) capacity. **C:** Post-peak decay (`peak − final`) for `1`–`4` letters back vs. $H$ (vertical dotted line = `DFA = 25`). **D:** Word-identity decoding from the full 5-step trajectory (black) compared against single-step trie-induced (dashed pink), direct (blue), and DFA-induced (dotted red) readouts.

---

### 3.5 Mapping the Full $100 \times 100$ Capacity Phase Diagram

To see where these transitions sit across a wide range of automaton sizes—without relying on arbitrary threshold choices—we ran a square linear sweep across minimal DFA sizes from 4 to 100 and hidden sizes $H$ from 4 to 100 (step 4 on both axes, 4 distinct artificial prefix-free vocabularies per cell, 2,500 vanilla SGD runs; **Figure 7**). Plotting every readout directly against the $45^\circ$ `H = DFA` diagonal exposes all three capacity regimes in one view:

- **Solvability and learning speed (Figure 7A):** The grey `unsolved` wedge on the upper-left shows that networks fail to learn the language only when hidden size is roughly five times smaller than the minimal DFA ($H \lesssim 0.2\,\text{DFA}$, reaching $H \approx 20$ at 100 DFA states). Everywhere to the right of that narrow strip, networks solve the task, with training time rising smoothly with DFA size and speeding up as $H$ increases.
- **Active forgetting vanishes across `H = DFA` (Figure 7B):** Post-peak `1-back` decay lights up as a bright triangular wedge filling the solved region above the diagonal ($H_{\text{solve}} < H < \text{DFA}$), then drops to zero right across the $45^\circ$ `H = DFA` line all the way from 4 to 100 states.
- **Dimensionality flattens in $H$ past `H = DFA` (Figure 7C):** Effective dimensionality ($\mathrm{PR}$) is squeezed along the left edge when $H$ is small, but once $H$ crosses the `H = DFA` diagonal the bands turn horizontal—adding more hidden units no longer increases population dimensionality, which scales vertically with minimal DFA size alone.
- **Selective forgetting across word boundaries (Figure 7D–E):** Comparing raw `1-back` decoding on **same-word** letters (**Figure 7D**) directly against **previous-word** letters (**Figure 7E**) on the same `0–1` scale makes the mechanism visually obvious. Same-word `1-back` stays near 1.0 across the entire solvable plane, even deep inside the tight-capacity wedge where $H < \text{DFA}$. Previous-word `1-back`, on the other hand, is wiped out to near zero throughout that exact tight-capacity wedge, and jumps back to near 1.0 as soon as spare dimensions open up across the `H = DFA` line. Raw **trie decoding** (**Figure 7F**) shows the same bottleneck drop on the left and saturates across the ample-capacity region.

![Square 100x100 linear 2D capacity phase diagram across minimal DFA size 4 to 100 and hidden size H 4 to 100](../figures/compare/fig_dfa_h_capacity_phase.jpg)

**Figure 7.** Square $100 \times 100$ linear capacity phase diagram across 100 artificial prefix-free vocabularies (4 per minimal DFA size `4–100`, step 4) and 25 hidden sizes (`H = 4–100`, step 4; 2,500 vanilla SGD runs; dashed = $45^\circ$ `H = DFA` line). **A:** $\log_{10}$ iterations to solve ($\le 3\%$ word error; grey = unsolved within 25,000 steps). **B:** Post-peak `1-back` memory decay (`peak − final`). **C:** Effective dimensionality (participation ratio $\mathrm{PR}$). **D–E:** Raw chance-corrected `1-back` decoding (`0–1`) split into **same-word** (**D**) vs. **previous-word** (**E**) letters. **F:** Raw trie-state decoding (`0–1`).

---

## 4. Discussion and Limitations

**What linear probes can hide in sequence models.** Recent interpretability work has shown that sequence models build geometric representations of belief states and finite automata (Crutchfield & Young, 1989; Littman et al., 2001; Liu et al., 2023; Shai et al., 2024). Our results highlight an important practical lesson for interpreting linear probes in these systems. When a network is wider than the number of minimal predictive states ($H > |\mathcal{Q}_{\min}|$), unused directions in hidden space act as a passive reservoir that carries fading echoes of past inputs—including previous-word letters, unmerged prefixes, and, on short words, partial lexical identity. A linear probe taken at a single width can therefore mistake passive fading memory for an actively maintained representation. Varying capacity across $H = |\mathcal{Q}_{\min}|$ and comparing readouts against DFA-only baselines cleanly separates the two.

**Connections to biological sequence learning.** Although our analysis focuses on formal automata and RNN capacity, unsegmented word streams are also the classic laboratory paradigm for statistical learning in infants and adults (Saffran et al., 1996; Aslin et al., 1998; Frank et al., 2010). In that literature, local transitional-probability accounts and explicit word-chunking models have often been treated as opposites. Predictive recurrent networks offer a simpler middle ground: the circuit actively allocates dimensions to an orthogonalized minimal state machine—much like the orthogonalized state machines recently observed in mouse hippocampus during sequence learning (Sun et al., 2025)—while short-lived echoes of recent prefixes remain readable below the surface when capacity allows.

**Limitations.** Three boundaries define the scope of our results. First, we restricted all experiments to single-layer Elman RNNs trained with vanilla SGD so the dynamics stay transparent; testing gated recurrent networks (GRUs, LSTMs) and causal Transformers on the same controlled cross and $100 \times 100$ plane is a natural next step to see how gating and attention shift the forgetting wedge. Second, our streams are discrete, noiseless, and uniform; adding acoustic variability or skewed word frequencies generalizes minimal DFAs to continuous belief-state manifolds. Third, while our subspace argument explains why forgetting drops out at $H = |\mathcal{Q}_{\min}|$, pinning down a tight analytical formula for the sublinear solvability boundary ($H \lesssim 0.2\,|\mathcal{Q}_{\min}|$) remains open.

---

## References

Aslin, R. N., Saffran, J. R., & Newport, E. L. (1998). Computation of conditional probability statistics by 8-month-old infants. *Psychological Science*, 9(4), 321–324.

Barak, O. (2017). Recurrent neural networks as versatile tools of neuroscience research. *Current Opinion in Neurobiology*, 46, 1–6.

Cleeremans, A., Servan-Schreiber, D., & McClelland, J. L. (1989). Finite state automata and simple recurrent networks. *Neural Computation*, 1(3), 372–381.

Crutchfield, J. P., & Young, K. (1989). Inferring statistical complexity. *Physical Review Letters*, 63(2), 105–108.

Elman, J. L. (1990). Finding structure in time. *Cognitive Science*, 14(2), 179–211.

Frank, M. C., Goldwater, S., Griffiths, T. L., & Tenenbaum, J. B. (2010). Modeling human performance in statistical word segmentation. *Cognition*, 117(2), 107–125.

Littman, M. L., Sutton, R. S., & Singh, S. (2001). Predictive representations of state. *Advances in Neural Information Processing Systems (NeurIPS)*, 14.

Liu, B., Ash, J. T., Goel, S., Krishnamurthy, A., & Zhang, C. (2023). Transformers learn shortcuts to automata. *International Conference on Learning Representations (ICLR)*.

Saffran, J. R., Aslin, R. N., & Newport, E. L. (1996). Statistical learning by 8-month-old infants. *Science*, 274(5294), 1926–1928.

Shai, A. S., Marzen, S. E., Teixeira, L., Oldenziel, A. G., & Riechers, P. M. (2024). Transformers represent belief state geometry in their residual stream. *Advances in Neural Information Processing Systems (NeurIPS)*, 37.

Sun, W., Winnubst, J., Natrajan, M., Lai, C., Kajikawa, K., Bast, A., Michaelos, M., Gattoni, R., Stringer, C., Flickinger, D., Fitzgerald, J. E., & Spruston, N. (2025). Learning produces an orthogonalized state machine in the hippocampus. *Nature*, 640(8057), 165–175.

Sussillo, D., & Barak, O. (2013). Opening the black box: Low-dimensional dynamics in high-dimensional recurrent neural networks. *Neural Computation*, 25(3), 626–649.

Vyas, S., Golub, M. D., Sussillo, D., & Shenoy, K. V. (2020). Computation through neural population dynamics. *Annual Review of Neuroscience*, 43, 249–275.

---

## Appendix

### Appendix A. Formal Statements and Proofs

Let $\mathcal{V} \subset \Sigma^+$ be a finite prefix-free vocabulary with unfolded prefix tree $\mathcal{T}(\mathcal{V})$ and Myhill–Nerode minimal DFA $\mathcal{M}_{\min}(\mathcal{V}) = (\mathcal{Q}_{\min}, \Sigma, \delta, q_{\mathrm{acc}})$, with quotient map $\pi: \mathcal{T}(\mathcal{V}) \to \mathcal{Q}_{\min}$, $q_t = \pi(p_t)$. For each $q \in \mathcal{Q}_{\min}$, let $\mathbf{p}^*(q) \in \Delta^{|\Sigma|-1}$ be the true conditional next-symbol distribution $P(x_{t+1} \mid q_t = q)$ and $\mathcal{H}^* = \mathbb{E}[H(\mathbf{p}^*(q_t))]$ the branching entropy floor.

**Proposition 1 (Minimal-DFA Sufficiency and Output-Rank Lower Bound).**
1. The minimal DFA state $q_t = \pi(p_t)$ is a minimal sufficient statistic of the history $x_{1:t}$ for all future symbols $x_{t+1:\infty}$ and for the next-symbol cross-entropy objective $\mathcal{L}$.
2. Let $r_{\text{out}}$ be the minimum rank of a linear readout $W_{\text{out}}\mathbf{h}(q) + \mathbf{b}_y$ matching $\mathbf{p}^*(q)$ within $\varepsilon$ KL divergence across all $q \in \mathcal{Q}_{\min}$. Any RNN achieving $\mathcal{L} \le \mathcal{H}^* + \varepsilon$ satisfies $H \ge \mathrm{rank}(W_{\text{out}}) \ge r_{\text{out}}$, where $r_{\text{out}} \le \min(|\mathcal{Q}_{\min}| - 1, |\Sigma| - 1)$ depends only on $\mathcal{M}_{\min}(\mathcal{V})$ and is invariant to any expansion of $|\mathcal{T}(\mathcal{V})|$ that leaves $\mathcal{M}_{\min}(\mathcal{V})$ unchanged.
3. For any two distinct prefixes $u \neq v$ with $\pi(u) = \pi(v) = q$, matching $\mathbf{p}^*(q)$ gives identical expected output gradient $\mathbb{E}[\nabla_{\mathbf{h}_t}\mathcal{L}_{\text{out}} \mid p_t = u] = \mathbb{E}[\nabla_{\mathbf{h}_t}\mathcal{L}_{\text{out}} \mid p_t = v] = \mathbf{0}$.

*Proof.* (1) follows from Myhill–Nerode equivalence and i.i.d. word concatenation across $q_{\mathrm{acc}}$: future distributions depend on $x_{1:t}$ only through $q_t$, and merging any two inequivalent states strictly increases $\mathcal{L}$ by Gibbs' inequality. (2) follows because $\mathrm{softmax}(W_{\text{out}}\mathbf{h}_t + \mathbf{b}_y)$ maps $\mathbb{R}^H$ through an affine subspace of dimension $\mathrm{rank}(W_{\text{out}}) \le \min(H, |\Sigma| - 1)$. (3) follows by taking expectations of $\nabla_{\mathbf{h}_t}\mathcal{L}_{\text{out}} = W_{\text{out}}^\top(\hat{\mathbf{p}}_{t+1} - \mathbf{e}_{x_{t+1}})$ over $x_{t+1} \sim \mathbf{p}^*(q)$. Nonlinear $\tanh$ recurrence can pack $|\mathcal{Q}_{\min}|$ distinct state prototypes inside $H \ge r_{\text{out}} \ll |\mathcal{Q}_{\min}|$ dimensions, consistent with the observed sublinear solvability boundary $H_{\text{solve}} \lesssim 0.2\,|\mathcal{Q}_{\min}|$ in **Figure 7A**. $\square$

**Proposition 2 (Linear-Span Capacity Bound and the $H = |\mathcal{Q}_{\min}|$ Forgetting Boundary).**
Let $\bar{\mathbf{h}}(q) = \mathbb{E}[\mathbf{h}_t \mid q_t = q] \in \mathbb{R}^H$, $\mathcal{S}_{\mathrm{DFA}} = \mathrm{span}\{\bar{\mathbf{h}}(q) : q \in \mathcal{Q}_{\min}\}$, and $\boldsymbol{\delta}_t = \mathbf{h}_t - \bar{\mathbf{h}}(q_t)$ denote residual history variation not determined by $q_t$. To first order around the state trajectory, $\boldsymbol{\delta}_t$ evolves via the local Jacobian $J_t = \mathrm{diag}(1 - \mathbf{h}_t^2)\, W_{hh}$ with second-order excess loss

$$
\boldsymbol{\delta}_t \approx J_t \boldsymbol{\delta}_{t-1}, \qquad \Delta\mathcal{L}_t \approx \frac{1}{2}\, \boldsymbol{\delta}_t^\top W_{\text{out}}^\top \Sigma_{\mathbf{p}^*(q_t)} W_{\text{out}}\, \boldsymbol{\delta}_t,
$$

where $\Sigma_{\mathbf{p}} = \mathrm{diag}(\mathbf{p}) - \mathbf{p}\mathbf{p}^\top \succeq 0$ is the Fisher matrix of softmax cross-entropy.
1. *Ample capacity ($H > |\mathcal{Q}_{\min}|$):* Since $\dim(\mathcal{S}_{\mathrm{DFA}}) \le |\mathcal{Q}_{\min}| < H$, there exists a nontrivial orthogonal subspace $\mathcal{S}_{\mathrm{DFA}}^\perp$ of dimension at least $H - |\mathcal{Q}_{\min}|$. Components of $\boldsymbol{\delta}_t$ in $\ker(W_{\text{out}}) \cap \mathcal{S}_{\mathrm{DFA}}^\perp$ incur zero immediate loss and persist as passive fading echoes governed by the spectral radius of $J_t|_{\mathcal{S}_{\mathrm{DFA}}^\perp}$.
2. *Tight capacity ($H_{\text{solve}} < H < |\mathcal{Q}_{\min}|$):* The $|\mathcal{Q}_{\min}|$ prototypes cannot be linearly independent and generically span $\mathbb{R}^H$ ($\dim(\mathcal{S}_{\mathrm{DFA}}^\perp) = 0$). Residual carryover $\boldsymbol{\delta}_t$ across the shared boundary hub $q_{\mathrm{acc}}$ therefore projects onto $\mathrm{row}(W_{\text{out}})$ and subsequent transition Jacobians, incurring $\Delta\mathcal{L}_t > 0$. SGD lowers loss by contracting $\|J_t\boldsymbol{\delta}_{t-1}\|$ across word boundaries—erasing previous-word history (**Figure 7E**) while preserving within-word DFA transitions (**Figure 7D**). $\square$

**Proposition 3 (Oracle Sandwich and Trajectory-vs-Snapshot Readout).**
For any within-word target $Y_t$, define the DFA oracle $A_{\mathrm{DFA}}(Y) = \sup_f \mathrm{Acc}(f(q_t), Y_t)$ and trie oracle $A_{\mathrm{trie}}(Y) = \sup_f \mathrm{Acc}(f(p_t), Y_t)$. Since $q_t = \pi(p_t)$ is deterministic, $A_{\mathrm{DFA}}(Y) \le A_{\mathrm{trie}}(Y)$, bracketing non-leaking hidden-state readouts between tight capacity ($\boldsymbol{\delta}_t \to 0$) and ample capacity (fading echoes retaining $p_t$). Furthermore, because each word $w \in \mathcal{V}$ traverses $|w|$ distinct minimal-DFA states anchored to $q_{\mathrm{acc}}$, the set $\{\mathbf{h}_t : w_t = w\}$ is a non-convex multi-modal union of clusters; a single-step linear classifier $\mathbf{h}_t \to w_t$ therefore suffers from geometric non-separability compared to two-stage trie-induced marginalization ($\arg\max_w \sum_p P(w\mid p)\, P_{\text{net}}(p\mid \mathbf{h}_t)$) and full-trajectory decoding ($[\mathbf{h}_1, \dots, \mathbf{h}_{|w|}] \to w$). $\square$

---

### Appendix B. Controlled DFA-vs-Trie Cross at Tight Capacity ($H = 32$)

![Controlled real-English cross at H=32 showing identical dimensionality invariance to Trie and stronger Trie compression](../figures/compare/fig_dfa_vs_trie_cross_h32.jpg)

**Figure B1.** Controlled 5-vocabulary English cross at tighter capacity ($H = 32$, 5 seeds). Effective dimensionality stays invariant across a 4× jump in trie size (`PR = 6.6 → 5.5 → 5.3`) while doubling across minimal DFA size (`PR = 4.6 → 5.5 → 9.0`), and full-state trie readout drops to `0.54` (`dfa13_trie60`) and `0.75` (`dfa25_trie120`) while minimal DFA stays at `1.00`.

---

### Appendix C. Exploratory Synaptic Weight and Digraph-Motif Scaling

![Clustered weight matrices and signed weight distributions across DFA size](../figures/main/fig_weight_matrices_labeled.jpg)

**Figure C1.** Input ($W_{xh}$) and recurrent ($W_{hh}$) weight matrices and signed weight densities across minimal DFA size (50 mixed English vocabularies, $H = 100$, seed 1).

![Quantitative scaling of weight norms, graph structure, dyad motifs, and triad motifs vs minimal DFA size](../figures/main/fig_weight_motifs_3x4.jpg)

**Figure C2.** Exploratory scaling of Frobenius norms, input-drive fraction, top-1 letter mass, global edge density, shortest path length, and density-matched ($q = 0.75$) recurrent dyad/triad motifs across minimal DFA size (50 mixed vocabularies, $H = 100$, seed 1).
