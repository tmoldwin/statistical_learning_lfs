# A Recurrent Network Theory of Statistical Learning: Active Minimal Automata, Fading Prefix Echoes, and Dimensionality Scaling

> Working manuscript draft ([PDF](paper/draft.pdf) Â· [LaTeX](paper/draft.tex) Â· [Markdown](paper/draft.md) Â· [HTML](paper/draft.html)) Â· ELSC Annual Retreat 2026 Poster: [PDF](poster/poster.pdf) Â· [HTML](poster/index.html)

**Toviah Moldwin, Raneem Mahajne, and Idan Segev**  
Edmond and Lily Safra Center for Brain Sciences, The Hebrew University of Jerusalem

---

## Highlights

- Simple recurrent networks trained solely with vanilla SGD on next-character prediction actively maintain the **minimal DFA** at the high-variance surface of population activity.
- A controlled real-English cross shows that **neural dimensionality** and unit decorrelation scale strongly with **minimal DFA size**, remaining nearly invariant across a 4× increase in prefix-tree (trie) size (`PR = 6.6 → 5.3` at $`H = 32`$; `7.0 → 8.3` at $`H = 100`$).
- **Learning speed** slows sharply with **both** minimal DFA size (2.2–2.8×) and trie / word count (2.4–3.9×).
- Below the surface, irrelevant past letters (`1–4` back) peak early during learning and decay straight down onto their exact **minimal-DFA oracles** whenever hidden capacity is tight ($`H < |\mathcal{Q}_{\min}|`$), selectively erasing previous-word history.
- A comprehensive **square 100×100 linear 2D `(DFA size × H)` capacity sweep** across 100 artificial prefix-free mixed-length vocabularies (`DFA = 4–100`, `H = 4–100`, step 4; 4 replicates/cell = 2,500 vanilla SGD runs) maps three clean regimes across an order of magnitude: an unsolvable bottleneck wedge ($`H \lesssim 0.2\,|\mathcal{Q}_{\min}|`$), nested **`1-back` and `2-back` active-forgetting wedges** below $`H = |\mathcal{Q}_{\min}|`$, and a sharp cross-boundary reset transition.
- Word identity is encoded as a **state-space trajectory** rather than a single-step lexical cluster: direct single-step word readout strictly lags trie-induced readout at every $`H`$, whereas full-trajectory decoding reaches `0.93–1.00`.

---

## Abstract

When we listen to speech, words run together without pauses, yet infants and adults quickly learn where words begin and end—a process called statistical learning. Classic theories split into two camps: *transitional-probability models* mark boundaries wherever the next sound becomes hard to predict, whereas *chunking, cohort, and Bayesian lexicon models* track distinct partial and whole words. Here, we test what a simple recurrent neural network (RNN) trained solely by vanilla stochastic gradient descent (SGD) on next-character prediction actually builds across three sets of **real English vocabularies**, contrasting the maximally compressed **minimal deterministic finite automaton (minimal DFA)** against the lossless **prefix tree (trie)**. We find a sharp functional dissociation between **active predictive state** and **passive fading memory**. At the high-variance **surface** of population activity (top principal components and output readout), networks organize cleanly around the **minimal DFA**—clustering distinct prefixes that share identical legal continuations (within-DFA cosine = 0.89 vs. −0.12 between states on a 7-word lexicon) and anchoring recurring word loops to a shared boundary hub. Across 50 mixed-length English vocabularies ($`H = 100`$, DFA 4–49), learning time ($`R^2 = 0.95`$), unit decorrelation ($`\langle\lvert r\rvert\rangle`$: 0.63 → 0.18, linear $`R^2 = 0.80`$), dimensionality expansion, and near-orthogonal state packing all scale smoothly with automaton complexity. Crucially, because DFA size and trie size covary in random vocabularies ($`r = 0.95`$), we designed a **controlled five-vocabulary real-English cross** varying minimal DFA size 4× (`13 → 25 → 49`) at fixed trie size (`60`) and varying trie size 4× (`30 → 60 → 120`) at fixed minimal DFA size (`25`). This cross reveals a clean double dissociation: **network dimensionality** and unit decorrelation expand strongly with **minimal DFA size** (`PR = 5.9 → 9.8`, $`d_{90} = 7.8 \to 15.2`$ at $`H = 100`$; `PR = 4.6 → 9.0`, $`d_{90} = 6.4 \to 12.4`$ at $`H = 32`$) while staying nearly flat across a 4× jump in trie size (`PR = 6.6 → 5.5 → 5.3` at $`H = 32`$; `7.0 → 6.4 → 8.3` at $`H = 100`$), whereas **learning time** slows sharply with **both** minimal DFA size (2.2–2.8×) and trie / word count (2.4–3.9×). Sweeping hidden capacity ($`H = 8\text{–}128`$) on a fixed vocabulary (`DFA = 25`, `Trie = 60`) exposes what lives **below the surface**: under tight capacity ($`H < 25`$), decoding of `1` through `4` letters back peaks during acquisition and decays straight down onto exact **minimal-DFA oracles**, while direct single-step word decoding strictly lags trie-induced word decoding at every capacity and full-word trajectory decoding reaches `0.93–1.00`. Finally, a comprehensive **square 100×100 linear 2D `(DFA × H)` capacity sweep** across 100 artificial prefix-free mixed-length vocabularies (`DFA = 4–100`, `H = 4–100`, step 4; 4 replicates/cell = 2,500 vanilla SGD runs) maps three clean capacity phases across an order of magnitude: an unsolvable bottleneck wedge ($`H \lesssim 0.2\,|\mathcal{Q}_{\min}|`$), nested `1-back` and `2-back` active-forgetting wedges ($`H_{\text{solve}} < H < |\mathcal{Q}_{\min}|`$) where previous-word `1-back` echoes collapse onto the DFA oracle, and an ample-capacity echo regime across the **45° $`H = |\mathcal{Q}_{\min}|`$ diagonal** where effective dimensionality (`PR`) flattens in $`H`$ and scales solely with minimal DFA size (up to `PR ≈ 22`). Together, these results show that predictive RNNs represent words as trajectories through an actively maintained minimal automaton surrounded by capacity-limited fading prefix echoes.

**Keywords:** Statistical learning; Word segmentation; Predictive processing; Deterministic finite automata; Prefix trees; Recurrent neural networks; Representational dimensionality

---

## 1. Introduction

### 1.1 What do learners actually store during statistical learning?

Spoken language arrives as a continuous stream of sound with few reliable pauses between words. Yet 8-month-old infants, adults, and even non-human animals rapidly extract word-like patterns from just minutes of passive listening, with no feedback or instruction (Saffran, Aslin, & Newport, 1996; Aslin, Saffran, & Newport, 1998; Toro & Trobalón, 2005; Batterink, Paller, & Reber, 2019). Despite decades of behavioral and neural research, a basic question remains open: **What internal representation does a learner actually build when picking up words from an unsegmented stream?**

### 1.2 Two existing accounts: Local transitions and stored word chunks

Computational theories of statistical word segmentation have largely followed two paths (Thiessen, Kronstein, & Hufnagle, 2013):

1. **Local transitional-probability (TP) models** propose that learners track adjacent sound transitions—forward $`P(x_t \mid x_{t-1})`$ or backward $`P(x_{t-1} \mid x_t)`$—and place word boundaries wherever predictability drops (Saffran et al., 1996; Aslin et al., 1998; Pelucchi, Hay, & Saffran, 2009). This works for uniform non-overlapping artificial languages, but real vocabularies contain variable-length words, shared stems, and nested words (*hat* inside *hate*; *ate* inside *plate* and *slate*) where adjacent pairs are ambiguous.
2. **Explicit chunking, cohort, and Bayesian lexicon models**—such as PARSER (Perruchet & Vinter, 1998), TRACX (French, Addyman, & Mareschal, 2011), cohort models (Marslen-Wilson, 1987), and Bayesian word segmentation (Goldwater, Griffiths, & Johnson, 2009; Frank, Goldwater, Griffiths, & Tenenbaum, 2010)—handle overlapping variable-length words by explicitly extracting and storing discrete word entries in a mental dictionary.

### 1.3 Minimal DFA versus Prefix Tree (Trie) in recurrent predictive circuits

Here we examine a third, biologically grounded account: that statistical learning emerges when a recurrent neural circuit simply learns to predict the next symbol in a continuous stream, without built-in boundary detectors or explicit word slots (Buonomano & Maass, 2009; Sussillo & Barak, 2013; Barak, 2017; Vyas et al., 2020; Rao & Ballard, 1999; Friston, 2005; Clark, 2013). Classic work showed that simple recurrent networks (SRNs) trained on next-symbol prediction internalize finite-state machines (Cleeremans, Servan-Schreiber, & McClelland, 1989) and exhibit prediction-error spikes at word boundaries (Elman, 1990), while recent hippocampal recordings show that sequence learning drives neural populations to decorrelate into an **orthogonalized state machine** (Sun et al., 2025).

Formal language theory defines two sharply contrasted structures for tracking an unsegmented word stream (Marr, 1982; Crutchfield & Young, 1989; Littman, Sutton, & Singh, 2001):

- **The Prefix Tree (Trie)** sits at the lossless lexical extreme: every unique partial word $`w_{1:i}`$ (`p`, `pl`, `pla`, `plat`, `plate`) gets its own distinct state, ending in a distinct leaf for each completed word. Crucially, knowing the exact trie state deterministically specifies current letter, start-aligned position, and (at word completion) whole-word identity.
- **The Minimal Deterministic Finite Automaton (Minimal DFA)** sits at the maximally compressed predictive extreme: it collapses the trie by merging any two partial words that share the *exact same* legal future continuations (Myhill–Nerode equivalence classes)—for example merging `a`, `pla`, and `sla` (all predicting `t → e → word end`) and collapsing all completed words into a shared word-boundary accept hub.

**Figure 1A** compares the unfolded **prefix tree (trie; 23 unique prefixes)** directly alongside the color-matched **minimal DFA (9 states)** for our seven-word diagnostic lexicon (`ate, cat, hat, plate, plum, slate, slum`), showing both prefix branching (`pl`/`sl` → `-ate` vs. `-um`) and cross-length suffix merging (`a`/`pla`/`sla` → `t` → `e`, `plu`/`slu` → `m`, `ca`/`ha` → `t`) into a shared word-boundary accept hub.

![Prefix tree and minimal DFA of the seven-word lexicon, Elman RNN and BPTT training setup, and unsupervised acquisition](paper/figures/demo/fig01_dfa_rnn_learning_c3_v3.jpg)

**Figure 1.** Theoretical framework, model architecture, and unsupervised word acquisition on the seven-word diagnostic lexicon (`ate, cat, hat, plate, plum, slate, slum`). **A:** Unfolded **prefix tree (trie; 23 prefixes, left)** alongside its color-matched **minimal deterministic finite automaton (minimal DFA; 9 states, right)**, showing how distinct prefixes sharing identical legal continuations merge into shared predictive states and a single word-boundary accept hub. **B:** Single-layer Elman RNN architecture (top) and sliding-window truncated BPTT training setup (bottom), trained solely by next-character cross-entropy loss with no spaces or word labels. **C:** Training and validation cross-entropy per character (blue, green; left axis) alongside out-of-vocabulary error (dashed orange) and total-variation distance from the uniform training word distribution ($`\mathrm{TV}(P_{\text{gen}}, U)`$, dotted indigo; right axis) during free generation ($`H = 50`$, seed 1; top), with sample text generated before training (red = invalid) versus after training (green = valid vocabulary words across all three endings; bottom).

This formal contrast raises three specific questions that structure our investigation:

1. **Surface vs. below the surface:** In an unsegmented stream, does a predictive RNN collapse onto the minimal DFA, or does it preserve the full trie below the high-variance surface?
2. **Complexity scaling:** Does **learning difficulty** and **network dimensionality** (number of active dimensions, unit decorrelation, orthogonal packing) scale with **minimal DFA size** or **trie size**?
3. **Active maintenance vs. passive fading memory:** When trie distinctions *are* readable below the surface, is the network actively maintaining the trie—or are irrelevant prefix distinctions simply passive fading echoes that collapse toward the minimal DFA when hidden capacity shrinks or shared middles lengthen?

---

## 2. Computational Framework and Methods

### 2.1 Unsegmented streams, tries, and minimal DFAs

Each stream was generated by concatenating uniformly sampled words from a finite real-English vocabulary $`\mathcal{V}`$ with no spaces or boundary markers. For every vocabulary, we constructed both its unfolded **prefix tree (trie)** (one node per unique non-empty partial word $`w_{1:i}`$) and its exact **minimal DFA** $`\mathcal{M}_{\min}(\mathcal{V})`$ (state set $`\mathcal{Q}_{\min}`$) by looping every completed word back to the root and applying Hopcroft minimization. At each character step $`t`$, our primary ground-truth targets are the **minimal DFA state** ($`s_t \in \mathcal{Q}_{\min}`$), the **trie / prefix state** ($`p_t = w_{1:i}`$), past characters $`k`$ steps back ($`x_{t-k}`$, split into same-word vs. previous-word occurrences), and current word identity ($`w_t`$).

### 2.2 Experimental vocabularies

Because different questions require different lexical controls, we used three real-English vocabulary sets plus a large-scale artificial prefix-free bank for the 100×100 capacity sweep:

1. **Diagnostic 7-word lexicon** (`seven_word_c3_demo_ns`; DFA 9, Trie 23): `ate, cat, hat, plate, plum, slate, slum` (lengths 3–5; 10 letters). Tests surface minimal-DFA geometry, closed-loop word trajectories, and deeper trie readout (**Figures 1–3**).
2. **50 mixed-length English vocabularies** (`mixed_vocab_dfa_sgd`; DFA 4–49, Trie 3–96, $`r = 0.95`$): random draws of 1–25 words from an 80-word English bank (20 each of lengths 3–6). Maps observational scaling of learning speed, dimensionality, unit decorrelation, and exploratory weight/motif structure (**Figure 4, Supplementary Figures S2–S3**).
3. **Controlled 5-vocabulary real-English cross** (`dfa_vs_trie_cross_sgd_ns`): five 5-letter vocabularies spanning an exact 1× / 2× / 4× cross in (DFA, Trie) space—horizontal arm varying minimal DFA at fixed Trie = 60 ($`N = 12`$ words: `dfa13_trie60`, `dfa25_trie60`, `dfa49_trie60`), and vertical arm varying Trie at fixed minimal DFA = 25 (matched alphabet 19–20: `dfa25_trie30`, `dfa25_trie60`, `dfa25_trie120`). Causally separates minimal DFA size from trie size for learning speed and dimensionality (**Figures 5, S1**), and provides the central vocabulary (`dfa25_trie60`) for our pure hidden-size capacity sweep ($`H = 8\text{–}128`$, **Figure 6**).
4. **Square 100×100 artificial prefix-free capacity-sweep bank** (`sgd_2d_100x100_4rep`): 100 artificial prefix-free mixed-length vocabularies (lengths 4–6 over a 20-letter alphabet; 4 distinct vocabularies per minimal DFA size `4, 8, ..., 100`) extending the capacity phase diagram cleanly up to 100 minimal DFA states without English nested-word collisions (**Figure 7**).

### 2.3 Recurrent neural network architecture and training

All experiments trained identical single-layer Elman RNNs (**Figure 1B**):

```math
\mathbf{h}_t = \tanh(W_{xh}\mathbf{x}_t + W_{hh}\mathbf{h}_{t-1} + \mathbf{b}_h), \qquad \hat{\mathbf{p}}_{t+1} = \mathrm{softmax}(W_{\text{out}}\mathbf{h}_t + \mathbf{b}_y)
```

where $`\mathbf{x}_t \in \{0,1\}^{\lvert\Sigma\rvert}`$ is the one-hot current letter and $`\mathbf{h}_t \in (-1,1)^H`$ is the hidden state. Weights were initialized from $`\mathcal{N}(0, 0.01^2)`$ with zero biases, and **every model in the paper was trained with the exact same optimizer and regularization recipe**: pure **vanilla stochastic gradient descent (SGD)** ($`\eta = 0.01`$, gradient clipping to $`[-5, 5]`$, no dropout, no $`L_2`$ weight decay) using truncated BPTT to minimize next-character cross-entropy loss. Using pure vanilla SGD avoids early adaptive-step overshoots and saturation transients during initial learning while keeping all experiments strictly apples-to-apples:
- **Diagnostic 7-word lexicon (Figures 1–3):** $`H = 50`$, 6 independent-corpus seeds, window 20, eval every 25 steps.
- **50 mixed-length vocabularies (Figure 4, S2–S3):** $`H = 100`$, seed 1, window 20, 80,000-char stream, eval every 50 steps.
- **Controlled 5-vocabulary cross (Figures 5, S1):** identical hyperparameters across all five vocabularies ($`H \in \{32, 100\}`$, 5 independent-corpus seeds each, 100,000-char stream, window 20, weight snapshots saved across training).
- **Hidden-size capacity sweep (Figure 6):** `dfa25_trie60` across $`H \in \{8, 12, 16, 24, 32, 48, 64, 96, 128\}`$, 6 independent-corpus seeds per $`H`$, window 16, fixed 16,000 steps with 24 log-spaced weight snapshots shared identically across all runs.
- **Square 100×100 linear 2D `(DFA × H)` capacity sweep (Figure 7):** 100 artificial prefix-free mixed-length vocabularies (4 distinct vocabularies per minimal DFA size `4, 8, ..., 100`, 25 linear rows) × 25 linear hidden capacities (`H = 4, 8, ..., 100`, step 4) = 2,500 vanilla SGD runs, window 16, fixed 25,000 steps with 12 log-spaced snapshots and free-generation checks every 500 steps.

For early-stopping runs (Sets 1–3), we periodically evaluated free-generation **word error** (fraction of generated characters not parseable into valid words in $`\mathcal{V}^*`$; **word accuracy** $`= 1 - \text{word error}`$) and stopped once word error stayed ≤ 3% for 3 consecutive checks. On the 7-word demo we also tracked total-variation distance $`\mathrm{TV}(P_{\text{gen}}, U)`$ against the uniform word distribution to verify balanced generation without mode collapse.

### 2.4 Measuring geometry, dimensionality, linear readouts, and oracles

- **Population geometry & dimensionality:** On held-out streams (or closed-loop rollouts), we computed PCA variance spectra, **effective dimensionality** via the participation ratio $`\mathrm{PR} = (\sum_i \lambda_i)^2 / \sum_i \lambda_i^2`$ and $`d_{90}`$ (PCs needed for 90% variance), **unit decorrelation** via mean absolute pairwise unit correlation $`\langle\lvert r\rvert\rangle`$, and pairwise cosine similarity within vs. between minimal-DFA states (across distinct prefixes). For snapshot runs, we evaluated $`\mathrm{PR}`$ and linear readouts at log-spaced checkpoints across training.
- **Linear decoding & minimal-DFA oracles:** We trained stratified cross-validated $`L_2`$-regularized logistic regression classifiers on top-$`k`$ PCs, random unit subsets, or full $`\mathbf{h}_t`$, reporting chance-corrected accuracy $`\mathrm{Acc}_{\text{cc}} = (\mathrm{Acc} - 1/K)/(1 - 1/K)`$ (`0` = chance, `1` = perfect). To separate genuine memory of past letters from information already implied by the minimal DFA state, we computed the exact **minimal-DFA oracle** by running the identical cross-validated linear probe on one-hot minimal DFA states $`s_t`$.
- **Direct, trie-induced, and trajectory word-identity readouts:** To test whether the network forms coherent word clusters or instead encodes words as scattered state trajectories, we compared four word-identity decoders on identical held-out streams (**Figure 6D**): (1) **single-step direct** ($`\mathbf{h}_t \to w_t`$), (2) **single-step via trie readout** ($`\arg\max_w \sum_p P(w\mid p)\,P_{\text{net}}(p\mid \mathbf{h}_t)`$), (3) **single-step via DFA readout** ($`\arg\max_w \sum_q P(w\mid q)\,P_{\text{net}}(q\mid \mathbf{h}_t)`$), and (4) **full-word trajectory readout** ($`[\mathbf{h}_1, \dots, \mathbf{h}_L] \to w`$, concatenating hidden states across the completed word).

---

## 3. Results

### 3.1 Surface minimal-DFA geometry versus deeper prefix readouts on a short overlapping lexicon

**Vocabulary:** *Diagnostic 7-word real-English lexicon (`ate, cat, hat, plate, plum, slate, slum`; lengths 3–5; DFA = 9, Trie = 23; $`H = 50`$, 6 seeds).*

Training solely on next-character prediction rapidly solves the unsegmented stream (**Figure 1C**): validation cross-entropy drops to the branching floor (`0.53` nats/char), free-generation word error falls below 3% (`2.0%` on seed 1 in 825 steps), and $`\mathrm{TV}(P_{\text{gen}}, U)`$ drops from ~80% to `4.5%`, confirming balanced generation across all seven words.

Aligning hidden-unit activity above next-character predictions (**Figure 2**) shows how the network implements prediction online relative to the vocabulary's prefix tree and minimal DFA (**Figure 1A**). Inside deterministic stems, probability locks near 1.0; at branching prefixes (`pl`, `sl`), probability splits 50/50 between `a` and `u`; and at every word completion—across 3-, 4-, and 5-letter words—probability spreads evenly across all valid word-starting letters (**Figure 2A**). Averaging hidden activity by partial word across all 23 unique prefixes reveals crisp blocks aligned directly to minimal-DFA states in biclustered activations and averaged predictions (**Figure 2B**), grouping `{p, s}`, `{c, h}`, `{pl, sl}`, `{ca, ha}`, `{pla, sla}`, `{plu, slu}`, `{at, plat, slat}`, and all seven completed words into a shared word-boundary accept hub.

![Full-width sequential and prefix-condensed hidden activations and next-character predictions on the seven-word lexicon](paper/figures/demo/fig02_dfa_act_prob_c3_v5.jpg)

**Figure 2.** Aligned hidden-unit activity and next-character predictions on the seven-word diagnostic lexicon (`ate, cat, hat, plate, plum, slate, slum`; $`H = 50`$, seed 1). **A:** Sequential stream excerpt (`plum plate cat hat ate slum slate`): hierarchically clustered hidden activations ($`\tanh`$, top) aligned column-for-column above next-character probability distributions $`P(x_{t+1} \mid x_{1:t})`$ (bottom; red dots = actual next letter; tick color = minimal DFA state from **Figure 1A**). **B:** Prefix-condensed activity averaged across all 23 unique partial words (top) aligned above matching averaged predictions (bottom), showing crisp minimal-DFA blocks and a shared 7-word boundary probability band.

Inspecting the prefix-by-prefix correlation matrix (**Figure 3A**), the **surface** 2D PCA geometry (top 2 PCs, `63.8%` of variance; **Figure 3B**), closed-loop word trajectories (**Figure 3C**), and **deeper** population dimensions (**Figure 3D–E**) reveals a clean representational split:
- **At the surface (correlation blocks, 2D PCA, and recurring word loops):** Partial words sharing the same minimal DFA state form crisp positive correlation blocks (**Figure 3A**) and tight, nearly orthogonal islands in 2D PCA (**Figure 3B**; `minimal DFA, distinct prefixes` cosine = `0.89` vs. `between-state` = `-0.12`; **Figure 3D**). During free generation in that exact same PCA plane (**Figure 3C**), each word unfolds as a reproducible directed loop leaving from and returning to the shared word-boundary accept hub (`same-word trajectory cosine = 0.99 ± 0.01` vs. `different-word = 0.59 ± 0.21` in full $`H = 50`$ space). Linear DFA readout saturates at `1.00` within just **3 PCs** (or ~6 random units; **Figure 3E**).
- **Below the surface (PCs 4–50):** Distinct prefixes sharing the same minimal DFA state do *not* collapse completely to a single point—repeats of the exact same prefix align even more tightly (`prefix (trie), exact repeats` cosine = `0.99`; **Figure 3D**), and linear readout of the full unmerged **trie state** climbs above its `0.40` DFA-only oracle to **`0.64`** at full $`H = 50`$ (**Figure 3E**).

![Prefix correlation matrix, surface minimal-DFA geometry, closed-loop trajectories, cosine alignment, and condensed decoding on the 7-word diagnostic lexicon](paper/figures/demo/fig03_pca_and_decoding_c3_v6.jpg)

**Figure 3.** Prefix correlation geometry, surface minimal-DFA clustering, closed-loop word trajectories, and deeper trie readouts on the seven-word diagnostic lexicon (`ate, cat, hat, plate, plum, slate, slum`; $`H = 50`$, seed 1). **A:** Pairwise Pearson correlation matrix of averaged hidden states across all 23 unique partial words (tick color = minimal DFA state), showing crisp blocks aligned with minimal DFA states across words, lengths, and endings. **B:** 2D PCA of all 23 averaged prefix states (PC1: 34.1%, PC2: 29.7%) annotated by prefix and colored by minimal DFA state. **C:** 160-step closed-loop rollout in the exact same PCA plane (arrows colored by word; dotted grey = word-end returns; dark teal = completed-word accept hub), with inset comparing full-space trajectory cosine similarity for same (`0.99 ± 0.01`) versus different (`0.59 ± 0.21`) words. **D:** Single-timestep pairwise cosine similarity comparing exact **prefix (trie)** repeats (`0.99` within vs. `-0.01` between) against distinct prefixes sharing the same **minimal DFA state** (`0.89` within vs. `-0.12` between). **E:** Chance-corrected linear decoding of minimal DFA state (blue) versus prefix / trie state (indigo) from top-$`k`$ PCs (solid) and random subsets of $`k`$ units (dashed ± s.d., 15 draws; `★` = full $`H = 50`$; dotted line = DFA-only oracle for trie, `0.40`). Minimal DFA saturates in 3 PCs, whereas trie state climbs above the DFA oracle to `0.64`.

This initial phenomenon poses two sharp questions: **(1)** As vocabularies grow, does learning difficulty and neural dimensionality scale with **minimal DFA size** or **trie size**? And **(2)** is the below-the-surface trie readout in **Figure 3E** an actively maintained representation, or simply a passive fading echo that collapses toward the minimal DFA when hidden capacity shrinks?

---

### 3.2 Observational scaling across 50 mixed-length English vocabularies

**Vocabulary:** *50 random mixed-length English vocabularies (1–25 words of lengths 3–6 from an 80-word bank; DFA 4–49, Trie 3–96; $`H = 100`$, seed 1).*

Across all 50 vocabularies, learning time, population dimensionality, unit decorrelation, and orthogonal state packing scale smoothly with automaton complexity (**Figure 4**):
- **Learning speed (Figure 4A–C):** Training steps to reach ≤ 3% word error scale strongly with minimal DFA size ($`\log_{10}\text{iterations}`$ vs. DFA states: $`R^2 = 0.95`$, rising from `100` steps to `12,600` steps).
- **Dimensionality expansion via unit decorrelation (Figure 4D–E, G):** Larger vocabularies flatten the closed-loop PCA variance spectrum (from 2–4 active PCs to 15–20 PCs) as individual hidden units break out of synchronous bands into independent time courses, driving mean absolute unit correlation $`\langle\lvert r\rvert\rangle`$ smoothly down from `0.63` to `0.18` across all 50 vocabularies (linear fit $`R^2 = 0.80`$; **Figure 4E, G**).
- **Near-orthogonal state packing (Figure 4F):** Distinct prefixes sharing the same **minimal DFA state** stay tightly aligned (`within-DFA` cosine ≈ `0.65–0.88`, linear $`R^2 = 0.36`$), while cosine *between* distinct DFA states rises smoothly from negative values (≈ `−0.40`) toward zero (≈ `+0.03`, linear $`R^2 = 0.53`$; $`\Delta\cos`$ linear $`R^2 = 0.59`$)—packing states into roughly perpendicular directions, mirroring orthogonalized state machines in hippocampus (Sun et al., 2025).

![Scaling of acquisition curves, dimensionality, activation rasters, minimal-DFA cosine geometry, and unit decorrelation across 50 mixed vocabularies](paper/figures/compare/fig_mixed_scaling_and_geom_v9.jpg)

**Figure 4.** Observational scaling across 50 mixed-length English vocabularies ($`H = 100`$, seed 1, vanilla SGD). **A:** $`\log_{10}`$ training steps to ≤ 3% word error vs. minimal DFA size ($`R^2 = 0.95`$). **B–C:** Validation cross-entropy and word-error learning curves colored by DFA size. **D:** Closed-loop PC variance spectra. **E:** Representative 100-step hidden-unit activity rasters from DFA 4 to DFA 49 showing progressive unit decorrelation. **F:** Minimal-DFA population cosine geometry with linear fits ($`R^2`$ inset): within-DFA cosine across distinct prefixes (left, $`R^2 = 0.36`$), between-DFA cosine shifting toward near-orthogonality (center, $`R^2 = 0.53`$), and $`\Delta\cos`$ (right, $`R^2 = 0.59`$). **G:** Mean absolute unit correlation $`\langle\lvert r\rvert\rangle`$ across all 50 vocabularies vs. DFA size (linear fit, $`R^2 = 0.80`$).

**The scaling confound:** Because these 50 vocabularies were sampled randomly, **minimal DFA size and trie size are tightly correlated ($`r = 0.95`$)**. Partial correlation on $`\log_{10}`$ acquisition steps isolates minimal DFA size ($`\text{partial } r = +0.50, p = 2.0 \times 10^{-4}`$) alongside a smaller positive trie trend ($`\text{partial } r = +0.21, p = 0.14`$)—calling for a direct controlled test separating the two.

---

### 3.3 Controlled real-English cross: Dimensionality tracks Minimal DFA, while learning speed tracks both

**Vocabulary:** *Controlled 5-vocabulary real-English cross (`dfa_vs_trie_cross_sgd_ns`; all 5-letter everyday words, identical vanilla SGD hyperparameters, 5 independent-corpus seeds each at $`H = 100`$ and $`H = 32`$, with training snapshots):*
- *Horizontal arm — **Vary Minimal DFA 1× → 2× → 4× at fixed Trie = 60** (exact same $`N = 12`$ words, length 5, entropy 0.717 bits/char):* `dfa13_trie60` (DFA 13: 3 rhyming families × 4), `dfa25_trie60` (DFA 25: 6 pairs; shared center), `dfa49_trie60` (DFA 49: 12 unmerged words).
- *Vertical arm — **Vary Trie 1× → 2× → 4× at fixed Minimal DFA = 25** (matched alphabet 19–20):* `dfa25_trie30` (Trie 30: 6 unmerged words), `dfa25_trie60` (Trie 60: 12 words; shared center), `dfa25_trie120` (Trie 120: 27 rhyming words across 5 families).

Disentangling DFA size from trie size produces a striking **double dissociation** (**Figure 5**; full $`H = 32`$ curves in **Supplementary Figure S1**, with 5/5 seeds reaching ≤ 3% word error on every vocabulary at both hidden sizes):

1. **Network dimensionality and unit decorrelation track *minimal DFA size*—staying nearly invariant across a 4× jump in trie size.**
   - Holding **minimal DFA fixed at 25** while quadrupling **trie size from 30 to 120** (from 6 words to 27 words) leaves the cumulative PCA variance spectra tightly clustered (**Figure 5C**, bottom). At $`H = 32`$ (**Supplementary Figure S1**), all three spectra superimpose identically and effective dimension stays completely flat or slightly declines ($`\mathrm{PR} = 6.6 \to 5.5 \to 5.3`$; $`d_{90} = 8.2 \to 7.2 \to 7.6`$; $`\langle\lvert r\rvert\rangle = 0.29 \to 0.33 \to 0.32`$). Even at $`H = 100`$, a 4× jump in trie shifts $`\mathrm{PR}`$ only modestly (`7.0 → 6.4 → 8.3`; $`d_{90} = 8.0 \to 8.0 \to 10.6`$; $`\langle\lvert r\rvert\rangle = 0.28 \to 0.28 \to 0.24`$).
   - Holding **trie fixed at 60** (exact same word count, length, and per-character entropy) while quadrupling **minimal DFA from 13 to 49** causes the PCA variance curves to fan out widely (**Figure 5C**, top): effective dimension roughly **doubles** ($`\mathrm{PR} = 5.9 \to 6.4 \to 9.8`$ and $`d_{90} = 7.8 \to 8.0 \to 15.2`$ at $`H = 100`$; $`\mathrm{PR} = 4.6 \to 5.5 \to 9.0`$ and $`d_{90} = 6.4 \to 7.2 \to 12.4`$ at $`H = 32`$), while unit correlation drops sharply ($`\langle\lvert r\rvert\rangle = 0.28 \to 0.22`$ at $`H = 100`$; `0.34 → 0.24` at $`H = 32`$).
   - Tracking $`\mathrm{PR}`$ over training snapshots (**Figure 5B**) reveals a clean two-phase trajectory: every network first compresses smoothly from random initialization down to ~3–4 dimensions, then expands to the exact dimensionality required by its **minimal DFA**.

2. **Learning speed slows sharply with *both* minimal DFA size and trie / word count.**
   - At $`H = 100`$, quadrupling minimal DFA at fixed trie slows acquisition **2.2×** (`1,840 → 2,370 → 4,010` steps; **Figure 5A**, top), and quadrupling trie / word count at fixed minimal DFA slows acquisition **3.9×** (`1,790 → 2,370 → 6,970` steps; **Figure 5A**, bottom). The exact same pattern holds at $`H = 32`$ (**2.8×** with DFA: `1,610 → 2,450 → 4,560`; **2.4×** with trie: `2,280 → 2,450 → 5,560`; **Supplementary Figure S1**).
   - Mechanistically, larger minimal DFAs slow learning because the network must carve out and orthogonalize more predictive states, whereas larger tries at fixed DFA slow learning because more distinct start letters (and 4.5× less frequent individual words) must be routed into those same 25 DFA states—requiring longer training without recruiting additional neural dimensions.

3. **Surface vs. below-the-surface readouts (Figure 5D):** Minimal DFA hits `1.00` within **3–5 PCs** for all five vocabularies at both $`H = 100`$ and $`H = 32`$. By contrast, trie readout stays well below 1.0 in the top PCs, reaching `0.68` (`dfa13_trie60`) and `0.84–0.85` (`dfa25_trie60`, `dfa25_trie120`) at full $`H = 100`$ and dropping to **`0.54`** and **`0.75–0.77`** at full $`H = 32`$ (**Supplementary Figure S1**).

![Controlled real-English cross at H=100 showing learning curves, dimensionality over training, PCA spectrum, and surface vs deeper PCs](paper/figures/compare/fig_dfa_vs_trie_cross_h100.jpg)

**Figure 5.** Controlled 5-vocabulary real-English cross separating minimal DFA size from trie size ($`H = 100`$, mean ± s.e.m. across 5 vanilla SGD seeds; identical training hyperparameters). **Top row:** Varying minimal DFA `13 → 25 → 49` at fixed Trie = 60 ($`N = 12`$ five-letter words, fixed entropy/char). **Bottom row:** Varying trie `30 → 60 → 120` at fixed minimal DFA = 25 (matched alphabet 19–20). **A:** Free-generation word-accuracy learning curves (dashed line = 97% criterion). **B:** Effective dimensionality ($`\mathrm{PR}`$) across training snapshots. **C:** Final cumulative PCA variance spectra (dashed line = 90%; legend gives mean $`\mathrm{PR}`$ and unit correlation $`\langle\lvert r\rvert\rangle`$). Curves fan out sharply with DFA size (top) while remaining tightly clustered across a 4× jump in trie size (bottom). **D:** Surface vs. deeper linear decoding of minimal DFA (solid) and trie state (dashed) across top-$`k`$ PCs.

---

### 3.4 Capacity-driven forgetting and trajectory-based word readout

**Vocabulary:** *Pure hidden-size sweep ($`H \in \{8, 12, 16, 24, 32, 48, 64, 96, 128\}`$, 6 independent-corpus vanilla SGD seeds each, $`\eta = 0.01`$, no dropout, fixed 16,000 steps) on the central mixed real-English vocabulary from Figure 5 (`dfa25_trie60`: 12 five-letter words, `DFA = 25`, `Trie = 60`).*

If dimensionality tracks only the minimal DFA (**Figure 5**), why can linear probes still read out past letters, full prefixes, and word identities on short words? Holding the vocabulary fixed (`DFA = 25`, `Trie = 60`) and sweeping only hidden capacity $`H`$ isolates how spare dimensions govern both forgetting and lexical readout (**Figure 6**):

- **Tight capacity overshoots, then collapses down to, the exact minimal-DFA oracles (Figure 6A vs. 6B):** To separate genuine memory of past letters from information already implied by the minimal DFA state, we computed exact linear-probe **DFA oracles** (dashed horizontal lines) on one-hot minimal DFA states across all four consecutive lookbacks (`1 back`: `0.58`, `2 back`: `0.42`, `3 back`: `0.30`, `4 back`: `0.22`). At tight capacity ($`H = 12`$, **Figure 6A**), all four lookbacks peak sharply during acquisition (`0.89`, `0.81`, `0.63`, `0.48`) and then **decay straight down toward their DFA oracle floors** (`0.66`, `0.48`, `0.34`, `0.24`), while `trie state` (pink, `0.58`) peels cleanly away from `DFA state` (`1.00`) even as word accuracy reaches `99%`. At ample capacity ($`H = 128`$, **Figure 6B**), all four lookbacks remain permanently above their DFA oracles (`0.98`, `0.91`, `0.79`, `0.66`) via fading echoes in spare dimensions.
- **Post-peak decay drops sharply once capacity exceeds minimal DFA size (Figure 6C):** Across $`H = 8\text{–}128`$, post-peak decay (`peak − final`) stays large (`0.20–0.35`) across all four consecutive lookbacks (`1`, `2`, `3`, `4` letters back) whenever $`H < 25`$, peaking at `H = 12–16` (`1 back: 0.24`, `2 back: 0.33`, `3 back: 0.35`, `4 back: 0.30`), and drops steadily once $`H`$ crosses `DFA = 25` (`1 back → 0.00`, `2 back → 0.03`, `3 back → 0.11`, `4 back → 0.13` at $`H = 128`$).
- **Words live as state-space trajectories, not single-step word clusters (Figure 6D):** Across the same $`H`$ sweep on `DFA 25`, decoding word identity from the **full 5-step trajectory** ($`[h_1, \dots, h_5]`$, solid black) stays at `0.93–1.00` at every capacity (`H = 8–128`). By contrast, a **single-step direct linear word decoder** ($`h_t \to w`$, solid blue) strictly lags a **trie-induced word decoder** ($`\sum_p P(w\mid p)\,P_{\text{net}}(p\mid h_t)`$, dashed pink) at every $`H`$ (`0.36` vs. `0.59` at $`H = 8`$, falling below the single-step DFA-induced baseline of `0.43`, and `0.83` vs. `0.88` at $`H = 128`$).

**Short-word corollary:** Because knowing the exact prefix (trie state) deterministically specifies current character, start-aligned position, and (at word completion) whole-word identity, any vocabulary short enough to finish before that fading echo decays yields high linear readouts of derived lexical features when $`H \gg |\mathcal{Q}_{\min}|`$—without needing dedicated word slots.

![2x2 Figure 6 showing pure H-sweep on DFA 25 mixed English vocab: A-B learning trajectories with 1-4 back and DFA oracles, C post-peak decay vs H, and D word-identity decoding via full trajectory vs single step](paper/figures/compare/fig06_capacity_forgetting_and_word_readout.jpg)

**Figure 6.** Pure hidden-size capacity sweep ($`H = 8\text{–}128`$) on the central mixed real-English vocabulary (`dfa25_trie60`: 12 five-letter words, `DFA = 25`, `Trie = 60`; vanilla SGD, 6 independent-corpus seeds per $`H`$, mean ± s.e.m.). **A–B:** Decoding of minimal DFA (red), trie state (pink), `1`, `2`, `3`, and `4` letters back (light green to blue), matching-color **DFA oracle** baselines (horizontal dashed lines: `0.58`, `0.42`, `0.30`, `0.22`), free-generation word accuracy (dashed black), and inverted validation cross-entropy (dotted orange, right axis) over training at tight ($`H = 12`$, **A**) versus ample ($`H = 128`$, **B**) capacity. **C:** Post-peak decay (`peak − final`) for the same four lookbacks (`1`, `2`, `3`, `4` letters back) across $`H = 8\text{–}128`$ (vertical dotted line = `DFA = 25`). **D:** Word-identity decoding comparing full 5-step trajectory readout ($`[h_1, \dots, h_5]`$, black) against single-step trie-induced (dashed pink), direct (solid blue), and DFA-induced (dotted red) readouts.

---

### 3.5 Square 100×100 linear 2D `(DFA size × H)` capacity phase diagram

**Vocabulary:** *100 artificial prefix-free mixed-length vocabularies (lengths 4–6 over a 20-letter alphabet; 4 distinct vocabularies per minimal DFA size `4, 8, ..., 100`, 25 linear rows) × 25 linear hidden capacities (`H = 4, 8, ..., 100`, step 4) = 2,500 vanilla SGD runs (fixed 25,000 steps).*

To test how these capacity transitions scale across an order of magnitude—from tiny 4-state automata all the way to 100-state automata on a true square 1:1 linear plane without arbitrary cutoffs—we plotted six behavioral and representational readouts against the **45° `H = DFA` diagonal** (**Figure 7**):

1. **Solvability wedge & learning-speed gradient (Figure 7A — Iterations to solve, $`\le 3\%`$ word error):** Free generation fails along a crisp grey `unsolved` wedge at the upper-left ($`H \lesssim 0.2\,|\mathcal{Q}_{\min}|`$, rising from `H = 4` to `H ≈ 20` at `DFA = 100`), confirming that minimal solvability capacity is ~5× smaller than minimal DFA size ($`H_{\text{solve}} \ll |\mathcal{Q}_{\min}|`$). Across the entire solvable plane, training iterations climb smoothly with minimal DFA size (`~500` to `~20,000` steps) while accelerating as $`H`$ moves away from the bottleneck.
2. **Active-forgetting wedge & effective dimensionality (Figure 7B–C):** Post-peak `1-back` memory decay (`peak − final`; **Figure 7B**) forms a sharp glowing triangular wedge filling the solved region above the diagonal ($`H_{\text{solve}} < H < |\mathcal{Q}_{\min}|`$) and drops cleanly to pitch black (`0.00`) across the **45° `H = DFA` diagonal**. Simultaneously, effective dimensionality (`PR`; **Figure 7C**) is bottlenecked by $`H`$ on the left and flattens horizontally across **`H = DFA`**, scaling vertically with minimal DFA size (`PR ≈ 2 → 22`) independently of spare hidden units.
3. **Selective cross-boundary erasure: `Same-word` vs. `Prev-word 1-back` (Figure 7D–E):** Comparing raw `1-back` decoding on **same-word** letters (**Figure 7D**) directly alongside **previous-word** letters (**Figure 7E**) on the exact same `0–1` scale exposes a stark selective-forgetting dissociation: same-word `1-back` stays locked near `0.95–1.00` across the entire solvable plane (even deep inside the tight-capacity wedge $`H < |\mathcal{Q}_{\min}|`$), whereas previous-word `1-back` is completely erased (`~0.00`) throughout that exact same tight-capacity wedge before jumping sharply to `0.95–1.00` across `H = DFA`.
4. **Trie state decoding (Figure 7F):** Raw trie-state decoding drops sharply at tight bottlenecks and saturates at `1.00` across `H = DFA`.

![Square 100x100 linear 2D capacity phase diagram across minimal DFA size 4 to 100 and hidden size H 4 to 100](paper/figures/compare/fig_dfa_h_capacity_phase.jpg)

**Figure 7.** Square 100×100 linear 2D capacity phase diagram across 100 artificial prefix-free mixed-length vocabularies (4 distinct vocabularies per minimal DFA size `4–100`, step 4; 25 linear rows) and 25 linear hidden sizes (`H = 4–100`, step 4; 2,500 vanilla SGD runs, 25,000 steps; dashed line = 45° `H = DFA` identity). **A:** $`\log_{10}`$ training iterations to solve ($`\le 3\%`$ word error; grey = unsolved within 25,000 steps), exposing both the upper-left unsolvable wedge ($`H \lesssim 0.2\,\text{DFA}`$) and the smooth learning-speed gradient. **B:** Post-peak `1-back` memory decay (`peak − final`), forming a bright active-forgetting wedge between the solvability cliff and `H = DFA`. **C:** Effective dimensionality (participation ratio `PR`), bottlenecked by $`H`$ on the left and flattening horizontally in $`H`$ across `H = DFA` to scale vertically with minimal DFA size (`PR ≈ 2 → 22`). **D–E:** Raw chance-corrected `1-back` decoding (`0–1`) split into **same-word** (**D**, preserved near `1.0` across the entire solvable plane) versus **previous-word** (**E**, selectively erased to `~0.0` throughout the tight-capacity wedge $`H < \text{DFA}`$). **F:** Raw trie-state decoding (chance-corrected, `0–1`).

---

## 4. General Discussion

### 4.1 Active minimal DFA plus passive fading echoes: A unified recurrent theory of statistical learning

Classic theories of statistical learning oppose **forward predictability** (Saffran et al., 1996; Aslin et al., 1998) against **stored lexical chunks and cohorts** (Perruchet & Vinter, 1998; Goldwater et al., 2009; Frank et al., 2010; French et al., 2011; Marslen-Wilson, 1987). Our results resolve this tension not by claiming that RNNs store a permanently lossless prefix tree, but through a cleaner mechanistic distinction between **active predictive state** and **passive fading memory**:

1. **What the network actively builds and allocates dimensions to is the minimal DFA.** At the high-variance surface, hidden activity organizes around minimal-DFA equivalence classes and a shared word-boundary hub (**Figures 2–3**). Crucially, our controlled real-English cross (**Figure 5, Supplementary Figure S1**) proves that **neural dimensionality ($`\mathrm{PR}`$, $`d_{90}`$), unit decorrelation, and orthogonal state packing scale primarily with minimal DFA size**—remaining nearly invariant across a 4× jump in trie size (`30 → 120`, 6 to 27 words) when minimal DFA size is held constant at 25.
2. **What lives below the surface is a capacity-limited fading echo governed by $`H`$ relative to $`|\mathcal{Q}_{\min}|`$.** Under tight capacity ($`H < |\mathcal{Q}_{\min}|`$), past-letter decoding (`1–4` back) overshoots early in acquisition and then decays straight down onto exact minimal-DFA oracles (**Figure 6A–C**). Across the full square 100×100 `(DFA × H)` phase diagram (**Figure 7**), this creates three clean regimes: an unsolvable bottleneck wedge ($`H \lesssim 0.2\,|\mathcal{Q}_{\min}|`$), an active-forgetting wedge ($`H_{\text{solve}} < H < |\mathcal{Q}_{\min}|`$) with complete cross-boundary amnesia, and an ample-capacity echo regime across the **`H = DFA` diagonal** where effective dimensionality flattens in $`H`$ and scales solely with minimal DFA size.
3. **Words live as trajectories, not single-step lexical clusters.** Direct single-step linear word decoding strictly lags trie-induced word decoding at every hidden size—and drops below the DFA-induced floor at $`H = 8`$—whereas decoding the full 5-step trajectory reaches `0.93–1.00` (**Figure 6D**).

### 4.2 Biological recurrence, orthogonalized state machines, and classic sequence theory

Recent in vivo calcium imaging in mouse hippocampus showed that sequence learning drives neural populations to decorrelate into an **orthogonalized state machine** whose states point in nearly perpendicular directions (Sun et al., 2025). Our next-character RNNs exhibit a strikingly similar geometric reorganization—unit decorrelation ($`\langle\lvert r\rvert\rangle`$: 0.63 → 0.18), dimensionality expansion, and near-zero between-state cosine—and our controlled cross (**Figure 5**) demonstrates specifically that **minimal predictive state count (DFA), not raw trajectory or lexical count (trie), drives this expansion**. Unlike sparse hippocampal "state cells," dense $`\tanh`$ RNNs achieve near-orthogonal population states via distributed mixed selectivity, highlighting an open question about how Hebbian versus error-driven learning rules shape sparse versus distributed state machines across hippocampus and neocortex.

More broadly, our work connects classic SRN studies of finite-state learning and boundary error spikes (Cleeremans et al., 1989; Elman, 1990) and predictive-state theory (Crutchfield & Young, 1989; Littman et al., 2001; Liu et al., 2023; Shai et al., 2024) directly to unsupervised word segmentation and neural population geometry.

### 4.3 Four testable predictions for human behavior and brain recordings

1. **Learning difficulty should depend on both minimal DFA size and lexical branching, whereas neural dimensionality should track minimal DFA size alone:** When word count, length, and trie size are matched (as in `dfa13_trie60` vs. `dfa49_trie60`, **Figure 5**), larger minimal DFAs should yield slower learning *and* measurably higher neural population dimensionality / unit decorrelation in auditory cortex and hippocampus (extending Sun et al., 2025). Conversely, adding rhyming words that share existing endings (increasing trie size at fixed DFA) should slow acquisition without expanding neural dimensionality.
2. **Surface minimal-DFA clustering versus deeper fading prefix echoes in neural recordings:** In MEG, ECoG, or large-scale neural recordings during exposure to overlapping artificial languages (Schapiro et al., 2013, 2017; Batterink & Paller, 2017; Henin et al., 2021; Heilbron et al., 2022; Gwilliams et al., 2022), low-dimensional surface activity should cluster by **minimal DFA state**, while full-population decoders on **short words** should still recover unmerged prefixes up to the trie ceiling (**Figure 3**).
3. **Pruning of irrelevant history over training:** Neural decoding of task-irrelevant past sounds should peak early in exposure and decline as statistical predictability improves, with stronger compression toward minimal predictive states under tighter memory load (**Figures 6–7**).
4. **Two-sided oracle benchmarking:** Comparing neural decoding jointly against the **DFA-state oracle** (minimal predictive floor) and the **trie oracle** (causal prefix ceiling) cleanly separates features inherited for free from minimal prediction from features relying on fading prefix memory.

### 4.4 Limitations and next steps

Several simplifications bound our conclusions. First, our streams use discrete one-hot letters and uniform word frequencies without acoustic noise, coarticulation, or Zipfian skew; extending this framework to noisy continuous inputs naturally generalizes minimal DFAs to continuous belief-state ($`\varepsilon`$-machine) manifolds. Second, benchmarking these RNNs head-to-head against PARSER, TRACX, and Bayesian segmentation models on classic infant and adult behavioral paradigms (Saffran et al., 1996; Aslin et al., 1998; Frank et al., 2010) remains an important next step. Third, single-layer vanilla RNNs trained with backpropagation omit biological constraints such as Dale's law and local plasticity rules; testing E/I-constrained circuits, gated RNNs, and Transformers will clarify how architectural memory mechanisms shift the decay horizon of irrelevant prefix echoes. Exploratory weight and circuit-motif scaling analyses appear in **Supplementary Section S2**.

---

## References

Aslin, R. N., Saffran, J. R., & Newport, E. L. (1998). Computation of conditional probability statistics by 8-month-old infants. *Psychological Science*, 9(4), 321–324.

Barak, O. (2017). Recurrent neural networks as versatile tools of neuroscience research. *Current Opinion in Neurobiology*, 46, 1–6.

Batterink, L. J., & Paller, K. A. (2017). Online neural monitoring of statistical learning. *Cortex*, 90, 31–45.

Batterink, L. J., Paller, K. A., & Reber, P. J. (2019). Understanding the neural bases of implicit and statistical learning. *Topics in Cognitive Science*, 11(3), 482–503.

Brunel, N. (2016). Is cortical connectivity optimized for storing information? *Nature Neuroscience*, 19(5), 749–755.

Buonomano, D. V., & Maass, W. (2009). State-dependent computations: Spatiotemporal processing in cortical networks. *Nature Reviews Neuroscience*, 10(2), 113–125.

Clark, A. (2013). Whatever next? Predictive brains, situated agents, and the future of cognitive science. *Behavioral and Brain Sciences*, 36(3), 181–204.

Cleeremans, A., Servan-Schreiber, D., & McClelland, J. L. (1989). Finite state automata and simple recurrent networks. *Neural Computation*, 1(3), 372–381.

Crutchfield, J. P., & Young, K. (1989). Inferring statistical complexity. *Physical Review Letters*, 63(2), 105–108.

Elman, J. L. (1990). Finding structure in time. *Cognitive Science*, 14(2), 179–211.

Frank, M. C., Goldwater, S., Griffiths, T. L., & Tenenbaum, J. B. (2010). Modeling human performance in statistical word segmentation. *Cognition*, 117(2), 107–125.

French, R. M., Addyman, C., & Mareschal, D. (2011). TRACX: A recognition-based connectionist framework for sequence segmentation and chunk extraction. *Psychological Review*, 118(4), 614–636.

Friston, K. (2005). A theory of cortical responses. *Philosophical Transactions of the Royal Society B*, 360(1456), 815–836.

Goldwater, S., Griffiths, T. L., & Johnson, M. (2009). A Bayesian framework for word segmentation: Exploring the effects of context. *Cognition*, 112(1), 21–54.

Gwilliams, L., King, J.-R., Marantz, A., & Poeppel, D. (2022). Neural dynamics of phoneme sequences reveal position-invariant code for content and order. *Nature Communications*, 13, 6606.

Heilbron, M., Armeni, K., Schoffelen, J.-M., Hagoort, P., & de Lange, F. P. (2022). A hierarchy of linguistic predictions during natural language comprehension. *Proceedings of the National Academy of Sciences*, 119(32), e2201968119.

Henin, S., Turk-Browne, N. B., Friedman, D., Liu, A., Dugan, P., Flinker, A., Doyle, W., Devinsky, O., & Melloni, L. (2021). Learning hierarchical sequence representations across human cortex and hippocampus. *Science Advances*, 7(8), eabc4530.

Littman, M. L., Sutton, R. S., & Singh, S. (2001). Predictive representations of state. *Advances in Neural Information Processing Systems*, 14.

Liu, B., Ash, J. T., Goel, S., Krishnamurthy, A., & Zhang, C. (2023). Transformers learn shortcuts to automata. *International Conference on Learning Representations (ICLR)*.

Mante, V., Sussillo, D., Shenoy, K. V., & Newsome, W. T. (2013). Context-dependent computation by recurrent dynamics in prefrontal cortex. *Nature*, 503(7474), 78–84.

Marr, D. (1982). *Vision: A computational investigation into the human representation and processing of visual information*. W. H. Freeman.

Marslen-Wilson, W. D. (1987). Functional parallelism in spoken word-recognition. *Cognition*, 25(1–2), 71–102.

Pelucchi, B., Hay, J. F., & Saffran, J. R. (2009). Statistical learning in a natural language by 8-month-old infants. *Child Development*, 80(3), 674–685.

Perin, R., Berger, T. K., & Markram, H. (2011). A synaptic organizing principle for cortical neuronal groups. *Proceedings of the National Academy of Sciences*, 108(13), 5419–5424.

Perruchet, P., & Vinter, A. (1998). PARSER: A model for word segmentation. *Journal of Memory and Language*, 39(2), 246–263.

Rao, R. P., & Ballard, D. H. (1999). Predictive coding in the visual cortex: A functional interpretation of some extra-classical receptive-field effects. *Nature Neuroscience*, 2(1), 79–87.

Reimann, M. W., Nolte, M., Scolamiero, M., Turner, K., Perin, R., Chindemi, G., Dłotko, P., Levi, R., Hess, K., & Markram, H. (2017). Cliques of neurons bound into cavities provide a missing link between structure and function. *Frontiers in Computational Neuroscience*, 11, 48.

Saffran, J. R., Aslin, R. N., & Newport, E. L. (1996). Statistical learning by 8-month-old infants. *Science*, 274(5294), 1926–1928.

Schapiro, A. C., Rogers, T. T., Cordova, N. I., Turk-Browne, N. B., & Botvinick, M. M. (2013). Neural representations of events arise from temporal community structure. *Nature Neuroscience*, 16(4), 486–492.

Schapiro, A. C., Turk-Browne, N. B., Botvinick, M. M., & Norman, K. A. (2017). Complementary learning systems within the hippocampus: A neural network modelling approach to reconciling episodic memory with statistical learning. *Philosophical Transactions of the Royal Society B*, 372(1711), 20160049.

Shai, A. S., Marzen, S. E., Teixeira, L., Oldenziel, A. G., & Riechers, P. M. (2024). Transformers represent belief state geometry in their residual stream. *Advances in Neural Information Processing Systems*, 37.

Song, S., Sjöström, P. J., Reigl, M., Nelson, S., & Chklovskii, D. B. (2005). Highly nonrandom features of synaptic connectivity in local cortical circuits. *PLOS Biology*, 3(3), e68.

Sun, W., Winnubst, J., Natrajan, M., Lai, C., Kajikawa, K., Bast, A., Michaelos, M., Gattoni, R., Stringer, C., Flickinger, D., Fitzgerald, J. E., & Spruston, N. (2025). Learning produces an orthogonalized state machine in the hippocampus. *Nature*, 640(8057), 165–175.

Sussillo, D., & Barak, O. (2013). Opening the black box: Low-dimensional dynamics in high-dimensional recurrent neural networks. *Neural Computation*, 25(3), 626–649.

Thiessen, E. D., Kronstein, A. T., & Hufnagle, D. G. (2013). The extraction and integration framework: A two-process account of statistical learning. *Psychological Bulletin*, 139(4), 792–814.

Toro, J. M., & Trobalón, J. B. (2005). Statistical computations over a speech stream in a rodent. *Perception & Psychophysics*, 67(5), 867–875.

Vyas, S., Golub, M. D., Sussillo, D., & Shenoy, K. V. (2020). Computation through neural population dynamics. *Annual Review of Neuroscience*, 43, 249–275.

---

## Supplementary Material

### S1. Controlled DFA-vs-Trie cross at tight capacity ($`H = 32`$)

![Controlled real-English cross at H=32 showing identical dimensionality invariance to Trie and stronger Trie compression](paper/figures/compare/fig_dfa_vs_trie_cross_h32.jpg)

**Supplementary Figure S1.** Full learning curves, dimensionality trajectories, PCA variance spectra, and surface-vs-deeper PC readouts for the controlled 5-vocabulary real-English cross at tighter capacity ($`H = 32`$, 5 vanilla SGD seeds). Dimensionality remains completely invariant across a 4× jump in trie size (`PR = 6.6 → 5.5 → 5.3`, bottom panel C) while doubling across minimal DFA size (`PR = 4.6 → 5.5 → 9.0`, top panel C), and full-state trie readout drops to `0.54` (`dfa13_trie60`) and `0.75` (`dfa25_trie120`) while minimal DFA stays at `1.00`.

---

### S2. Exploratory synaptic weight and recurrent digraph-motif analyses

#### Methods

To explore how learned connectivity co-varies with lexical complexity across the 50 mixed vocabularies ($`H = 100`$, seed 1, vanilla SGD), we measured Frobenius norms ($`\lVert W_{xh}\rVert_F`$, $`\lVert W_{hh}\rVert_F`$, $`\lVert W_{\text{out}}\rVert_F`$), the input-to-recurrent ratio ($`\lVert W_{xh}\rVert_F / \lVert W_{hh}\rVert_F`$), per-unit mean input-drive fraction,

```math
\text{input-drive fraction}_i = \frac{\overline{\lvert W_{xh}\rvert}_i}{\overline{\lvert W_{xh}\rvert}_i + \overline{\lvert W_{hh}\rvert}_i}
```

averaged across hidden units $`i`$, and $`W_{xh}`$ **top-1 letter mass** (the mean across units of $`\max_j \lvert W_{xh,ij}\rvert / \sum_{j'} \lvert W_{xh,ij'}\rvert`$). Recurrent digraph metrics were computed on off-diagonal $`\lvert W_{hh}\rvert`$ under two thresholds: (i) a **mean threshold** ($`\lvert W_{hh,ij}\rvert \ge \mathrm{mean}(\lvert W_{hh}\rvert)`$) for edge density and undirected mean shortest path length, and (ii) a **density-matched quantile threshold** (top 25% strongest edges, $`q = 0.75`$) for asymmetric versus mutual dyads and feedforward ($`i \to j \to k, i \to k`$) versus cyclic ($`i \to j \to k \to i`$) 3-node motifs. Complexity trends were fitted with linear or sigmoid curves by $`R^2`$.

#### Observations

Relative to random initialization, trained weight matrices display **letter-columnar structure** in $`W_{xh}`$ and **locally clumped blocks** in $`W_{hh}`$ (**Supplementary Figure S2A**). Across all 50 lexicons, signed weight densities broaden smoothly with minimal DFA size in both $`W_{xh}`$ and $`W_{hh}`$ (**Supplementary Figure S2B**).

![Clustered weight matrices and signed weight distributions across DFA size](paper/figures/main/fig_weight_matrices_labeled.jpg)

**Supplementary Figure S2.** Input ($`W_{xh}`$) and recurrent ($`W_{hh}`$) weight matrices and signed weight densities across minimal DFA size ($`H = 100`$, seed 1, vanilla SGD). **A:** Hierarchically clustered $`W_{xh}^T`$ (top) and $`W_{hh}`$ (bottom) at random initialization versus trained lexicons of DFA sizes 8 (3 words), 13 (5 words), and 30 (14 words). **B:** Signed weight density curves across all 50 mixed vocabularies colored by DFA size.

Across 12 quantitative synaptic and directed-graph metrics plotted against minimal DFA size (**Supplementary Figure S3**):

- **Synaptic norms and input–recurrent ratio (Supplementary Figure S3A)**: All three weight norms grow monotonically with minimal DFA size—$`\lVert W_{xh}\rVert_F`$ (`1.5 → 17.1`, $`R^2 = 0.95`$), $`\lVert W_{hh}\rVert_F`$ (`1.9 → 8.4`, $`R^2 = 0.94`$), and $`\lVert W_{\text{out}}\rVert_F`$ (`1.8 → 13.6`, $`R^2 = 0.97`$)—with input weights growing faster than recurrent weights so that $`\lVert W_{xh}\rVert_F / \lVert W_{hh}\rVert_F`$ rises from `0.8` to `2.1` ($`R^2 = 0.77`$).
- **Input drive, input-tuning breadth, and global graph sparsity (Supplementary Figure S3B)**: Mean per-unit input-drive fraction rises modestly (`0.81 → 0.86`, $`R^2 = 0.54`$), while $`W_{xh}`$ top-1 letter mass drops sharply (`0.50 → 0.14`, $`R^2 = 0.96`$) as units broaden across larger alphabets. Global edge density declines (`0.41 → 0.32`, $`R^2 = 0.77`$) while undirected mean shortest path length rises (`1.37 → 1.51`, $`R^2 = 0.79`$).
- **Recurrent dyad and triad motifs (Supplementary Figure S3C)**: Controlling for edge density ($`q = 0.75`$), recurrent connectivity shifts smoothly across DFA size in mutual (`0.22 → 0.27`, $`R^2 = 0.66`$) vs. asymmetric (`0.78 → 0.73`, $`R^2 = 0.66`$) dyads and feedforward (`0.032 → 0.034`, $`R^2 = 0.65`$) and 3-cycle (`0.044 → 0.064`, $`R^2 = 0.52`$) triads, offering an exploratory link to non-random cortical microcircuit motifs (Song et al., 2005; Perin, Berger, & Markram, 2011; Brunel, 2016; Reimann et al., 2017) subject to multi-seed controls.

![Quantitative scaling of weight norms, graph structure, dyad motifs, and triad motifs vs minimal DFA size](paper/figures/main/fig_weight_motifs_3x4.jpg)

**Supplementary Figure S3.** Exploratory scaling of synaptic norms, input drive, and recurrent digraph structure with minimal DFA size (50 mixed vocabularies, $`H = 100`$, seed 1, vanilla SGD; point color = number of words; black curves = monotonic fits with $`R^2`$ inset).

---
# Code

Unified repository for **statistical learning** experiments on synthetic word vocabularies.
The same corpora and analysis pipeline are run with:

- **RNN** — minimal character-level vanilla RNN (NumPy, Karpathy-style)
- **Transformer** — small causal character transformer (PyTorch)

Outputs are organized for side-by-side comparison:

```
experiments/<regime>/
  input.txt              # shared training corpus
  shared/                # trie + DFA (same for RNN and transformer)
  rnn/
    model.npz
    plots/
  transformer/
    model.pt
    plots/
```

## Quick start

```bash
pip install -r requirements.txt
python run_experiments.py --only ten_word_overlap_s --smoke
```

Remove `--smoke` for full training (15k steps, ~minutes per model).

## Run one model only

```bash
python run_experiments.py --only ten_word_overlap_s --models rnn
python run_experiments.py --only ten_word_overlap_s --models transformer
```

## Available regimes

Same word vocabularies as the original RNN repo (`task.py`):

| Folder | Words | Notes |
|--------|-------|-------|
| `ten_word_overlap` / `_s` | 10 × 3-letter | Primary demo |
| `ten_four_letter_overlap` / `_s` | 10 × 4-letter | Longer words |
| `six_word_overlap` / `_s` | 6 words | Smaller vocab |
| `twelve_word_overlap` / `_s` | 12 words | Mixed overlap |
| `sixteen_word_overlap` / `_s` | 16 words | Largest default |

`_s` variants insert spaces between words.

## Visualization

The RNN uses hidden-state geometry plots (`visualize.py --model-type rnn`).

The transformer uses **representation-specific** analysis: token embeddings, position
embeddings, block input, per-layer Q/K/V, attention weights, and block output (pre-`lm_head`)
are plotted separately — not as a single “hidden state.”

```bash
python visualize.py --exp ten_word_overlap_s --model-type rnn
python visualize.py --exp ten_word_overlap_s --model-type transformer
```

RNN-only plots (weight matrices, recurrent vector field) are skipped for the transformer.

## Repository layout

```
task.py              # Corpus generator (shared)
experiment.py        # Per-regime hyperparameters + directory layout
run_experiments.py   # Train + visualize both models
visualize.py         # Shared analysis (RNN plots + transformer adapter)
vocab_diagrams.py    # Trie + minimal DFA
readme_figures.py    # Numbered README figure names

rnn/
  min_char_rnn.py    # Vanilla RNN training
  rnn_dyn.py         # RNN dynamics helpers

transformer/
  model.py           # Minimal causal transformer
  train.py           # Character-level training
  adapter.py         # Extract Q/K/V, embeddings, attention for analysis
  viz_repr.py        # Representation-specific transformer plots
  data_char.py       # Char encoding / batching
```

## Code references

- Karpathy minimal char-RNN: https://gist.github.com/karpathy/d4dee566867f8291f086
- Source repos merged from [rnn](https://github.com/Raneem-mahajne/rnn) and [creating_transformer](https://github.com/Raneem-mahajne/creating_transformer) (`statistical_learning` branch).
