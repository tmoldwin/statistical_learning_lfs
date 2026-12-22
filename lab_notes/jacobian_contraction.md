# Local Jacobian Contraction & Emergent Boundary Reset

> **TL;DR:** A plain Elman RNN has no explicit reset gate (unlike a GRU or LSTM). Under tight capacity ($H < |\mathcal{Q}_{\min}|$), SGD invents a **state-dependent reset gate** out of $\tanh$ saturation: at the last letter of a word, hidden units saturate to $|h| \approx 0.97$, shrinking the local recurrent Jacobian $J_t = \mathrm{diag}(1 - \mathbf{h}_t^2)\,W_{hh}$ below the contraction threshold $\|J_t\|_2 < 1$ (down to $\approx 0.45$), while keeping within-word steps expansive ($\|J_t\|_2 \approx 2.9$).

---

## 1. The Puzzle

We train single-layer Elman RNNs with vanilla SGD to predict the next character in an unsegmented stream of words (`...catplumhat...`):

$$\mathbf{h}_t = \tanh(W_{xh}\mathbf{x}_t + W_{hh}\mathbf{h}_{t-1} + \mathbf{b}_h)$$

Empirically (Figure 5E–F, H), behavior splits sharply at the capacity boundary $H = |\mathcal{Q}_{\min}|$:

- **Ample capacity ($H > |\mathcal{Q}_{\min}|$):** Previous-word letters linger as passive fading echoes; post-peak decay is $\approx 0$.
- **Tight capacity ($H < |\mathcal{Q}_{\min}|$):** Previous-word letters are **actively erased** during training (post-peak 1-back decay rises to $0.67$), while current-word letters stay intact (decay only $0.16$).

An Elman RNN has no multiplicative forget or reset gate. How does it erase history *specifically* at word boundaries while preserving history *inside* words?

---

## 2. What the Local Jacobian $J_t$ Is (and What It's Made Of)

Suppose two streams arrive at step $t - 1$ with different past histories—say, Stream A just finished `cat` and Stream B just finished `plum`—producing two slightly different hidden states $\mathbf{h}_{t-1}^{(A)}$ and $\mathbf{h}_{t-1}^{(B)}$. Define their difference:

$$\boldsymbol{\delta}_{t-1} = \mathbf{h}_{t-1}^{(A)} - \mathbf{h}_{t-1}^{(B)}$$

Now feed the **exact same** next letter $\mathbf{x}_t$ into both streams. Because $W_{xh}\mathbf{x}_t + \mathbf{b}_h$ is identical for both streams, it cancels out when we compare $\mathbf{h}_t^{(A)}$ and $\mathbf{h}_t^{(B)}$. The only way the difference can survive into step $t$ is through $W_{hh}\mathbf{h}_{t-1}$.

Applying the chain rule (a first-order Taylor expansion around $\mathbf{h}_{t-1}$):

1. **Before $\tanh$ (linear recurrent step):** the pre-activation $\mathbf{z}_t = W_{xh}\mathbf{x}_t + W_{hh}\mathbf{h}_{t-1} + \mathbf{b}_h$ shifts by
   $$\Delta \mathbf{z}_t = W_{hh}\,\boldsymbol{\delta}_{t-1}.$$
2. **Through $\tanh$ (elementwise nonlinearity):** since $\frac{d}{dz}\tanh(z) = 1 - \tanh^2(z) = 1 - h^2$, each unit $i$ changes by
   $$\delta_{t,i} \approx (1 - h_{t,i}^2)\,\Delta z_{t,i}.$$

Combining both steps gives the **local Jacobian** $J_t \in \mathbb{R}^{H \times H}$:

$$\boldsymbol{\delta}_t \approx J_t\,\boldsymbol{\delta}_{t-1}, \qquad (J_t)_{ij} = \frac{\partial h_{t,i}}{\partial h_{t-1,j}} = (1 - h_{t,i}^2)\,(W_{hh})_{ij}, \qquad J_t = \mathrm{diag}(1 - \mathbf{h}_t^2)\,W_{hh}.$$

### Key takeaways about $J_t$
- **Two ingredients:** the fixed recurrent weight matrix $W_{hh}$, with each row $i$ scaled by unit $i$'s current $\tanh$ slope $(1 - h_{t,i}^2) \in [0, 1]$.
- **Computed separately at every letter $t$:** $W_{hh}$ never changes at test time, but $\mathbf{h}_t$ changes at every character step $t$, so $J_t$ is **state-dependent**.
- **Indirect role of the input:** $W_{xh}\mathbf{x}_t + \mathbf{b}_h$ drops out of $\partial \mathbf{h}_t / \partial \mathbf{h}_{t-1}$ directly, *but* a large input push drives $\mathbf{h}_t$ toward $\pm 1$, which sends $(1 - \mathbf{h}_t^2) \to \mathbf{0}$ and zeroes out the rows of $J_t$.

---

## 3. Complete Worked Example (By Hand)

### A. One-Unit Intuition (On the $\tanh$ Curve)

Take a single neuron $h_t = \tanh(w h_{t-1} + u_t)$ with recurrent weight $w = 2$ and two past histories separated by $\delta_{t-1} = 0.20$.

Before $\tanh$, multiplying by $w = 2$ doubles the gap to $\Delta z = 2 \times 0.20 = 0.40$. Now compare two input drives $u_t$:

- **Within-word (steep center of $\tanh$, $z \approx 0$):**
  Here $h \approx 0$, so the slope is $1 - h^2 \approx 1.0$.
  $$J_t = 1.0 \times 2 = 2.0 \quad \Longrightarrow \quad \delta_t \approx 2.0 \times 0.20 = 0.40 \quad (\text{gap doubled}).$$
- **Word-end boundary (flat tail of $\tanh$, $z \approx 2.2$):**
  Here $h = \tanh(2.2) \approx 0.976$, so the slope drops to $1 - h^2 \approx 0.048$.
  $$J_t = 0.048 \times 2 \approx 0.10 < 1 \quad \Longrightarrow \quad \delta_t \approx 0.10 \times 0.20 = 0.02 \quad (\text{gap crushed } 10\times).$$

The **exact same weight** ($w = 2$) and the **exact same pre-activation gap** ($\Delta z = 0.40$) either double or vanish depending purely on where $u_t$ places the neuron on the $\tanh$ curve.

### B. Full $2 \times 2$ Numerical Verification

Let $H = 2$ with fixed recurrent weights and starting histories:

$$W_{hh} = \begin{pmatrix} 2.0 & 0.5 \\ -0.5 & 2.0 \end{pmatrix}, \qquad \mathbf{h}_{t-1}^{(A)} = \begin{pmatrix} +0.10 \\ 0.00 \end{pmatrix}, \qquad \mathbf{h}_{t-1}^{(B)} = \begin{pmatrix} -0.10 \\ 0.00 \end{pmatrix}, \qquad \|\boldsymbol{\delta}_{t-1}\|_2 = 0.200.$$

| Quantity | Case 1: Within-word $\mathbf{u}_t = (+0.10, +0.10)^\top$ | Case 2: Word-end $\mathbf{u}_t = (+2.00, -2.00)^\top$ |
|---|---|---|
| Pre-activations $\mathbf{z}^{(A)}, \mathbf{z}^{(B)}$ | $(+0.30, +0.05)^\top,\; (-0.10, +0.15)^\top$ | $(+2.20, -2.05)^\top,\; (+1.80, -1.95)^\top$ |
| Exact $\mathbf{h}^{(A)} = \tanh(\mathbf{z}^{(A)})$ | $(+0.291, +0.050)^\top$ | $(+0.976, -0.967)^\top$ |
| Exact $\mathbf{h}^{(B)} = \tanh(\mathbf{z}^{(B)})$ | $(-0.100, +0.149)^\top$ | $(+0.947, -0.960)^\top$ |
| **Exact new distance** $\|\mathbf{h}^{(A)} - \mathbf{h}^{(B)}\|_2$ | **$0.403$** ($2.0\times$ larger) | **$0.0297$** ($6.7\times$ smaller) |
| Midpoint slopes $1 - \bar{\mathbf{h}}^2$ | $(0.990, 0.990)$ | $(0.071, 0.071)$ |
| Local Jacobian $J_t$ | $\begin{pmatrix} 1.98 & 0.50 \\ -0.50 & 1.98 \end{pmatrix}$ | $\begin{pmatrix} 0.14 & 0.04 \\ -0.04 & 0.14 \end{pmatrix}$ |
| Spectral norm $\|J_t\|_2$ | **$2.04 > 1$** (expansive) | **$0.15 < 1$** (contractive) |
| **Linearized prediction** $\|J_t \boldsymbol{\delta}_{t-1}\|_2$ | **$0.408$** (matches $0.403$) | **$0.029$** (matches $0.0297$) |

---

## 4. What $\|J_t\|_2$ Measures—and Why $|h|$ Alone Isn't Enough

In $H$ dimensions, different perturbation directions stretch by different amounts. Geometrically, $J_t$ maps the unit sphere $\{\|\boldsymbol{\delta}_{t-1}\|_2 = 1\}$ into an ellipsoid, and the **spectral norm** $\|J_t\|_2$ (the largest singular value of $J_t$) is the length of its longest semi-axis:

$$\|\boldsymbol{\delta}_t\|_2 \;\le\; \|J_t\|_2\,\|\boldsymbol{\delta}_{t-1}\|_2 \qquad \text{for every direction } \boldsymbol{\delta}_{t-1} \in \mathbb{R}^H.$$

- **$\|J_t\|_2 > 1$:** Some directions can preserve or amplify past differences.
- **$\|J_t\|_2 < 1$ (strict contraction):** The entire ellipsoid fits strictly inside the unit sphere—**every** past difference is guaranteed to shrink toward zero.

### Why we need $\|J_t\|_2$ rather than just mean $|h|$

Measuring mean $|h_t|$ across all 2,223 solved runs confirms that $\tanh$ saturation is the physical driver, *but* $|h_t|$ alone has no contraction threshold because $\|W_{hh}\|$ simultaneously grows with DFA size (Figure 4I):

| Capacity load $\mathrm{DFA}/H$ | mean $|h|$ within-word | mean $|h|$ word-end | $\|J_t\|_2$ within-word | $\|J_t\|_2$ word-end |
|---|---|---|---|---|
| $0.08\text{--}0.30$ (ample) | $0.60$ | **$0.23$** | $1.33$ | $1.95$ |
| $0.70\text{--}1.30$ (boundary) | $0.72$ | **$0.75$** | $2.39$ | $1.66$ |
| $2.50\text{--}6.00$ (tight) | $0.84$ | **$0.97$** | **$2.74$** | **$0.82$** ($\to 0.45$ at load $5$) |

At tight capacity, within-word saturation also reaches $|h| = 0.84$, yet $W_{hh}$ growth beats $(1 - h^2)$ so the net gain $\|J_t\|_2$ *rises* to $2.74$. Only at word-end does saturation hit $|h| = 0.97$ ($1 - h^2 \approx 0.06$), overpowering $W_{hh}$ and driving $\|J_t\|_2$ below the dimensionless threshold of $1.0$.

---

## 5. How Figure 5I Is Computed

Implemented in [compute_jacobian_contraction.py](file:///c:/Code/statistical_learning/scripts/h_sweep/compute_jacobian_contraction.py) and cached to `experiments/sgd_2d_100x100_rich/jacobian_contraction.json`:

1. For each of the 2,223 solved runs (final weights), run the RNN forward on its 2,000-character probe stream (after a 100-step burn-in).
2. Partition timesteps $t$ into three disjoint categories based on position within the current word:
   - **word-start:** first character of a word (`pos_in_w[t] == 0`), leaving the boundary hub $q_{\mathrm{acc}}$;
   - **word-end (boundary):** final character of a word (`pos_in_w[t+1] == 0`), entering the boundary hub $q_{\mathrm{acc}}$;
   - **within-word:** all interior characters.
3. Sample up to 60 steps per category, form $J_t = \mathrm{diag}(1 - \mathbf{h}_t^2)\,W_{hh}$, compute its exact spectral norm $\|J_t\|_2$, and average within each category.
4. Bin runs by capacity load $\mathrm{DFA}/H$ and plot mean $\pm$ s.e.m. across runs.

---

## 6. Why Tight Capacity Forces Boundary Contraction (Theory & Context)

From **Proposition 2** in [neurips_draft.tex](file:///c:/Code/statistical_learning/paper/neurips/neurips_draft.tex):

- **When $H > |\mathcal{Q}_{\min}|$:** The $|\mathcal{Q}_{\min}|$ minimal-DFA state centroids span at most a $|\mathcal{Q}_{\min}|$-dimensional subspace $\mathcal{S}_{\mathrm{DFA}} \subsetneq \mathbb{R}^H$, leaving a spare orthogonal complement $\mathcal{S}_{\mathrm{DFA}}^\perp$ invisible to $W_{\mathrm{out}}$. Residual carryover $\boldsymbol{\delta}_t$ from the previous word can decay passively in $\mathcal{S}_{\mathrm{DFA}}^\perp$ without adding cross-entropy loss.
- **When $H < |\mathcal{Q}_{\min}|$:** $\dim(\mathcal{S}_{\mathrm{DFA}}^\perp) = 0$. Any leftover previous-word carryover $\boldsymbol{\delta}_t$ projects directly onto $\mathrm{row}(W_{\mathrm{out}})$ and increases next-character cross-entropy by $\Delta \mathcal{L}_t \approx \frac{1}{2}\boldsymbol{\delta}_t^\top W_{\mathrm{out}}^\top \Sigma_{\mathbf{p}^*} W_{\mathrm{out}} \boldsymbol{\delta}_t > 0$. To reduce loss, SGD drives word-end transitions into deep $\tanh$ saturation so $\|J_t\|_2 < 1$, contracting away previous-word history at the boundary while preserving within-word transitions.

### Standard Literature Context
Local Jacobian analysis ($J_t = \partial \mathbf{h}_t / \partial \mathbf{h}_{t-1}$) is a standard tool across ML and computational neuroscience:
- **Gradient & perturbation propagation:** Bengio et al. (1994); Pascanu, Mikolov & Bengio (2013).
- **Contraction & fading memory:** Lohmiller & Slotine (1998); Jaeger (2001); Kozachkov et al. (2022).
- **Reverse-engineering RNNs:** Sussillo & Barak (2013); Maheswaranathan et al. (2019).
