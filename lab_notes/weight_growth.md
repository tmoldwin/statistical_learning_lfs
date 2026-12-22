# Why do weights grow with DFA size? (2026-12-07)

Not in the paper. Script: `scripts/h_sweep/compute_weight_growth_margin.py` -> `experiments/sgd_2d_100x100_rich/weight_margin.json`.
All 2,223 solved runs, final weights; the analysis keeps the 2,205 with H >= 8.

**Guess tested:** bigger DFAs pack states closer together, so the weights must grow to keep them apart.
**Result: wrong.**

| DFA | norm of W_hh | nearest-state distance | spread within a state | saturation (mean abs h) |
|---|---|---|---|---|
| 4-20 | 4.6 | 4.5 | 0.23 | 0.53 |
| 40-60 | 9.8 | 4.8 | 1.57 | 0.69 |
| 80-100 | 14.7 | 5.6 | 2.70 | 0.79 |

- The distance between nearest DFA states barely changes. It is unrelated to weight size (r = 0.04).
- Weight size tracks the **spread within a state** (r = 0.87): different prefixes of the same DFA state stay apart. This matches Fig 4F, where prefixes merge less in big DFAs.
- Weight size also tracks **saturation** (r = 0.62).
- Spread + saturation + nearest distance + H explain 94% of the variance in log norm of W_hh. DFA size + H explain 82%.

**Reading:** big-DFA networks keep more within-state (prefix/history) detail and run their units harder into saturation. That is where the extra weight goes. It is not about separating DFA states.

## Regression (holds DFA size and H fixed)
Standardized multiple regression of log weight norm on DFA, log H, log nearest-state distance, log within-state spread and saturation.

| predictor | W_hh beta | W_hh unique R2 | W_xh beta | W_xh unique R2 |
|---|---|---|---|---|
| DFA | +0.30 | 0.022 | +0.41 | 0.039 |
| log H | +0.32 | 0.010 | -0.04 | 0.000 |
| log nearest-state distance | **-0.19** | 0.012 | -0.07 | 0.002 |
| log within-state spread | **+0.45** | **0.055** | **+0.60** | **0.100** |
| saturation | +0.41 | 0.018 | +0.06 | 0.000 |
| total R2 | 0.97 | | 0.94 | |

All SE are 0.01-0.02.
- With everything else fixed, bigger weights go with slightly *closer* states, the opposite of the separation guess.
- Within-state spread is the strongest unique predictor for both matrices.
- DFA size keeps a direct effect that these measures don't explain.
