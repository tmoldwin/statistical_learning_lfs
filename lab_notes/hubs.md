# Hubs in W_hh: do they matter? (2026-12-05)

Not in the paper. Short answer: **no, hubs are a side effect of training.**

**Hub** = a unit with much larger total |weight| than the others in W_hh.
- Out-strength = sum_i |W_ij| (output hub)
- In-strength = sum_j |W_ij| (input hub)

The spread across units is measured as the CV of strength. It goes from 0.10 at init to 0.25–0.30 after training, and the jump happens when the DFA is found (see fig_training_sequence_dfa_h.jpg).

Subset used: DFA {24, 48, 72, 96} x H {32, 64, 100} x vocab reps {0, 1} from the 100x100 sweep.

## 1. Decoding from hubs vs non-hubs
Script: `scripts/h_sweep/compute_hub_decoding.py` -> `experiments/sgd_2d_100x100_rich/hub_decoding.json`

Decoding uses the top 20% of units by strength vs the same number of random non-hubs.
- DFA state decodes equally well from both: 1.00 vs 1.00 (chance-corrected).
- Hubs carry no extra information.

## 2. Silencing hubs
Same script. Silencing means h_i = 0 at every step.

| units silenced | rise in next-letter loss |
|---|---|
| output hubs | +1.23 |
| random units | +0.23 |

- Hubs hurt more in 100% of runs.
- DFA is still decodable from the remaining units (0.99).
- Caveat: hubs hold more of the weight, so this doesn't show the network needs hubs.

## 3. Training with hubs blocked (causal test)
Script: `scripts/h_sweep/train_no_hubs_gpu.py` -> `experiments/sgd_2d_100x100_rich/no_hubs.json` (~9 min on GPU)

Setup:
- 24 pairs of networks, each with the same init and the same training stream.
- `normal`: plain SGD.
- `no_hubs`: after every SGD step, W_hh columns and rows are rescaled so every unit has the mean strength. Total weight can still grow.

| | normal | hubs blocked |
|---|---|---|
| hub CV at end | 0.28 | 0.01 |
| step DFA decoding hits 50% (median) | 493 | 508 |
| solved | 21/24 | 22/24 |
| step solved (median) | 6,000 | 7,250 |
| final loss | 0.551 | 0.552 |

- Paired ratio of DFA discovery time: 1.00. The same holds at every DFA size.

**Conclusion:** blocking hubs doesn't change DFA learning. Hubs form *when* the DFA is found but aren't *why* it's found.

**Open:** only W_hh was equalized. W_xh / W_hy could take over the unevenness (not checked).
