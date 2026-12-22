# Data Machine Handoff Instructions

All figure scripts, precomputation scripts, and `paper/neurips/neurips_draft.tex` are updated on `main`. Because `experiments/` is gitignored, `paper/figures/fig2_*.jpg` through `fig5_*.jpg` and `figA1_*.jpg`–`figA2_*.jpg` could not be regenerated on the laptop.

Run the steps below on the data machine (where `experiments/` lives).

## 1. Sync Repo
```powershell
git pull origin main
```

## 2. Compute / Refresh Cached Probe Files
Run the new Fig 3E precomputation and refresh `history_vs_pcs.json` under the tight solved-run filter (`iters_to_solve is not None` and final `err_curve[-1] <= 0.03`):
```powershell
python scripts/sweep/compute_topk_dfa.py
python scripts/sweep/plot_history_vs_pcs_units.py
```
Note: `make_figs3_4_5_sweep.py` already filters `pc_depth_sweep.json` rows against `is_solved(r)` dynamically, so `compute_pc_depth_sweep.py` only needs to run if `pc_depth_sweep.json` is missing.

## 3. Regenerate All Paper Figures
```powershell
python scripts/paper_figures/make_fig1_setup.py
python scripts/paper_figures/make_fig2_7word_demo.py
python scripts/paper_figures/make_figs3_4_5_sweep.py --fig 3 4 5
python scripts/paper_figures/make_figA1_dfa_trie_grid.py
python scripts/paper_figures/make_figA2_english_cross.py --plot-only
```
Notes:
- `make_fig1_setup.py` keeps the new 3-hypothesis Panel A and re-renders Panel D at print-scale font sizes using `experiments/seven_word_c3_demo_ns/model_seed1.npz`.
- `make_figs3_4_5_sweep.py --fig 3 4 5` writes `fig3_capacity_scaling.jpg`, `fig4_lookback_vs_prefix.jpg`, and the merged `fig5_training_dynamics.jpg` (2x4 Panels A-H + full-width Panel I).

## 4. Recompile the NeurIPS PDF
```powershell
Push-Location paper\neurips
pdflatex -interaction=nonstopmode neurips_draft.tex
pdflatex -interaction=nonstopmode neurips_draft.tex
Pop-Location
```

## 5. Verification Checklist
Inspect each regenerated `.jpg` and the compiled `paper/neurips/neurips_draft.pdf`:
1. **Fig 1 (`paper/figures/fig1_setup.jpg`):** Panel A shows (1) monochrome lookback, (2) boundary-reset trie, and (3) minimal DFA; Panel D has larger print-scale fonts.
2. **Fig 2 (`paper/figures/fig2_7word_demo.jpg`):** Panel D shows 1 trajectory per word; print-scale labels are legible with zero text overlap in Panel C.
3. **Fig 3 (`paper/figures/fig3_capacity_scaling.jpg`):** Panel A has the `DFA x H` learning-time inset with colorbar label; Panels A, B, and D insets have colorbar labels; Panel E shows minimal-DFA decoding vs. top-k PCs with the `k_90` inset; Panel G has the shared horizontal bottom `[-1, 1]` tanh colorbar.
4. **Fig 4 (`paper/figures/fig4_lookback_vs_prefix.jpg`):** All panels use strictly solved runs (`err_curve[-1] <= 0.03`), and Row 3 (G-I) shares one unified 7-item centered legend at the bottom.
5. **Fig 5 (`paper/figures/fig5_training_dynamics.jpg`):** Top 2x4 grid (Panels A-H) matches all 8 curves in bottom Panel I with zero title/colorbar overlap.
6. **Appendix (`figA1_dfa_trie_grid.jpg`, `figA2_english_cross.jpg`):** Clean print-scale fonts and no duplicate blue colorbars on Fig A1 A-C.
7. **Page limit (`paper/neurips/neurips_draft.pdf`):** Confirm `References` starts on or before page 10 (main text fits within the 9-page NeurIPS limit). If any figure pushes main text onto page 10, trim figure height slightly or report the page count.
8. **Consistency:** Verify any numbers mentioned in `neurips_draft.tex` (e.g., `2,223 solved networks` vs. the tightened final `<= 3%` count) match the plotted counts.
