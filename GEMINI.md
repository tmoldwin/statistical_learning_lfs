# Project Rules (`statistical_learning`)

## Academic Prose (Strict)
Write plain, direct, declarative scientific prose for `paper/neurips/neurips_draft.tex` and all lab notes:
- Do not use contrastive negation flips (`X, not Y`, `not X, but Y`, `does not simply X — it Y`, `cannot X; Y does`).
- Do not use dramatic em-dash pivots, punchy slogans, or filler intensifiers (`crucially`, `importantly`, `remarkably`, `serves as`, `interplay`, `landscape`).
- State claims positively and quantitatively. Audit any new manuscript text for these tics before saving.

## Figures & Git
- Active paper figures live in `paper/figures/` numbered in paper order (`fig1_*.jpg`..`fig6_*.jpg`, `figA1_*.jpg`..`figA2_*.jpg`); active generators live in `scripts/paper_figures/`.
- Always link every referenced figure and file with `file:///` links.
- Never call `Start-Process` on `.jpg`/`.png` files; only open `.pdf` files externally when recompiling.
- Do not commit or push unless explicitly asked.
