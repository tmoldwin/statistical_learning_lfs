#!/usr/bin/env bash
# Replot Figs 3-5 from whatever partial results exist, every 2 minutes, until both runs finish.
cd /c/Code/statistical_learning
while true; do
  python scripts/artificial_cross/plot_dfa_trie_grid.py > experiments/dfa_trie_grid_h50/replot.log 2>&1
  python scripts/h_sweep/plot_100x100_rich.py > experiments/sgd_2d_100x100_rich/replot.log 2>&1
  date +%H:%M:%S > experiments/last_replot.txt
  if [ -f experiments/dfa_trie_grid_h50/summary.json ] && [ -f experiments/sgd_2d_100x100_rich/rich.json ]; then break; fi
  sleep 120
done
