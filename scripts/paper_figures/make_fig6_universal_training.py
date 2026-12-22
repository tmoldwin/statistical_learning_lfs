"""Wrapper for Figure 5 (formerly Figure 6 + Figure 4, now merged in make_figs3_4_5_sweep.py).

Output: paper/figures/fig5_training_dynamics.jpg
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent)]
import make_figs3_4_5_sweep as mf  # noqa: E402


def main() -> None:
    mf.fig5_training(mf.load())


if __name__ == "__main__":
    main()
