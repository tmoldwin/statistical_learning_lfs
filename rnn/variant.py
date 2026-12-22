"""Network variant used by the sweep and paper-figure scripts.

Default: the paper's tanh network.
  RNN_VARIANT=tanh  unconstrained tanh (default)
  RNN_VARIANT=relu  unconstrained ReLU (reads/writes experiments/relu_paper/, paper/figures/relu/)
  RNN_VARIANT=dale  Dale's-law ReLU (reads/writes experiments/dale_paper/, paper/figures/dale/)
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from rnn.rnn_dyn import hidden_activation

_REPO = Path(__file__).resolve().parents[1]
VARIANT = os.environ.get("RNN_VARIANT", "tanh").lower()
if VARIANT not in ("tanh", "relu", "dale"):
    raise ValueError(f"Unknown RNN_VARIANT={VARIANT!r}; expected 'tanh', 'relu', or 'dale'.")
DALE = VARIANT == "dale"
RELU = VARIANT in ("relu", "dale")
EXP = (
    _REPO / "experiments" / "dale_paper" if DALE
    else _REPO / "experiments" / "relu_paper" if RELU
    else _REPO / "experiments"
)
FIGS = (
    _REPO / "paper" / "figures" / "dale" if DALE
    else _REPO / "paper" / "figures" / "relu" if RELU
    else _REPO / "paper" / "figures"
)
RATE_LABEL = "rate (ReLU)" if RELU else "tanh"
if RELU:
    FIGS.mkdir(parents=True, exist_ok=True)


def act(pre: np.ndarray) -> np.ndarray:
    """Hidden nonlinearity of the active variant."""
    return hidden_activation(pre, use_relu=RELU)


def rate_kw(x: np.ndarray) -> dict:
    """imshow colour arguments for hidden activity: signed for tanh, 0..99th percentile for ReLU."""
    if RELU:
        return {"cmap": "Greys", "vmin": 0.0, "vmax": float(np.percentile(x, 99))}
    return {"cmap": "RdBu_r", "vmin": -1, "vmax": 1}
