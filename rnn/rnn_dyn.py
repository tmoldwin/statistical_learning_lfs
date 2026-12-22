"""Shared RNN dynamics: activations and Dale's-law weight constraints.

Dale's law here means each hidden unit is excitatory (E) or inhibitory (I) for life:
  rates    h >= 0 (ReLU), so a synapse's effect always has the sign of its weight
  W_xh     >= 0 everywhere: feedforward input is excitatory, onto E and I units alike
  W_hh     column j >= 0 if unit j is E, <= 0 if unit j is I
  W_ho     >= 0 from E units, exactly 0 from I units (inhibition is local)
Biases are unconstrained. Training is projected gradient descent: take an ordinary
optimizer step, then set every wrong-signed weight to 0 (``project_dale_weights``).
"""

from __future__ import annotations

import numpy as np

PRE_ACTIVATION_CLIP = 50.0


def hidden_activation(pre_activation: np.ndarray, *, use_relu: bool) -> np.ndarray:
    if use_relu:
        pre = np.clip(pre_activation, -PRE_ACTIVATION_CLIP, PRE_ACTIVATION_CLIP)
        return np.maximum(0.0, pre)
    return np.tanh(pre_activation)


def hidden_activation_backward(
    grad_hidden: np.ndarray,
    pre_activation: np.ndarray,
    hidden_state: np.ndarray,
    *,
    use_relu: bool,
) -> np.ndarray:
    if use_relu:
        return grad_hidden * ((pre_activation > 0) & (pre_activation < PRE_ACTIVATION_CLIP))
    return grad_hidden * (1.0 - hidden_state * hidden_state)


def recurrent_pre_activation(
    input_one_hot: np.ndarray,
    hidden_state: np.ndarray,
    weights_input_to_hidden: np.ndarray,
    weights_hidden_to_hidden: np.ndarray,
    bias_hidden: np.ndarray,
) -> np.ndarray:
    return (
        weights_input_to_hidden @ input_one_hot
        + weights_hidden_to_hidden @ hidden_state
        + bias_hidden
    )


def make_dale_signs(hidden_size: int, e_fraction: float) -> np.ndarray:
    """Per-unit sign: +1 for units 0..n_E-1, -1 for the rest (0.0 <= e_fraction <= 1.0)."""
    if not 0.0 <= e_fraction <= 1.0:
        raise ValueError(f"e_fraction must be in [0, 1]; got {e_fraction}")
    n_exc = int(round(hidden_size * e_fraction))
    signs = np.full(hidden_size, -1.0)
    signs[:n_exc] = 1.0
    return signs


def dale_signs_ordered(dale_sign: np.ndarray) -> bool:
    """True if E units occupy 0..n_E-1 and I units the rest."""
    n_exc = int(np.sum(dale_sign > 0))
    if n_exc == 0 or n_exc == len(dale_sign):
        return True
    return bool(np.all(dale_sign[:n_exc] > 0) and np.all(dale_sign[n_exc:] < 0))


def permute_hidden_by_dale(
    weights_input_to_hidden: np.ndarray,
    weights_hidden_to_hidden: np.ndarray,
    weights_hidden_to_output: np.ndarray,
    bias_hidden: np.ndarray,
    dale_sign: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Reorder hidden units E-first, I-last (for legacy checkpoints)."""
    if dale_signs_ordered(dale_sign):
        return (
            weights_input_to_hidden,
            weights_hidden_to_hidden,
            weights_hidden_to_output,
            bias_hidden,
            dale_sign,
        )
    perm = np.concatenate([np.flatnonzero(dale_sign > 0), np.flatnonzero(dale_sign <= 0)])
    return (
        weights_input_to_hidden[perm],
        weights_hidden_to_hidden[perm][:, perm],
        weights_hidden_to_output[:, perm],
        bias_hidden[perm],
        dale_sign[perm],
    )


def project_dale_weights(
    weights_input_to_hidden: np.ndarray,
    weights_hidden_to_hidden: np.ndarray,
    weights_hidden_to_output: np.ndarray,
    dale_sign: np.ndarray,
) -> None:
    """In-place Euclidean projection onto the Dale constraint set (see module docstring)."""
    exc = np.asarray(dale_sign) > 0
    np.maximum(weights_input_to_hidden, 0.0, out=weights_input_to_hidden)
    weights_hidden_to_hidden[:, exc] = np.maximum(weights_hidden_to_hidden[:, exc], 0.0)
    weights_hidden_to_hidden[:, ~exc] = np.minimum(weights_hidden_to_hidden[:, ~exc], 0.0)
    weights_hidden_to_output[:, exc] = np.maximum(weights_hidden_to_output[:, exc], 0.0)
    weights_hidden_to_output[:, ~exc] = 0.0


def init_dale_weights(
    hidden_size: int,
    vocab_size: int,
    dale_sign: np.ndarray,
    *,
    scale: float = 0.01,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Half-normal magnitudes with Dale signs.

    I columns of W_hh are scaled by n_E/n_I so expected recurrent excitation and
    inhibition onto every unit cancel at initialization (for equal E and I rates).
    """
    exc = np.asarray(dale_sign) > 0
    n_exc = int(exc.sum())
    n_inh = int((~exc).sum())
    inh_gain = -n_exc / n_inh if (n_exc > 0 and n_inh > 0) else -1.0
    column_gain = np.where(exc, 1.0, inh_gain)
    weights_input_to_hidden = np.abs(rng.standard_normal((hidden_size, vocab_size))) * scale
    weights_hidden_to_hidden = (
        np.abs(rng.standard_normal((hidden_size, hidden_size))) * scale * column_gain
    )
    weights_hidden_to_output = (
        np.abs(rng.standard_normal((vocab_size, hidden_size))) * scale * exc
    )
    return weights_input_to_hidden, weights_hidden_to_hidden, weights_hidden_to_output


def reconstruct_init_weights(
    hidden_size: int,
    vocab_size: int,
    seed: int,
    *,
    dale_law: bool = False,
    e_fraction: float = 0.8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reproduce min_char_rnn weight initialization for a given RNG seed."""
    init_rng = np.random.default_rng(seed)
    if dale_law:
        return init_dale_weights(
            hidden_size, vocab_size, make_dale_signs(hidden_size, e_fraction), rng=init_rng,
        )
    scale = 0.01
    return (
        init_rng.standard_normal((hidden_size, vocab_size)) * scale,
        init_rng.standard_normal((hidden_size, hidden_size)) * scale,
        init_rng.standard_normal((vocab_size, hidden_size)) * scale,
    )


def adagrad_step(
    param: np.ndarray, grad: np.ndarray, mem: np.ndarray, learning_rate: float,
) -> None:
    """In-place Adagrad."""
    mem += grad * grad
    param -= learning_rate * grad / np.sqrt(mem + 1e-8)


def sgd_step(param: np.ndarray, grad: np.ndarray, learning_rate: float) -> None:
    """In-place vanilla SGD."""
    param -= learning_rate * grad


def adam_step(
    param: np.ndarray,
    grad: np.ndarray,
    m: np.ndarray,
    v: np.ndarray,
    step_num: int,
    learning_rate: float,
    *,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
) -> None:
    """In-place Adam."""
    m[:] = beta1 * m + (1.0 - beta1) * grad
    v[:] = beta2 * v + (1.0 - beta2) * (grad * grad)
    m_hat = m / (1.0 - beta1 ** step_num)
    v_hat = v / (1.0 - beta2 ** step_num)
    param -= learning_rate * m_hat / (np.sqrt(v_hat) + eps)


def dale_violation_fraction(
    weights_input_to_hidden: np.ndarray,
    weights_hidden_to_hidden: np.ndarray,
    weights_hidden_to_output: np.ndarray,
    dale_sign: np.ndarray,
) -> float:
    """Fraction of all weights breaking the Dale constraints (0 after projection)."""
    exc = np.asarray(dale_sign) > 0
    violations = np.concatenate([
        (weights_input_to_hidden < 0).ravel(),
        (weights_hidden_to_hidden[:, exc] < 0).ravel(),
        (weights_hidden_to_hidden[:, ~exc] > 0).ravel(),
        (weights_hidden_to_output[:, exc] < 0).ravel(),
        (weights_hidden_to_output[:, ~exc] != 0).ravel(),
    ])
    return float(np.mean(violations))


def flatten_outgoing_weights(
    weights_hidden_to_hidden: np.ndarray,
    weights_hidden_to_output: np.ndarray,
) -> np.ndarray:
    """One value per outgoing synapse: for each neuron j, Whh[:,j] then Who[:,j]."""
    hidden_size = weights_hidden_to_hidden.shape[0]
    pieces = []
    for j in range(hidden_size):
        pieces.append(weights_hidden_to_hidden[:, j])
        pieces.append(weights_hidden_to_output[:, j])
    return np.concatenate(pieces)


def flatten_weight_snapshot(
    weights_input_to_hidden: np.ndarray,
    weights_hidden_to_hidden: np.ndarray,
    weights_hidden_to_output: np.ndarray,
) -> np.ndarray:
    """Flat vector for dynamics plots: W_xh rows then outgoing columns per hidden unit."""
    hidden_size = weights_hidden_to_hidden.shape[0]
    pieces = [weights_input_to_hidden[i] for i in range(hidden_size)]
    for j in range(hidden_size):
        pieces.append(weights_hidden_to_hidden[:, j])
        pieces.append(weights_hidden_to_output[:, j])
    return np.concatenate(pieces)


def snapshot_vector_layout(
    hidden_size: int,
    vocab_size: int,
    flat_len: int,
) -> str:
    """'full' (W_xh + outgoing) or 'outgoing' (legacy checkpoints)."""
    full = hidden_size * (vocab_size + hidden_size + vocab_size)
    outgoing = hidden_size * (hidden_size + vocab_size)
    if flat_len == full:
        return "full"
    if flat_len == outgoing:
        return "outgoing"
    return "unknown"


def unpack_weight_snapshot(
    vec: np.ndarray,
    hidden_size: int,
    vocab_size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reconstruct W_xh, W_hh, W_ho from a flattened training snapshot."""
    vec = np.asarray(vec, dtype=float).ravel()
    layout = snapshot_vector_layout(hidden_size, vocab_size, vec.size)
    W_in = np.zeros((hidden_size, vocab_size))
    W_hh = np.zeros((hidden_size, hidden_size))
    W_ho = np.zeros((vocab_size, hidden_size))
    idx = 0
    if layout == "full":
        for i in range(hidden_size):
            W_in[i] = vec[idx : idx + vocab_size]
            idx += vocab_size
    for j in range(hidden_size):
        W_hh[:, j] = vec[idx : idx + hidden_size]
        idx += hidden_size
        W_ho[:, j] = vec[idx : idx + vocab_size]
        idx += vocab_size
    return W_in, W_hh, W_ho


def dale_ei_blocks(
    dale_sign: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Excitatory and inhibitory unit index arrays (E-first ordering)."""
    sign = np.asarray(dale_sign, dtype=float).ravel()
    exc = np.flatnonzero(sign > 0)
    inh = np.flatnonzero(sign <= 0)
    return exc, inh


def activation_label(*, use_relu: bool) -> str:
    return "relu" if use_relu else "tanh"


def stable_softmax(logits: np.ndarray) -> np.ndarray:
    """Softmax with log-sum-exp stabilization."""
    shifted = logits - np.max(logits)
    exp = np.exp(shifted)
    return exp / np.sum(exp)


def no_input_hidden_step(
    hidden: np.ndarray,
    weights_hidden_to_hidden: np.ndarray,
    bias_hidden: np.ndarray,
    *,
    use_relu: bool,
) -> np.ndarray:
    """Recurrent step with zero input; 1D in -> 1D out, (N,D) in -> (N,D) out."""
    W_hh = np.asarray(weights_hidden_to_hidden)
    b = np.asarray(bias_hidden, dtype=float).ravel()
    h_in = np.asarray(hidden, dtype=float)
    if h_in.ndim == 2 and h_in.shape[0] > 1:
        pre = h_in @ W_hh.T + b
        return hidden_activation(pre, use_relu=use_relu)
    h = h_in.reshape(-1, 1)
    pre = W_hh @ h + b.reshape(-1, 1)
    return hidden_activation(pre, use_relu=use_relu).ravel()


def inject_timestep_noise(
    state: np.ndarray,
    std: float,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Add isotropic Gaussian noise to a hidden state vector."""
    if std <= 0:
        return state
    rng = rng or np.random.default_rng()
    return state + rng.standard_normal(state.shape) * std


def apply_dropout(
    state: np.ndarray,
    rate: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Inverted dropout on hidden activations. Returns (dropped_state, mask)."""
    if rate <= 0.0:
        return state, None
    keep = 1.0 - rate
    mask = rng.random(state.shape) >= rate
    return state * mask / keep, mask


def rnn_hidden_step(
    hidden_state: np.ndarray,
    input_one_hot: np.ndarray,
    weights_input_to_hidden: np.ndarray,
    weights_hidden_to_hidden: np.ndarray,
    bias_hidden: np.ndarray,
    *,
    use_relu: bool,
    timestep_noise_std: float = 0.0,
    noise_rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """One recurrent update; returns (hidden_state, pre_activation)."""
    pre = recurrent_pre_activation(
        input_one_hot,
        hidden_state,
        weights_input_to_hidden,
        weights_hidden_to_hidden,
        bias_hidden,
    )
    hidden = hidden_activation(pre, use_relu=use_relu)
    return inject_timestep_noise(hidden, timestep_noise_std, noise_rng), pre
