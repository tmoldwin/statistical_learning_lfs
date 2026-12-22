"""Compiled single-network RNN trainer (numba, float32), one network per process.

Same algorithm as rnn/min_char_rnn.py: vanilla SGD, truncated BPTT over T characters with carried
hidden state, summed cross-entropy, elementwise gradient clip to [-5, 5]. With n_exc > 0 the
network is the Dale's-law one of rnn/rnn_dyn.py (ReLU, projection after every step); n_exc = 0
is the paper's unconstrained tanh network. Weight layout: Wxh (H, V), Whh (H, H), Why (V, H).
"""
from __future__ import annotations

import numpy as np
from numba import njit

PRE_CLIP = 50.0


@njit(cache=True, fastmath={"contract", "reassoc", "nsz"})
def _step(Wxh, Whh, bh, x, hprev, h, relu):
    H = bh.shape[0]
    for i in range(H):
        s = np.float32(0.0)
        for j in range(H):
            s += Whh[i, j] * hprev[j]
        s += Wxh[i, x] + bh[i]
        if relu:
            h[i] = min(max(s, np.float32(0.0)), np.float32(PRE_CLIP))
        else:
            h[i] = np.tanh(s)


@njit(cache=True, fastmath={"contract", "reassoc", "nsz"})
def _probs(Why, by, h, p):
    V, H = Why.shape
    m = np.float32(-1e30)
    for k in range(V):
        s = np.float32(0.0)
        for j in range(H):
            s += Why[k, j] * h[j]
        p[k] = s + by[k]
        m = max(m, p[k])
    z = np.float32(0.0)
    for k in range(V):
        p[k] = np.exp(p[k] - m)
        z += p[k]
    for k in range(V):
        p[k] /= z


@njit(cache=True, fastmath={"contract", "reassoc", "nsz"})
def train(Wxh, Whh, Why, bh, by, h0, stream, lr, start, n_steps, T, n_exc, relu=False, dale=False):
    """Run n_steps SGD steps in place; h0 is the carried hidden state.

    Set ``relu=True`` for ReLU nonlinearity; set ``dale=True`` or ``n_exc > 0`` to project onto
    Dale's-law sign constraints after each step (n_exc = 0 with dale=False leaves weights unconstrained).
    """
    H, V = Wxh.shape
    dale = dale or (n_exc > 0)
    relu = relu or dale
    f = np.float32
    hs = np.zeros((T + 1, H), f)
    ps = np.zeros((T, V), f)
    dxh, dhh, dhy = np.zeros_like(Wxh), np.zeros_like(Whh), np.zeros_like(Why)
    dbh, dby = np.zeros_like(bh), np.zeros_like(by)
    g, gnext = np.zeros(H, f), np.zeros(H, f)
    clip = f(5.0)
    lr = f(lr)
    for s in range(start, start + n_steps):
        p0 = s * T
        hs[0] = h0
        for t in range(T):
            _step(Wxh, Whh, bh, stream[p0 + t], hs[t], hs[t + 1], relu)
            _probs(Why, by, hs[t + 1], ps[t])
        h0[:] = hs[T]
        dxh[:] = 0; dhh[:] = 0; dhy[:] = 0; dbh[:] = 0; dby[:] = 0; gnext[:] = 0
        for t in range(T - 1, -1, -1):
            x, y, h, hp, dy = stream[p0 + t], stream[p0 + t + 1], hs[t + 1], hs[t], ps[t]
            dy[y] -= f(1.0)
            g[:] = gnext
            for k in range(V):
                d = dy[k]
                dby[k] += d
                for j in range(H):
                    dhy[k, j] += d * h[j]
                    g[j] += d * Why[k, j]
            gnext[:] = 0
            for i in range(H):
                if relu:
                    d = g[i] if (h[i] > 0) and (h[i] < f(PRE_CLIP)) else f(0.0)
                else:
                    d = g[i] * (f(1.0) - h[i] * h[i])
                if d == 0:
                    continue
                dbh[i] += d
                dxh[i, x] += d
                for j in range(H):
                    dhh[i, j] += d * hp[j]
                    gnext[j] += d * Whh[i, j]
        for i in range(H):
            bh[i] -= lr * min(max(dbh[i], -clip), clip)
            for j in range(H):
                Whh[i, j] -= lr * min(max(dhh[i, j], -clip), clip)
            for k in range(V):
                Wxh[i, k] -= lr * min(max(dxh[i, k], -clip), clip)
        for k in range(V):
            by[k] -= lr * min(max(dby[k], -clip), clip)
            for j in range(H):
                Why[k, j] -= lr * min(max(dhy[k, j], -clip), clip)
        if dale:                                      # projection onto the Dale constraints
            for i in range(H):
                for k in range(V):
                    Wxh[i, k] = max(Wxh[i, k], f(0.0))
                for j in range(n_exc):
                    Whh[i, j] = max(Whh[i, j], f(0.0))
                for j in range(n_exc, H):
                    Whh[i, j] = min(Whh[i, j], f(0.0))
            for k in range(V):
                for j in range(n_exc):
                    Why[k, j] = max(Why[k, j], f(0.0))
                for j in range(n_exc, H):
                    Why[k, j] = f(0.0)


@njit(cache=True)
def forward(Wxh, Whh, Why, bh, by, seq, burn, relu):
    """Teacher-forced pass from h = 0: states and mean cross-entropy for inputs seq[burn:-1]."""
    H, V = Wxh.shape
    L = len(seq) - 1
    X = np.zeros((L - burn, H), np.float32)
    h, hn, p = np.zeros(H, np.float32), np.zeros(H, np.float32), np.zeros(V, np.float32)
    ce = 0.0
    for t in range(L):
        _step(Wxh, Whh, bh, seq[t], h, hn, relu)
        h, hn = hn, h
        if t >= burn:
            X[t - burn] = h
            _probs(Why, by, h, p)
            ce -= np.log(max(p[seq[t + 1]], 1e-12))
    return X, ce / (L - burn)


@njit(cache=True)
def generate(Wxh, Whh, Why, bh, by, x, u, relu):
    """Free-running generation from h = 0; u holds one uniform random number per character."""
    H, V = Wxh.shape
    h, hn, p = np.zeros(H, np.float32), np.zeros(H, np.float32), np.zeros(V, np.float32)
    out = np.zeros(len(u), np.int64)
    for t in range(len(u)):
        _step(Wxh, Whh, bh, x, h, hn, relu)
        h, hn = hn, h
        _probs(Why, by, h, p)
        c, x = 0.0, V - 1
        for k in range(V):
            c += p[k]
            if u[t] < c:
                x = k
                break
        out[t] = x
    return out
