"""Skip-gram with negative sampling, written with plain NumPy.

Small enough to read in one sitting: one matrix of input vectors, one of output
vectors, and the negative-sampling update from Mikolov et al. (2013).
"""
from __future__ import annotations

from collections import Counter

import numpy as np


def build_vocab(corpus, min_count: int = 1):
    counts = Counter(tok for sent in corpus for tok in sent)
    words = sorted(w for w, c in counts.items() if c >= min_count)
    return {w: i for i, w in enumerate(words)}, words, counts


def make_pairs(corpus, word2id, window: int = 2):
    """(center, context) id pairs inside a sliding window."""
    pairs = []
    for sent in corpus:
        ids = [word2id[t] for t in sent if t in word2id]
        for i, center in enumerate(ids):
            lo, hi = max(0, i - window), min(len(ids), i + window + 1)
            for j in range(lo, hi):
                if j != i:
                    pairs.append((center, ids[j]))
    return pairs


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


class SkipGram:
    def __init__(self, vocab_size: int, dim: int = 16, negatives: int = 5,
                 lr: float = 0.05, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.dim = dim
        self.negatives = negatives
        self.lr = lr
        self.rng = rng
        self.W_in = (rng.random((vocab_size, dim)) - 0.5) / dim
        self.W_out = np.zeros((vocab_size, dim))
        self.losses: list[float] = []

    def train_epoch(self, pairs, vocab_size: int) -> float:
        total, seen = 0.0, 0
        for center, context in pairs:
            negs = self.rng.integers(0, vocab_size, self.negatives)
            v = self.W_in[center]
            u_pos = self.W_out[context]
            u_neg = self.W_out[negs]

            s_pos = _sigmoid(v @ u_pos)
            total += -np.log(s_pos + 1e-12)
            seen += 1
            g_pos = self.lr * (1.0 - s_pos)
            grad_v = g_pos * u_pos
            self.W_out[context] += g_pos * v

            s_neg = _sigmoid(u_neg @ v)
            total += float(-np.log(1.0 - s_neg + 1e-12).sum())
            seen += self.negatives
            g_neg = -self.lr * s_neg
            grad_v = grad_v + (g_neg[:, None] * u_neg).sum(axis=0)
            self.W_out[negs] += g_neg[:, None] * v

            self.W_in[center] += grad_v
        return total / max(seen, 1)

    def fit(self, pairs, vocab_size: int, epochs: int = 5, verbose: bool = False):
        for epoch in range(epochs):
            loss = self.train_epoch(pairs, vocab_size)
            self.losses.append(loss)
            if verbose:
                print(f"  epoch {epoch + 1:>2}  loss {loss:.4f}")
        return self

    # ---------- inspection ----------
    def unit(self):
        norms = np.linalg.norm(self.W_in, axis=1, keepdims=True)
        return self.W_in / np.clip(norms, 1e-12, None)

    def similarity(self, a: int, b: int) -> float:
        U = self.unit()
        return float(U[a] @ U[b])

    def nearest(self, idx: int, words, k: int = 5):
        U = self.unit()
        sims = U @ U[idx]
        order = np.argsort(-sims)
        return [(words[j], float(sims[j])) for j in order if j != idx][:k]
