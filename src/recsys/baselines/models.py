"""Non-neural baselines. Each model: fit(data, seed) then scores(ex_idx) -> [B, n_items+1].

Fold-in models (ItemKNN, EASE, iALS) score an example from its full history H_e, so they use the
same input as SASRec at test time. MF-BPR uses the trained user vector (users absent from
D_train fall back to popularity).
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.signal import fftconvolve
from threadpoolctl import threadpool_limits

from recsys.data.splits import Examples, SplitData


def train_matrix(data: SplitData, binary: bool = True) -> sp.csr_matrix:
    u, i, _ = data.train_pairs()
    X = sp.csr_matrix((np.ones(len(u), dtype=np.float32), (u, i)), shape=(data.n_users, data.n_items + 1))
    X.sum_duplicates()
    if binary:
        X.data[:] = 1.0
    return X


def history_matrix(data: SplitData, ex: Examples, idx: np.ndarray) -> sp.csr_matrix:
    rows, cols = [], []
    for j, e in enumerate(idx):
        h = data.history(int(ex.user[e]), int(ex.hist_len[e]))
        rows.append(np.full(len(h), j))
        cols.append(h)
    r = np.concatenate(rows) if rows else np.zeros(0, dtype=np.int64)
    c = np.concatenate(cols) if cols else np.zeros(0, dtype=np.int64)
    H = sp.csr_matrix((np.ones(len(r), dtype=np.float32), (r, c)), shape=(len(idx), data.n_items + 1))
    H.sum_duplicates()
    H.data[:] = 1.0
    return H


class Baseline:
    stochastic = False

    def __init__(self, **params):
        self.params = params

    def fit(self, data: SplitData, seed: int = 0) -> Baseline:
        self.data = data
        return self

    def scores(self, ex: Examples, idx: np.ndarray) -> np.ndarray:
        raise NotImplementedError


class Pop(Baseline):
    def scores(self, ex, idx):
        return np.broadcast_to(self.data.pop.astype(np.float32), (len(idx), self.data.n_items + 1)).copy()


class DecayPop(Baseline):
    """s_i = sum_{day < target day} c_{i,day} w(target day - day), all users' events."""

    def __init__(self, kernel: str = "exp", tau: float = 30.0, p: float = 1.0, window: int = 30):
        super().__init__(kernel=kernel, tau=tau, p=p, window=window)

    def fit(self, data, seed=0):
        self.data = data
        self.day0 = int(data.flat_ts.min()) // 86400
        days = data.flat_ts // 86400 - self.day0
        D = int(days.max()) + 2
        C = np.zeros((data.n_items + 1, D), dtype=np.float32)
        np.add.at(C, (data.flat_items, days), 1.0)
        delta = np.arange(D, dtype=np.float64)
        k, tau, p, W = self.params["kernel"], self.params["tau"], self.params["p"], self.params["window"]
        if k == "exp":
            w = np.exp(-delta / tau)
        elif k == "pow":
            w = (1.0 + delta / tau) ** (-p)
        elif k == "win":
            w = (delta <= W).astype(np.float64)
        else:
            raise ValueError(k)
        w[0] = 0.0  # strictly before the target day
        self.S = fftconvolve(C.astype(np.float64), w[None, :], axes=1)[:, :D].astype(np.float32)
        self.S[np.abs(self.S) < 1e-6] = 0.0  # fft noise
        return self

    def scores(self, ex, idx):
        d = (ex.ts[idx] // 86400 - self.day0).astype(np.int64)
        return np.ascontiguousarray(self.S[:, d].T) + 1e-6 * self.data.pop[None, :].astype(np.float32) / max(self.data.pop.max(), 1)


class MarkovChain(Baseline):
    def __init__(self, eps: float = 1e-3):
        super().__init__(eps=eps)

    def fit(self, data, seed=0):
        self.data = data
        a, b = [], []
        for u in data.train_users:
            s = data.train_seq(int(u))
            a.append(s[:-1])
            b.append(s[1:])
        a, b = np.concatenate(a), np.concatenate(b)
        n = data.n_items + 1
        self.T = sp.csr_matrix((np.ones(len(a), dtype=np.float32), (a, b)), shape=(n, n))
        self.T.sum_duplicates()
        self.prior = (self.params["eps"] * data.pop / max(data.pop.max(), 1)).astype(np.float32)
        return self

    def scores(self, ex, idx):
        last = np.array([self.data.history(int(ex.user[e]), int(ex.hist_len[e]))[-1] for e in idx])
        return self.T[last].toarray() + self.prior[None, :]


class ItemKNN(Baseline):
    def __init__(self, neighbors: int = 100, shrink: float = 0.0):
        super().__init__(neighbors=neighbors, shrink=shrink)

    def fit(self, data, seed=0):
        self.data = data
        X = train_matrix(data).astype(np.float32)
        norms = np.sqrt(np.asarray(X.multiply(X).sum(0)).ravel())
        G = (X.T @ X).toarray().astype(np.float32)
        S = G / (np.outer(norms, norms) + self.params["shrink"] + 1e-9)
        np.fill_diagonal(S, 0.0)
        m = min(int(self.params["neighbors"]), S.shape[1] - 1)
        part = np.argpartition(-S, m, axis=1)[:, :m]
        rows = np.repeat(np.arange(S.shape[0]), m)
        vals = S[rows, part.ravel()]
        self.sim = sp.csr_matrix((vals, (rows, part.ravel())), shape=S.shape)
        return self

    def scores(self, ex, idx):
        return np.asarray((history_matrix(self.data, ex, idx) @ self.sim).todense(), dtype=np.float32)


class EASE(Baseline):
    def __init__(self, lam: float = 500.0):
        super().__init__(lam=lam)

    def fit(self, data, seed=0):
        self.data = data
        X = train_matrix(data)
        G = (X.T @ X).toarray().astype(np.float64)
        G[np.diag_indices_from(G)] += self.params["lam"]
        P = np.linalg.inv(G)
        B = -P / np.diag(P)[None, :]
        np.fill_diagonal(B, 0.0)
        self.B = B.astype(np.float32)
        return self

    def scores(self, ex, idx):
        return np.asarray(history_matrix(self.data, ex, idx) @ self.B, dtype=np.float32)


def _weight_rows(X: sp.csr_matrix, scheme: str, idf: np.ndarray, avg_len: float, K1: float, B: float) -> sp.csr_matrix:
    """Same formulas as implicit.nearest_neighbours.{bm25_weight, tfidf_weight}, but with idf and
    average length fixed from D_train so that fold-in rows are weighted consistently."""
    X = X.tocoo(copy=True)
    if scheme == "bm25":
        row_sums = np.ravel(X.sum(axis=1))
        length_norm = (1.0 - B) + B * row_sums / avg_len
        X.data = X.data * (K1 + 1.0) / (K1 * length_norm[X.row] + X.data) * idf[X.col]
    elif scheme == "tfidf":
        X.data = np.sqrt(X.data) * idf[X.col]
    return X.tocsr().astype(np.float32)


class IALS(Baseline):
    """implicit's AlternatingLeastSquares (confidence = alpha * weighted value), fold-in for every example.
    Defaults = implicit defaults (factors=100, regularization=0.01, alpha=1, iterations=15, binary)."""

    stochastic = True

    def __init__(self, factors: int = 100, regularization: float = 0.01, alpha: float = 1.0, iterations: int = 15,
                 weighting: str = "none", K1: float = 100.0, B: float = 0.8):
        super().__init__(factors=factors, regularization=regularization, alpha=alpha, iterations=iterations,
                         weighting=weighting, K1=K1, B=B)

    def _w(self, X):
        p = self.params
        return X if p["weighting"] == "none" else _weight_rows(X, p["weighting"], self.idf, self.avg_len, p["K1"], p["B"])

    def fit(self, data, seed=0):
        from implicit.cpu.als import AlternatingLeastSquares

        self.data = data
        X = train_matrix(data)
        self.idf = (np.log(X.shape[0]) - np.log1p(np.bincount(X.indices, minlength=X.shape[1]))).astype(np.float64)
        self.avg_len = float(np.ravel(X.sum(1)).mean())
        p = self.params
        with threadpool_limits(1, "blas"):  # implicit parallelises itself; nested BLAS threads slow it down
            self.model = AlternatingLeastSquares(factors=int(p["factors"]), regularization=p["regularization"],
                                                 alpha=p["alpha"], iterations=int(p["iterations"]), random_state=seed,
                                                 calculate_training_loss=False)
            self.model.fit(self._w(X), show_progress=False)
        return self

    def scores(self, ex, idx):
        H = self._w(history_matrix(self.data, ex, idx))
        with threadpool_limits(1, "blas"):
            U = self.model.recalculate_user(np.arange(len(idx)), H)
        return (U @ self.model.item_factors.T).astype(np.float32)


class BPR(Baseline):
    stochastic = True

    def __init__(self, factors: int = 64, learning_rate: float = 0.01, regularization: float = 0.01, iterations: int = 100):
        super().__init__(factors=factors, learning_rate=learning_rate, regularization=regularization, iterations=iterations)

    def fit(self, data, seed=0):
        from implicit.cpu.bpr import BayesianPersonalizedRanking

        self.data = data
        X = train_matrix(data)
        p = self.params
        with threadpool_limits(1, "blas"):
            self.model = BayesianPersonalizedRanking(factors=int(p["factors"]), learning_rate=p["learning_rate"],
                                                     regularization=p["regularization"], iterations=int(p["iterations"]),
                                                     random_state=seed)
            self.model.fit(X, show_progress=False)
        self.known = np.asarray(X.sum(1)).ravel() > 0
        return self

    def scores(self, ex, idx):
        u = ex.user[idx]
        s = (self.model.user_factors[u] @ self.model.item_factors.T).astype(np.float32)
        cold = ~self.known[u]
        if cold.any():
            s[cold] = self.data.pop[None, :].astype(np.float32)
        return s


REGISTRY = {
    "pop": Pop, "decaypop-exp": DecayPop, "decaypop-pow": DecayPop, "decaypop-win": DecayPop,
    "markov": MarkovChain, "itemknn": ItemKNN, "ease": EASE, "ials-default": IALS, "ials": IALS, "bpr": BPR,
}
