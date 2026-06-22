"""Few-shot classifier heads on frozen / fine-tuned features (torch-free numpy).

A ladder of readouts, simple -> complex, all usable on top of any feature matrix
(CLIP / DINOv2 / VLM, frozen or fine-tuned):

* nearest-class-mean (cosine prototype)        — simplest
* kNN                                          — non-parametric
* **Mahalanobis / Gaussian classifier**        — models per-class location + a
  shrinkage-regularized covariance; this is the few-shot "M" head. Shrinkage is
  essential at 250 images / high dim (the empirical covariance is singular), and
  it is exactly what makes a Gaussian head robust where a plain linear head
  overfits. With ``shared_cov=True`` it is regularized LDA; ``False`` -> QDA.
* **Minkowskian (L_p nearest-class-mean)**     — generalises the Euclidean NCM
  to arbitrary L_p norms (p=1 Manhattan, p=2 Euclidean, p=3, p=∞ Chebyshev).
  Different norms capture different geometry of the class structure; p=1 is
  robust to outliers, p=∞ is sensitive to the worst feature dimension.

All functions return ``[N, C]`` probabilities so they slot into the OOF store /
ensemble unchanged.
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np


def _softmax(z, axis=1):
    z = z - z.max(axis=axis, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=axis, keepdims=True)


def _shrunk_cov(centered: np.ndarray, shrink: float) -> np.ndarray:
    """Ledoit-Wolf-style shrinkage covariance from already-centered rows.

    ``Sigma = (1-s) * emp_cov + s * (trace/d) * I``  — pulls toward a scaled
    identity so it is invertible with few samples.
    """
    n, d = centered.shape
    emp = (centered.T @ centered) / max(n, 1)
    mu = np.trace(emp) / d
    return (1.0 - shrink) * emp + shrink * mu * np.eye(d, dtype=emp.dtype)


def _class_means(Xtr, ytr, C):
    return np.stack([Xtr[ytr == c].mean(0) for c in range(C)], 0)


def _maha_cost(Xtr, ytr, Xq, means, shrink):
    centered = np.vstack([Xtr[ytr == c] - means[c] for c in range(len(means))])
    cov_inv = np.linalg.pinv(_shrunk_cov(centered, shrink))
    diff = Xq[:, None, :] - means[None, :, :]
    return np.einsum("ncd,de,nce->nc", diff, cov_inv, diff)        # [Nq, C] sq-maha


def sinkhorn_fit_predict(Xtr, ytr, Xq, num_classes, prior=None, reg=0.1,
                         n_iter=100, shrink=0.3):
    """Transductive OT (Sinkhorn) label assignment: jointly map the Nq queries to
    class prototypes under a class marginal (default uniform), cost = sq-Mahalanobis.
    Beats independent argmax when the query set is (near-)balanced. Returns [Nq,C].
    Expose ``prior`` (estimable) to de-risk the balanced-CV / imbalanced-test gap."""
    Xtr = np.asarray(Xtr, np.float64); Xq = np.asarray(Xq, np.float64); ytr = np.asarray(ytr)
    means = _class_means(Xtr, ytr, num_classes)
    cost = _maha_cost(Xtr, ytr, Xq, means, shrink)
    cost = cost / (np.median(cost) + 1e-9)     # FIX: normalize so exp(-cost/reg) doesn't underflow in high-d
    Nq = len(Xq)
    r = np.full(Nq, 1.0 / Nq)
    c = (np.asarray(prior, np.float64) if prior is not None
         else np.full(num_classes, 1.0 / num_classes))
    c = c / c.sum()
    K = np.exp(-cost / max(reg, 1e-6))
    u = np.full(Nq, 1.0 / Nq)
    for _ in range(n_iter):
        v = c / (K.T @ u + 1e-12)
        u = r / (K @ v + 1e-12)
    P = u[:, None] * K * v[None, :]
    return (P / (P.sum(1, keepdims=True) + 1e-12)).astype(np.float32)


def bdcspn_fit_predict(Xtr, ytr, Xq, num_classes, temp=10.0, shrink=0.3):
    """BD-CSPN prototype rectification: shift each class prototype toward its
    confidently-assigned queries, then Mahalanobis nearest-prototype. Transductive."""
    Xtr = np.asarray(Xtr, np.float64); Xq = np.asarray(Xq, np.float64); ytr = np.asarray(ytr)
    means = _class_means(Xtr, ytr, num_classes)
    A = Xq / (np.linalg.norm(Xq, axis=1, keepdims=True) + 1e-8)
    B = means / (np.linalg.norm(means, axis=1, keepdims=True) + 1e-8)
    w = _softmax(temp * (A @ B.T), axis=1)                          # [Nq, C]
    rect = np.stack([
        (Xtr[ytr == c].sum(0) + (w[:, c:c+1] * Xq).sum(0)) /
        (np.sum(ytr == c) + w[:, c].sum() + 1e-8)
        for c in range(num_classes)], 0)
    centered = np.vstack([Xtr[ytr == c] - means[c] for c in range(num_classes)])
    cov_inv = np.linalg.pinv(_shrunk_cov(centered, shrink))
    diff = Xq[:, None, :] - rect[None, :, :]
    d2 = np.einsum("ncd,de,nce->nc", diff, cov_inv, diff)
    return _softmax(-d2, axis=1).astype(np.float32)


def embedding_propagation(Xtr, Xq, alpha=0.5, k=20, sigma=None):
    """Smooth features through a kNN manifold graph: X' = (I-alpha*S)^-1 X, re-L2.
    Off-manifold denoising that tightens clusters -> helps the Gaussian head.
    Returns (Xtr', Xq')."""
    Xtr = np.asarray(Xtr, np.float64); Xq = np.asarray(Xq, np.float64)
    X = np.vstack([Xtr, Xq]); n = len(X)
    sq = (X * X).sum(1)
    D = sq[:, None] + sq[None, :] - 2 * X @ X.T
    np.fill_diagonal(D, np.inf)
    if sigma is None:
        sigma = np.median(D[np.isfinite(D)]) + 1e-6
    W = np.exp(-D / sigma)
    nn = np.argsort(D, 1)[:, :k]
    M = np.zeros_like(W)
    rows = np.repeat(np.arange(n), k)
    M[rows, nn.ravel()] = W[rows, nn.ravel()]
    W = (M + M.T) / 2
    d = W.sum(1) + 1e-8
    S = W / np.sqrt(d[:, None] * d[None, :])
    Xp = np.linalg.solve(np.eye(n) - alpha * S, X)
    Xp = Xp / (np.linalg.norm(Xp, axis=1, keepdims=True) + 1e-8)
    return Xp[:len(Xtr)].astype(np.float32), Xp[len(Xtr):].astype(np.float32)


def balance_predictions(probs, target_prior=None, n_iter=10):
    """Sinkhorn-style posterior re-balancing so predicted class marginals match
    ``target_prior`` (uniform default). Metric-targeted gain for macro-F1 when
    predictions are class-skewed. Returns adjusted [N,C] probs."""
    P = np.asarray(probs, np.float64).copy()
    N, C = P.shape
    tgt = (np.asarray(target_prior, np.float64) if target_prior is not None
           else np.full(C, 1.0 / C))
    tgt = tgt / tgt.sum()
    for _ in range(n_iter):
        col = P.sum(0) / N + 1e-12
        P = P * (tgt / col)[None, :]
        P = P / (P.sum(1, keepdims=True) + 1e-12)
    return P.astype(np.float32)


def mahalanobis_fit_predict(
    Xtr: np.ndarray,
    ytr: Sequence[int],
    Xq: np.ndarray,
    num_classes: int,
    shrink: float = 0.5,
    shared_cov: bool = True,
    scale: float = 1.0,
) -> np.ndarray:
    """Gaussian (Mahalanobis-distance) classifier -> ``[Nq, C]`` probabilities.

    Parameters
    ----------
    shrink:      covariance shrinkage in ``[0,1]`` (0 = empirical, 1 = identity);
                 0.3-0.7 is a good few-shot range.
    shared_cov:  one pooled within-class covariance (LDA) vs per-class (QDA).
    scale:       temperature on the negative squared distance before softmax.
    """
    Xtr = np.asarray(Xtr, np.float64)
    Xq = np.asarray(Xq, np.float64)
    ytr = np.asarray(ytr)
    means = np.stack([Xtr[ytr == c].mean(0) for c in range(num_classes)], 0)  # [C,D]

    if shared_cov:
        centered = np.vstack([Xtr[ytr == c] - means[c] for c in range(num_classes)])
        cov_inv = np.linalg.pinv(_shrunk_cov(centered, shrink))
        diff = Xq[:, None, :] - means[None, :, :]                # [Nq, C, D]
        d2 = np.einsum("ncd,de,nce->nc", diff, cov_inv, diff)    # [Nq, C]
        logits = -scale * d2
    else:
        logits = np.zeros((len(Xq), num_classes))
        for c in range(num_classes):
            Xc = Xtr[ytr == c]
            cov = _shrunk_cov(Xc - means[c], shrink)
            cov_inv = np.linalg.pinv(cov)
            sign, logdet = np.linalg.slogdet(cov)
            diff = Xq - means[c]
            d2 = np.einsum("nd,de,ne->n", diff, cov_inv, diff)
            logits[:, c] = -scale * d2 - 0.5 * logdet            # QDA log-likelihood
    return _softmax(logits, axis=1).astype(np.float32)


def tukey_transform(X: np.ndarray, beta: float = 0.5) -> np.ndarray:
    """Tukey's Ladder power transform (Free-Lunch few-shot, Yang et al. 2021).

    ``x -> x^beta`` (``beta>0``) / ``log`` (``beta=0``) makes features more
    Gaussian so prototype/Mahalanobis classifiers separate better. Generalized to
    signed inputs (DINOv2 [CLS] can be negative) via ``sign(x)*|x|^beta``.
    ``beta=1`` is the identity ("no Tukey").
    """
    X = np.asarray(X, np.float64)
    if beta == 0:
        return np.sign(X) * np.log1p(np.abs(X))
    return np.sign(X) * (np.abs(X) ** beta)


def postprocess_features(Xtr, Xq, beta: float = 0.5, center: bool = True,
                         l2: bool = True):
    """Free-Lunch feature post-processing: Tukey -> center(train mean) -> L2.

    Centering uses the TRAIN mean (applied to both) so it is leak-free. This is
    the friend-v02 inference-side recipe that lifts the Mahalanobis head far
    above its raw-frozen ~0.46 when applied to fine-tuned features.
    """
    Xtr = tukey_transform(Xtr, beta)
    Xq = tukey_transform(Xq, beta)
    if center:
        mu = Xtr.mean(0)
        Xtr = Xtr - mu; Xq = Xq - mu
    if l2:
        Xtr = Xtr / (np.linalg.norm(Xtr, axis=1, keepdims=True) + 1e-8)
        Xq = Xq / (np.linalg.norm(Xq, axis=1, keepdims=True) + 1e-8)
    return Xtr, Xq


def prototype_fit_predict(Xtr, ytr, Xq, num_classes, scale: float = 12.0) -> np.ndarray:
    """Cosine nearest-class-mean -> ``[Nq, C]`` (simplest baseline head)."""
    Xtr = np.asarray(Xtr, np.float32); Xq = np.asarray(Xq, np.float32); ytr = np.asarray(ytr)
    proto = np.stack([Xtr[ytr == c].mean(0) for c in range(num_classes)], 0)
    proto = proto / (np.linalg.norm(proto, axis=1, keepdims=True) + 1e-8)
    q = Xq / (np.linalg.norm(Xq, axis=1, keepdims=True) + 1e-8)
    return _softmax(scale * (q @ proto.T), axis=1)


def minkowskian_fit_predict(
    Xtr: np.ndarray,
    ytr: Sequence[int],
    Xq: np.ndarray,
    num_classes: int,
    p: float = 2.0,
    scale: float = 1.0,
) -> np.ndarray:
    """L_p nearest-class-mean classifier -> ``[Nq, C]`` probabilities.

    Generalises Euclidean NCM to arbitrary L_p norms:
      * p=1  — Manhattan distance (robust to outlier features)
      * p=2  — Euclidean distance (standard NCM)
      * p=3  — cubed distance
      * p=inf — Chebyshev / L∞ distance (worst-dimension-driven)

    Unlike the cosine prototype (which normalises feature vectors and uses dot
    products), this operates in the *raw* feature space and captures different
    geometries of the class structure.

    Parameters
    ----------
    p :     L_p norm order (1, 2, 3, or np.inf).
    scale : temperature on the negative distance before softmax.
    """
    Xtr = np.asarray(Xtr, np.float64)
    Xq = np.asarray(Xq, np.float64)
    ytr = np.asarray(ytr)
    means = np.stack([Xtr[ytr == c].mean(0) for c in range(num_classes)], 0)  # [C, D]

    # Compute L_p distances: [Nq, C]
    diff = Xq[:, None, :] - means[None, :, :]  # [Nq, C, D]
    if p == np.inf or p == float("inf"):
        dists = np.abs(diff).max(axis=2)  # [Nq, C]
    else:
        dists = (np.abs(diff) ** p).sum(axis=2) ** (1.0 / p)  # [Nq, C]

    logits = -scale * dists
    return _softmax(logits, axis=1).astype(np.float32)
