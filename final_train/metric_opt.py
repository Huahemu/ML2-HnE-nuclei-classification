"""Metric-aware post-processing for macro-F1 on a CLASS-IMBALANCED test set.

Training/CV here are class-BALANCED but the real test is imbalanced, and macro-F1
weights every class equally (rewards minority recall). This module holds the
post-hoc levers that exploit that mismatch — none of which require retraining:

  * fit_temperature        — single-T calibration (prerequisite for the rest)
  * estimate_test_prior_em — Saerens-Latinne-Decaestecker EM prior estimation
  * apply_prior_shift      — Bayes label-shift reweight  p' ∝ p · πτ/πs
  * balance_predictions    — Sinkhorn/IPF push of the predicted marginal to a
                             target prior (uniform target often maximizes macro-F1)
  * tune_class_bias        — additive per-class logit bias maximizing macro-F1
  * synthetic_imbalanced_eval — IMPORTANT: balanced CV CANNOT measure these gains;
                             this resamples OOF preds to a skewed prior so you get
                             an honest in-house macro-F1 signal for this whole class.

All numpy, no torch. Probabilities are [N, C]; labels are int [N].
"""
from __future__ import annotations

import numpy as np


def _softmax(z, axis=1):
    z = z - z.max(axis=axis, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=axis, keepdims=True)


def macro_f1(y_true, y_pred, C):
    fs = []
    for c in range(C):
        tp = np.sum((y_pred == c) & (y_true == c))
        fp = np.sum((y_pred == c) & (y_true != c))
        fn = np.sum((y_pred != c) & (y_true == c))
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        fs.append(2 * p * r / (p + r) if p + r else 0.0)
    return float(np.mean(fs))


def fit_temperature(logits, labels, grid=None):
    """1-param temperature scaling fit by macro-F1-agnostic NLL on OOF logits."""
    logits = np.asarray(logits, np.float64)
    labels = np.asarray(labels)
    grid = grid if grid is not None else np.linspace(0.5, 5.0, 46)
    best_T, best_nll = 1.0, np.inf
    for T in grid:
        p = _softmax(logits / T)
        nll = -np.log(p[np.arange(len(labels)), labels] + 1e-12).mean()
        if nll < best_nll:
            best_nll, best_T = nll, T
    return float(best_T)


def estimate_test_prior_em(probs, n_iter=100):
    """Saerens EM: estimate the test class prior from a classifier's probs.

    Assumes ``probs`` were produced under a uniform training prior; returns the
    estimated test marginal ``pi_test`` [C]."""
    P = np.asarray(probs, np.float64)
    N, C = P.shape
    pi_train = np.full(C, 1.0 / C)
    pi = pi_train.copy()
    for _ in range(n_iter):
        w = (pi / pi_train)[None, :] * P
        w = w / (w.sum(1, keepdims=True) + 1e-12)
        new = w.mean(0)
        if np.abs(new - pi).max() < 1e-7:
            break
        pi = new
    return pi


def apply_prior_shift(probs, pi_test, pi_train=None):
    """Bayes label-shift correction: p'(c|x) ∝ p(c|x) · pi_test(c) / pi_train(c)."""
    P = np.asarray(probs, np.float64)
    C = P.shape[1]
    pi_train = np.full(C, 1.0 / C) if pi_train is None else np.asarray(pi_train, np.float64)
    w = P * (np.asarray(pi_test, np.float64) / (pi_train + 1e-12))[None, :]
    return (w / (w.sum(1, keepdims=True) + 1e-12)).astype(np.float32)


def balance_predictions(probs, target_prior=None, n_iter=20):
    """IPF/Sinkhorn push so the predicted class marginal matches target_prior
    (uniform default — often the macro-F1-optimal target for an imbalanced test)."""
    P = np.asarray(probs, np.float64).copy()
    N, C = P.shape
    tgt = np.full(C, 1.0 / C) if target_prior is None else np.asarray(target_prior, np.float64)
    tgt = tgt / tgt.sum()
    for _ in range(n_iter):
        col = P.sum(0) / N + 1e-12
        P = P * (tgt / col)[None, :]
        P = P / (P.sum(1, keepdims=True) + 1e-12)
    return P.astype(np.float32)


def tune_class_bias(probs, y_true, C, lo=-3.0, hi=3.0, steps=25, rounds=3):
    """Coordinate-ascent additive per-class logit bias maximizing macro-F1 on a
    (preferably IMBALANCED) labeled validation set. Returns bias vector [C]."""
    logit = np.log(np.asarray(probs, np.float64) + 1e-12)
    b = np.zeros(C)
    grid = np.linspace(lo, hi, steps)
    for _ in range(rounds):
        for c in range(C):
            best_v, best_f1 = b[c], -1.0
            for v in grid:
                bb = b.copy(); bb[c] = v
                f1 = macro_f1(y_true, (logit + bb).argmax(1), C)
                if f1 > best_f1:
                    best_f1, best_v = f1, v
            b[c] = best_v
    return b


def optimize_macro_f1_thresholds(test_probs, lo=-3.0, hi=3.0, steps=25, rounds=4):
    """UNSUPERVISED plug-in macro-F1 maximizer (the legit version of the cheating
    per-class bias). macro-F1's optimum is a set of per-class operating points,
    not argmax. Coordinate-ascent an additive per-class logit bias to maximize the
    EXPECTED macro-F1 computed from the test SOFT posteriors themselves (no labels):
    for class c, eTP=Σ_{pred=c}p(c), eFP=Σ_{pred=c}(1-p(c)), eFN=Σ_{pred≠c}p(c).
    Returns bias vector b; apply with ``(log(probs)+b).argmax(1)``.
    Leans on calibration quality — gate via synthetic_imbalanced_eval before use."""
    P = np.asarray(test_probs, np.float64)
    N, C = P.shape
    logit = np.log(P + 1e-12)
    grid = np.linspace(lo, hi, steps)

    def exp_macro(b):
        pred = (logit + b).argmax(1)
        f1s = []
        for c in range(C):
            m = pred == c
            eTP = P[m, c].sum()
            eFP = (1.0 - P[m, c]).sum()
            eFN = P[~m, c].sum()
            den = 2 * eTP + eFP + eFN
            f1s.append(2 * eTP / den if den > 0 else 0.0)
        return float(np.mean(f1s))

    b = np.zeros(C)
    for _ in range(rounds):
        for c in range(C):
            best_v, best = b[c], -1.0
            for v in grid:
                bb = b.copy(); bb[c] = v
                s = exp_macro(bb)
                if s > best:
                    best, best_v = s, v
            b[c] = best_v
    return b


def apply_bias(probs, b):
    """Re-softmax after adding a per-class logit bias (for downstream prob use)."""
    return _softmax(np.log(np.asarray(probs, np.float64) + 1e-12) + b)


def estimate_prior_rlls(oof_probs, oof_labels, test_probs, C, reg=0.01):
    """Regularized label-shift (RLLS/BBSE): estimate the test class marginal from a
    soft confusion matrix built on OOF predictions + the test predicted marginal.
    More robust than Saerens-EM (which has no error model and amplifies skew).
    Returns pi_test [C] (also a diagnostic: if pi_test≈uniform the test is balanced)."""
    oof_probs = np.asarray(oof_probs, np.float64)
    y = np.asarray(oof_labels)
    Cm = np.zeros((C, C))                               # Cm[i,j] = P(pred=i | true=j)
    for j in range(C):
        sel = oof_probs[y == j]
        if len(sel):
            Cm[:, j] = sel.mean(0)
    mu = np.asarray(test_probs, np.float64).mean(0)     # predicted marginal = Cm @ pi_test
    A = Cm.T @ Cm + reg * np.eye(C)
    pi = np.linalg.solve(A, Cm.T @ mu)
    pi = np.clip(pi, 1e-6, None)
    return pi / pi.sum()


def marginal_diagnostic(test_probs):
    """Return (predicted_marginal, total_variation_from_uniform). If TV is small the
    test is ~balanced -> stop pushing the marginal; the headroom is decision-rule."""
    mu = np.asarray(test_probs, np.float64).mean(0)
    C = len(mu)
    tv = 0.5 * np.abs(mu - np.full(C, 1.0 / C)).sum()
    return mu, float(tv)


def synthetic_imbalanced_eval(oof_probs, oof_labels, C, prior=None, post=None,
                              n_draws=200, draw_size=400, seed=0):
    """Resample OOF predictions to an IMBALANCED class prior and report mean
    macro-F1 — the honest in-house proxy for the imbalanced real test (balanced
    CV cannot measure prior/bias methods). ``post`` is an optional callable
    probs->probs applied before argmax (e.g. balance_predictions)."""
    P = np.asarray(oof_probs); y = np.asarray(oof_labels)
    rng = np.random.default_rng(seed)
    if prior is None:                                    # a skewed default prior
        prior = np.array([0.45, 0.25, 0.15, 0.10, 0.05])[:C]
    prior = prior / prior.sum()
    by_class = [np.where(y == c)[0] for c in range(C)]
    f1s = []
    for _ in range(n_draws):
        counts = rng.multinomial(draw_size, prior)
        idx = np.concatenate([rng.choice(by_class[c], counts[c], replace=True)
                              for c in range(C) if len(by_class[c]) > 0])
        pp = P[idx]
        if post is not None:
            pp = post(pp)
        f1s.append(macro_f1(y[idx], pp.argmax(1), C))
    return float(np.mean(f1s)), float(np.std(f1s))
