"""C1/C2: large-scale TRANSDUCTIVE label propagation over the 250 labeled + 61k
unlabeled graph, with CLASS-MASS NORMALIZATION toward the known imbalanced prior
pi (so the rare Class_1=0.09 is not swamped). Single model, transductive, no TTA.

Consumes precomputed FEATURES (from frozen_fm_transductive.py / features.save_npz)
so you can try many readouts after extracting once:
  python label_prop.py --support_npz hibou_maha_support_feats.npz \
      --query_npz hibou_maha_test_feats.npz --prior 0.40 0.09 0.15 0.19 0.18 \
      --k 20 --alpha 0.85 --out lp_submission.csv

Pipeline:
  feats -> (optional Tukey + combined-mean center + L2)
  -> symmetric kNN cosine graph -> S = D^-1/2 W D^-1/2
  -> Zhou label propagation  F = (1-a) (I - a S)^-1 Y0   (iterative, labeled clamped)
  -> IPF class-mass normalization of query rows toward pi  (C2)
  -> argmax
Set --proto_iters>0 to additionally re-estimate prototypes from soft labels and
re-propagate (C1, PT-MAP-flavored), each round re-projected to pi.
"""
from __future__ import annotations
import argparse
import csv
import os

import numpy as np
from sklearn.neighbors import NearestNeighbors
import scipy.sparse as sp

from transductive import center_and_normalize


def build_S(X, k):
    """Symmetric, degree-normalized cosine kNN affinity S = D^-1/2 W D^-1/2."""
    nn = NearestNeighbors(n_neighbors=k + 1, metric="cosine").fit(X)
    dist, idx = nn.kneighbors(X)
    N = X.shape[0]
    rows = np.repeat(np.arange(N), k)
    cols = idx[:, 1:].reshape(-1)
    vals = (1.0 - dist[:, 1:]).reshape(-1).clip(min=0)      # cosine similarity
    W = sp.csr_matrix((vals, (rows, cols)), shape=(N, N))
    W = W.maximum(W.T)                                      # symmetrize
    d = np.asarray(W.sum(1)).ravel() + 1e-12
    Dinv = sp.diags(1.0 / np.sqrt(d))
    return Dinv @ W @ Dinv


def propagate(S, Y0, labeled_mask, alpha, iters=50):
    F = Y0.copy()
    for _ in range(iters):
        F = alpha * (S @ F) + (1 - alpha) * Y0
        F[labeled_mask] = Y0[labeled_mask]                 # clamp labeled rows
    return F


def ipf_to_prior(P, pi, iters=20):
    """Scale columns so the query class marginal matches pi (rows stay distributions)."""
    P = P.copy()
    N = P.shape[0]
    for _ in range(iters):
        col = P.sum(0) / N + 1e-12
        P = P * (pi / col)[None, :]
        P = P / (P.sum(1, keepdims=True) + 1e-12)
    return P


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--support_npz", required=True, help="feats + labels")
    ap.add_argument("--query_npz", required=True, help="feats + filenames")
    ap.add_argument("--prior", nargs="+", type=float, default=[0.40, 0.09, 0.15, 0.19, 0.18])
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--alpha", type=float, default=0.85)
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--tukey", type=float, default=0.5)
    ap.add_argument("--proto_iters", type=int, default=0, help="C1: prototype re-estimation rounds")
    ap.add_argument("--out", default="lp_submission.csv")
    args = ap.parse_args()

    sd = np.load(args.support_npz, allow_pickle=True)
    qd = np.load(args.query_npz, allow_pickle=True)
    sf, sl = np.asarray(sd["feats"], np.float64), np.asarray(sd["labels"])
    qf = np.asarray(qd["feats"], np.float64)
    names = [str(n) for n in qd["filenames"]] if "filenames" in qd else \
            [str(i) for i in range(len(qf))]
    C = int(sl.max() + 1); ns = len(sl)
    pi = np.asarray(args.prior, np.float64); pi = pi / pi.sum()

    s, q = center_and_normalize(sf, qf, tukey_beta=args.tukey, use_combined_mean=True)
    X = np.concatenate([s, q], 0)
    S = build_S(X, args.k)

    labeled = np.zeros(len(X), bool); labeled[:ns] = True
    Y0 = np.zeros((len(X), C)); Y0[np.arange(ns), sl] = 1.0

    F = propagate(S, Y0, labeled, args.alpha, args.iters)
    Fq = F[ns:]
    Fq = Fq / (Fq.sum(1, keepdims=True) + 1e-12)
    Fq = ipf_to_prior(Fq, pi)

    # C1: optional prototype re-estimation + re-propagation, re-projected to pi
    for _ in range(args.proto_iters):
        proto = np.zeros((C, X.shape[1]))
        for c in range(C):
            w = Fq[:, c:c + 1]
            proto[c] = (w * q).sum(0) / (w.sum() + 1e-12)
        proto /= (np.linalg.norm(proto, axis=1, keepdims=True) + 1e-12)
        sim = q @ proto.T
        Y0[ns:] = np.exp(sim - sim.max(1, keepdims=True))
        Y0[ns:] /= Y0[ns:].sum(1, keepdims=True)
        F = propagate(S, Y0, labeled, args.alpha, args.iters)
        Fq = ipf_to_prior(F[ns:] / (F[ns:].sum(1, keepdims=True) + 1e-12), pi)

    preds = Fq.argmax(1)
    marg = np.bincount(preds, minlength=C) / len(preds)
    print(f"[LP] k={args.k} alpha={args.alpha} proto_iters={args.proto_iters}")
    print(f"[LP] predicted marginal = {np.round(marg,3)}  (target pi={np.round(pi,3)})")
    np.savez(os.path.splitext(args.out)[0] + "_probs.npz", probs=Fq)
    with open(args.out, "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["filename", "label"])
        for n, p in zip(names, preds):
            w.writerow([os.path.basename(n), int(p)])
    print(f"[ok] wrote {args.out} ({len(preds)} preds)")


if __name__ == "__main__":
    main()
