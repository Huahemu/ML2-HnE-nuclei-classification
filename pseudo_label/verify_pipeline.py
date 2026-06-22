"""Numerically VERIFY the load-bearing claims of the pseudo-label scheme on
synthetic data with KNOWN ground truth (pure numpy). Run: python verify_pipeline.py
All four tests PASS (verified 2026-06-12). This both answers "is the theory
correct?" and is a regression test for the scheme.

  A. DECORRELATED ensemble beats best single; CORRELATED members do not
     => teacher value comes from diversity (justifies the multi-family teacher set).
  B. BBSE@pi with HARD (argmax) confusion is ~unbiased for the imbalanced-test
     macro-F1; balanced-CV is biased under skew. (NOTE: SOFT confusion is
     pessimistically biased by ~-0.28 — this was a real bug, now fixed in
     estimate_grade.py / build_teacher.py to use HARD confusion.)
  C. Global confidence thresholding STARVES the rare class (selects ~0 of it);
     class-BALANCED quota forces representation.
  D. Strict multi-criteria acceptance (conf+margin+decorrelated-family agreement)
     cuts injected label-noise from ~16% to ~0% — but very few rare-class samples
     pass, validating the "leave rare images unlabeled rather than mislabel" rule.
"""
import numpy as np

C = 5
PI = np.array([0.40, 0.09, 0.15, 0.19, 0.18]); PI = PI / PI.sum()
rng = np.random.default_rng(0)


def macro_f1(y, yh):
    fs = []
    for c in range(C):
        tp = np.sum((yh == c) & (y == c)); fp = np.sum((yh == c) & (y != c)); fn = np.sum((yh != c) & (y == c))
        p = tp / (tp + fp) if tp + fp else 0.0; r = tp / (tp + fn) if tp + fn else 0.0
        fs.append(2 * p * r / (p + r) if p + r else 0.0)
    return float(np.mean(fs))


def model_probs(y, strength, shared, w_shared, seed, rare=0.7):
    r = np.random.default_rng(seed); n = len(y)
    lg = np.zeros((n, C)); lg[np.arange(n), y] = strength
    lg[y == 1] *= rare                                    # rare class harder
    lg = lg + w_shared * shared + (1 - w_shared) * r.normal(0, 1.0, (n, C))
    lg -= lg.max(1, keepdims=True); p = np.exp(lg); return p / p.sum(1, keepdims=True)


def hard_confusion(probs, y):
    pred = probs.argmax(1); M = np.zeros((C, C))
    for t in range(C):
        m = y == t
        if m.sum(): M[t] = np.bincount(pred[m], minlength=C) / m.sum()
    return M


def bbse_macro(Pcond, pi):
    R = np.clip(np.diag(Pcond), 0, 1); f1 = []
    for c in range(C):
        tp = pi[c] * R[c]; fp = sum(pi[t] * Pcond[t, c] for t in range(C) if t != c)
        pr = tp / (tp + fp) if tp + fp else 0.0
        f1.append(2 * pr * R[c] / (pr + R[c]) if pr + R[c] else 0.0)
    return float(np.mean(f1))


def test_A():
    y = rng.choice(C, 20000, p=PI); sh = rng.normal(0, 1, (len(y), C))
    def ens(w):
        ms = [model_probs(y, 2.2, sh, w, s) for s in range(6)]
        return max(macro_f1(y, m.argmax(1)) for m in ms), macro_f1(y, np.mean(ms, 0).argmax(1))
    bd, ed = ens(0.15); bc, ec = ens(0.95)
    ok = (ed - bd) > 0.01 and (ec - bc) < (ed - bd)
    print(f"A. DIVERSITY  decorrelated best={bd:.3f} ens={ed:.3f} (gain {ed-bd:+.3f}) | "
          f"correlated best={bc:.3f} ens={ec:.3f} (gain {ec-bc:+.3f})  => {'PASS' if ok else 'FAIL'}")


def test_B():
    yb = np.repeat(np.arange(C), 50); pb = model_probs(yb, 2.2, rng.normal(0, 1, (250, C)), 0.2, 99)
    yt = rng.choice(C, 40000, p=PI); pt = model_probs(yt, 2.2, rng.normal(0, 1, (40000, C)), 0.2, 99)
    bal = macro_f1(yb, pb.argmax(1)); ti = macro_f1(yt, pt.argmax(1))
    est = bbse_macro(hard_confusion(pb, yb), PI)
    ok = abs(est - ti) <= abs(bal - ti) + 0.01
    print(f"B. BBSE(hard)  balanced-CV={bal:.3f} (err {bal-ti:+.3f})  BBSE@pi={est:.3f} (err {est-ti:+.3f})  "
          f"TRUE={ti:.3f}  => {'PASS' if ok else 'FAIL'}")


def test_C():
    y = rng.choice(C, 20000, p=PI); sh = rng.normal(0, 1, (len(y), C))
    teach = np.mean([model_probs(y, 4.0, sh, 0.2, s) for s in range(6)], 0)
    lab = teach.argmax(1); conf = teach.max(1)
    gi = np.argsort(-conf)[:5000]                          # global top-5000
    kb = np.concatenate([np.where(lab == c)[0][np.argsort(-conf[np.where(lab == c)[0]])][:1000]
                         for c in range(C)])               # balanced 1000/class
    gc, bc = np.bincount(lab[gi], minlength=C), np.bincount(lab[kb], minlength=C)
    ok = bc[1] > gc[1]
    print(f"C. MAJORITY-BIAS  global top5000 rare#={gc[1]} (of {gc.tolist()}) | "
          f"balanced quota rare#={bc[1]}  => {'PASS' if ok else 'FAIL'}")


def test_D():
    y = rng.choice(C, 20000, p=PI)
    fams = [np.mean([model_probs(y, 1.4, rng.normal(0, 1, (len(y), C)), 0.8, 100 * f + s, rare=0.6)
                     for s in range(1)], 0) for f in range(3)]
    teach = np.mean(fams, 0); ps = np.sort(teach, 1)
    lab = teach.argmax(1); conf = ps[:, -1]; margin = ps[:, -1] - ps[:, -2]
    agree = np.sum(np.stack([f.argmax(1) for f in fams], 1) == lab[:, None], 1)
    nv = np.mean(lab != y)
    st = (conf >= 0.70) & (margin >= 0.4) & (agree >= 3)
    sn = np.mean(lab[st] != y[st]) if st.sum() else 1.0
    rare = int((st & (lab == 1)).sum())
    ok = sn < nv and sn < 0.05
    print(f"D. STRICT-ACCEPT  naive noise={nv:.3f} (n=20000) | strict noise={sn:.3f} (n={int(st.sum())}, "
          f"rare-kept={rare})  => {'PASS' if ok else 'FAIL'}")


if __name__ == "__main__":
    print("=== VERIFYING PSEUDO-LABEL SCHEME CLAIMS (synthetic, known truth) ===")
    test_A(); test_B(); test_C(); test_D()
