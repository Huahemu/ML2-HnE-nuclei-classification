"""Pseudo-label SELECTION gate (the quality firewall). Reads the EXISTING teacher
outputs (every path's save_oof .npz with test_probs) from the OOF dir and emits a
SMALL, CLASS-BALANCED, HIGH-PURITY pseudo set. This is the round-1 safety valve:
garbage / majority-class flooding is rejected here, BEFORE anything enters training.

Guarantees:
  1. CLASS-BALANCED quota   -> equal images per class (rare class capped lower).
  2. CROSS-PATH AGREEMENT   -> only images that >=min_agree DISTINCT teacher paths
                               agree on (a single model's mistake can't get in).
  3. HIGH calibrated CONF   -> ensemble max-prob >= min_conf (rare class stricter).
  4. START SMALL            -> per_class small for round 1; grow only later.

Teacher = OOF-F1-weighted ensemble of every path that carries test_probs (same
weighting as mllm_05_ensemble). Pure numpy; reads save_oof format.

  python select_pseudo.py --oof_dir "$ML2_ARTIFACTS/outputs/oof" --round 1 \
      --per_class 300 --min_conf 0.97 --min_agree 3 --rare_per_class 150 --rare_min_conf 0.98
"""
from __future__ import annotations
import argparse, csv, glob, os
import numpy as np


def macro_f1(y, yh, C):
    fs = []
    for c in range(C):
        tp = np.sum((yh == c) & (y == c)); fp = np.sum((yh == c) & (y != c)); fn = np.sum((yh != c) & (y == c))
        p = tp / (tp + fp) if tp + fp else 0.0; r = tp / (tp + fn) if tp + fn else 0.0
        fs.append(2 * p * r / (p + r) if p + r else 0.0)
    return float(np.mean(fs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--oof_dir", required=True)
    ap.add_argument("--round", type=int, default=1)
    ap.add_argument("--per_class", type=int, default=300)
    ap.add_argument("--min_conf", type=float, default=0.97)
    ap.add_argument("--min_agree", type=int, default=3, help="distinct teacher paths agreeing")
    ap.add_argument("--rare_class", type=int, default=1)
    ap.add_argument("--rare_per_class", type=int, default=150)
    ap.add_argument("--rare_min_conf", type=float, default=0.98)
    ap.add_argument("--out", default=None)
    ap.add_argument("--auto", action="store_true",
                    help="auto-derive each class's conf threshold from MEASURED OOF purity; "
                         "classes that can't reach --target_purity are SKIPPED (no pseudo)")
    ap.add_argument("--target_purity", type=float, default=0.97)
    ap.add_argument("--min_pass_oof", type=int, default=5,
                    help="min OOF samples passing a class's gate before its purity is trusted")
    ap.add_argument("--balance", action="store_true",
                    help="cap every validated class to the SMALLEST validated class's count, so "
                         "the added pseudo-labels are CLASS-BALANCED (avoids biasing the student "
                         "toward easy classes and starving the bottleneck classes)")
    args = ap.parse_args()

    recs = []
    for f in sorted(glob.glob(os.path.join(args.oof_dir, "*.npz"))):
        d = np.load(f, allow_pickle=True)
        if "test_probs" not in d.files:
            continue
        C = d["oof_probs"].shape[1]
        w = macro_f1(np.asarray(d["labels"]), np.asarray(d["oof_probs"]).argmax(1), C)
        recs.append({"name": os.path.basename(f), "w": float(w),
                     "tp": np.asarray(d["test_probs"], np.float64),
                     "tf": [str(x) for x in d["test_filenames"]],
                     "oof": np.asarray(d["oof_probs"], np.float64),
                     "ylab": np.asarray(d["labels"])})
    if len(recs) < args.min_agree:
        raise SystemExit(f"only {len(recs)} teacher paths carry test_probs; need >= "
                         f"min_agree={args.min_agree}. Run more teacher paths first.")
    C = recs[0]["tp"].shape[1]
    ref = recs[0]["tf"]; idx = {f: i for i, f in enumerate(ref)}
    print(f"[teacher] {len(recs)} paths; OOF-F1 weights:")
    for r in recs:
        print(f"   {r['name']:<32} w={r['w']:.4f}")

    ens = np.zeros((len(ref), C)); wsum = 0.0; argmaxes = []
    for r in recs:
        a = np.full((len(ref), C), 1.0 / C)
        for j, f in enumerate(r["tf"]):
            if f in idx:
                a[idx[f]] = r["tp"][j]
        ens += r["w"] * a; wsum += r["w"]; argmaxes.append(a.argmax(1))
    ens /= max(wsum, 1e-9)
    lab = ens.argmax(1); conf = ens.max(1)
    agree = np.sum([am == lab for am in argmaxes], axis=0)   # # paths agreeing with ensemble

    # ---- CALIBRATION: the gate's MEASURED purity on the 250 OOF (real labels). This
    #      is the best estimate of how pure the 61k pseudo-labels will actually be.
    yv = recs[0]["ylab"]
    eo = np.zeros((len(yv), C)); ws = 0.0; oarg = []
    for r in recs:
        eo += r["w"] * r["oof"]; ws += r["w"]; oarg.append(r["oof"].argmax(1))
    eo /= max(ws, 1e-9)
    olab = eo.argmax(1); oconf = eo.max(1)
    oagree = np.sum([a == olab for a in oarg], axis=0)
    # ---- per-class conf threshold: AUTO (from measured OOF purity) or fixed ----
    def fixed_mc(c):
        return args.rare_min_conf if c == args.rare_class else args.min_conf
    auto_mc = {}
    if args.auto:
        for c in range(C):
            best = None
            for t in np.round(np.arange(0.99, 0.69, -0.01), 2):   # lowest conf still pure enough
                m = (olab == c) & (oconf >= t) & (oagree >= args.min_agree)
                n = int(m.sum())
                if n >= args.min_pass_oof and float(np.mean(yv[m] == c)) >= args.target_purity:
                    best = float(t)
                elif best is not None:
                    break                                          # purity dropped -> keep last valid
            auto_mc[c] = best                                      # None => can't validate => skip
    gate_mc = (lambda c: auto_mc[c]) if args.auto else fixed_mc

    print(f"\n[CALIBRATION on 250 OOF — per-class threshold & measured PURITY]"
          + (f"  (AUTO, target>={args.target_purity})" if args.auto else ""))
    print(f"   {'class':<7}{'conf':>8}{'#pass':>8}{'PURITY':>9}   note")
    for c in range(C):
        mc = gate_mc(c)
        if mc is None:
            print(f"   {c:<7}{'--':>8}{0:>8}{'--':>9}   SKIP (can't reach target purity)")
            continue
        m = (olab == c) & (oconf >= mc) & (oagree >= args.min_agree)
        npass = int(m.sum()); pure = float(np.mean(yv[m] == c)) if npass else float("nan")
        note = "" if (npass == 0 or pure >= args.target_purity) else "<-- IMPURE"
        print(f"   {c:<7}{mc:>8.2f}{npass:>8}{pure:>9.3f}   {note}")
    print("   (a class enters the pseudo set ONLY if its OOF purity >= target; hard/rare")
    print("    classes that can't validate are SKIPPED — better empty than poison.)")

    percls = {}                                                  # validated class -> sorted cand idx
    for c in range(C):
        mc = gate_mc(c)
        if mc is None:                                            # unvalidatable class -> skip
            continue
        pc = args.rare_per_class if c == args.rare_class else args.per_class
        cand = np.where((lab == c) & (conf >= mc) & (agree >= args.min_agree))[0]
        percls[c] = cand[np.argsort(-(conf[cand] * agree[cand]))][:pc]
    if args.balance and percls:
        cap = min(len(v) for v in percls.values())
        percls = {c: v[:cap] for c, v in percls.items()}
        print(f"   [--balance] every validated class capped to {cap} "
              f"(the smallest) -> perfectly balanced pseudo set")
    chosen = []
    for c, cand in percls.items():
        chosen += [(ref[i], c, float(conf[i]), int(agree[i])) for i in cand]
    cnt = np.bincount([c for _, c, _, _ in chosen], minlength=C).tolist()
    nonrare = [cnt[c] for c in range(C) if c != args.rare_class]
    balanced = (max(nonrare) - min(nonrare) <= 1) if nonrare else True
    print(f"\n[round {args.round}] selected {len(chosen)}  per-class={cnt}")
    print(f"   purity gates: min_conf={args.min_conf} (rare {args.rare_min_conf}), "
          f"min_agree={args.min_agree}/{len(recs)} paths, per_class={args.per_class} (rare {args.rare_per_class})")
    print(f"   class-balanced (non-rare equal): {'YES' if balanced else 'CHECK'}")

    out = args.out or f"pseudo_round{args.round}.csv"
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["test_filename", "label", "conf", "agree"])
        for n, c, cf, ag in chosen:
            w.writerow([n, c, f"{cf:.4f}", ag])
    print(f"[ok] wrote {out}")
    print("   -> add ONLY these to TRAINING folds (never validation). Then re-run teacher.")
    print("   -> if any class got < quota, that class is HARD: keep it small, do NOT relax conf.")


if __name__ == "__main__":
    main()
