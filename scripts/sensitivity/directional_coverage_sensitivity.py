#!/usr/bin/env python3
"""
E3 -- PRIMARY selection justification: symmetric robust + directional rule.

The primary three-AU signature (AU10 + AU17 + AU04) is selected by a SYMMETRIC,
pre-specifiable rule (topk_common.symmetric_directional_select):
  1. QC filter (drop degenerate AU11 + head-pose) -> dual-stat screen (Pearson &
     Spearman same-sign, both p<.05 vs ef_change).
  2. per-muscle dedup: strongest |biweight midcorrelation| feature per AU.
  3. rank ALL survivors by |biweight midcorrelation| -- the SAME robust statistic
     applied identically to both directions (no asymmetric special-casing).
  4. take top-K=3 (K fixed a priori by EPV>=10) subject to an a-priori
     BIDIRECTIONAL-COVERAGE constraint: if the top-3 are single-signed, replace the
     weakest with the strongest-|biweight| feature of the missing direction.

On BREATHE this recovers AU10 + AU17 (deactivation) + AU04 (corrugator activation);
AU04 is the strongest positive-direction feature. Because the magnitude-ranked top-3
are (almost always) all negative, AU04 enters through the a-priori coverage constraint,
NOT by out-ranking a third deactivation feature -- stated explicitly.

Outputs:
  - e3_symmetric_selection.csv : per-AU |biweight| ranking + direction (full BREATHE)
  - e3_fold_stability.csv      : LOSO recovery of the rule (per-AU, positive slot,
                                 full-set, coverage-binding frequency)
  - e3_model_comparison.csv    : primary (symmetric 3-AU) vs RETIRED 2xAU17+AU10
"""

# --- release runtime preamble (added during publication packaging) -------------
from facial_signature.runtime import start_run
_RUN = start_run(__file__)
# ------------------------------------------------------------------------------

from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from facial_signature import core as tc

from facial_signature.paths import ROOT  # resolves label/, data/, analysis_outputs/
OUT = ROOT / "analysis_outputs/E3_robust_directional"; OUT.mkdir(parents=True, exist_ok=True)
SEED = 42
N_BOOT = 2000


def boot_auc(y, s, seed=SEED, nb=N_BOOT):
    rng = np.random.default_rng(seed); out = []
    for _ in range(nb):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) < 2:
            continue
        out.append(roc_auc_score(y[idx], s[idx]))
    return np.percentile(out, 2.5), np.percentile(out, 97.5)


def main():
    b = tc.load_breathe().dropna(subset=["ef_change"]).reset_index(drop=True)
    p = tc.load_psopt()
    cand = tc.qc_filter([c for c in b.columns if c.startswith("training_")])

    # ---- full-data symmetric selection + ranking ----
    feats, aus, ranked = tc.symmetric_directional_select(b, cand, k=3, prefiltered=True)
    print(f"[E3] symmetric selection -> {aus}  (matches PRIMARY: {set(feats)==set(tc.PRIMARY_TOP3)})")
    rk = ranked.head(10)[["au", "sign", "abs_b", "feature"]].copy()
    rk.rename(columns={"abs_b": "abs_biweight", "sign": "direction"}, inplace=True)
    rk.to_csv(OUT / "e3_symmetric_selection.csv", index=False)
    pos = ranked[ranked["sign"] > 0]
    print(f"     strongest positive-direction AU = {pos.iloc[0]['au']} "
          f"(|bicor|={pos.iloc[0]['abs_b']:.3f}); naive top-3 signs = "
          f"{ranked.head(3)['sign'].tolist()}")

    # ---- LOSO fold stability of the rule ----
    N = len(b); au_ct = Counter(); feat_ct = Counter(); pos_ct = Counter(); full = 0; bind = 0
    tgt = set(tc.PRIMARY_TOP3)
    for i in range(N):
        tr = b.drop(index=i)
        ff, aa, rr = tc.symmetric_directional_select(tr, cand, k=3, prefiltered=True)
        if not ff:
            continue
        au_ct.update(aa); feat_ct.update(ff)
        if rr.head(3)["sign"].nunique() < 2:
            bind += 1
        pv = rr[rr["sign"] > 0]
        if len(pv):
            pos_ct.update([pv.iloc[0]["au"]])
        if set(ff) == tgt:
            full += 1
    stab = pd.DataFrame(
        [{"metric": f"AU_{a}_freq", "value": round(c / N, 3)} for a, c in au_ct.most_common()] +
        [{"metric": f"feat_{f}", "value": round(feat_ct.get(f, 0) / N, 3)} for f in tc.PRIMARY_TOP3] +
        [{"metric": "positive_slot_AU04", "value": round(pos_ct.get("AU04", 0) / N, 3)},
         {"metric": "coverage_constraint_binds", "value": round(bind / N, 3)},
         {"metric": "full_set_recovery", "value": round(full / N, 3)},
         {"metric": "n_folds", "value": N}])
    stab.to_csv(OUT / "e3_fold_stability.csv", index=False)
    print(f"[E3] fold stability: full-set {full}/{N}={full/N:.3f}; "
          f"AU04 {au_ct.get('AU04',0)/N:.3f}; coverage binds {bind/N:.3f}")

    # ---- primary (symmetric 3-AU) vs RETIRED 2xAU17+AU10 (transparency) ----
    b2 = tc.load_breathe()
    rows = []
    for name, fl in [("PRIMARY_symmetric_AU10+AU17+AU04", tc.PRIMARY_TOP3),
                     ("RETIRED_2xAU17+AU10", tc.RETIRED_2AU)]:
        ac, _ = tc.loso_classify(b2, fl)
        rr_, rp_, _ = tc.loso_regress(b2, fl)
        pr = tc.loso_probs(b2, fl).dropna(subset=["prob"])
        lo, hi = boot_auc(pr["y_true"].to_numpy(), pr["prob"].to_numpy())
        ext = tc.transfer_eval(b2, p, fl)
        rows.append({"model": name, "k": len(fl),
                     "int_auroc": ac, "int_auroc_lo": lo, "int_auroc_hi": hi,
                     "int_reg_r": rr_, "int_reg_p": rp_,
                     "ext_auroc": ext["auroc"], "ext_auroc_lo": ext["auroc_lo"],
                     "ext_auroc_hi": ext["auroc_hi"], "ext_reg_r": ext["reg_r"]})
        print(f"  {name:34s} k={len(fl)} | INT AUROC={ac:.3f}[{lo:.3f},{hi:.3f}] r={rr_:+.3f} "
              f"| EXT AUROC={ext['auroc']:.3f} r={ext['reg_r']:+.3f}")
    pd.DataFrame(rows).to_csv(OUT / "e3_model_comparison.csv", index=False)
    print(f"Outputs -> {OUT}")


if __name__ == "__main__":
    main()
