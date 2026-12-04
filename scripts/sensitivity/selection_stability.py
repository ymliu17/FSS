#!/usr/bin/env python3
"""
V4 -- Feature-selection stability & sensitivity (BREATHE) for the PRIMARY model
(symmetric robust+directional three-AU signature, AU10+AU17+AU04).
(A) Bootstrap subjects B times; re-run the symmetric selection rule
    (symmetric_directional_select) on each resample; report how often each primary
    feature / AU channel is re-selected into the top-3.
(B) Sensitivity of the selected set to the QC range threshold and to K (2/3/4).
"""

# --- release runtime preamble (added during publication packaging) -------------
from facial_signature.runtime import start_run
_RUN = start_run(__file__)
# ------------------------------------------------------------------------------

from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from facial_signature import core as tc

from facial_signature.paths import ROOT  # resolves label/, data/, analysis_outputs/
OUT = ROOT / "analysis_outputs/V4_selection_stability"; OUT.mkdir(parents=True, exist_ok=True)
FEATS = tc.PRIMARY_TOP3
PRIMARY_AUS = ["AU10", "AU17", "AU04"]
SEED = 42
N_BOOT = 500


def main():
    b = tc.load_breathe().dropna(subset=["ef_change"]).reset_index(drop=True)
    p = tc.load_psopt()
    cand = tc.common_candidates(b, p)
    bad = tc.degenerate_aus()                        # compute QC filter once
    filtered = tc.qc_filter(cand, bad_aus=bad)
    print(f"[V4] N={len(b)} candidates={len(cand)} filtered={len(filtered)}")

    # ---- (A) bootstrap re-selection frequency ----
    rng = np.random.default_rng(SEED)
    feat_hits = Counter(); au_hits = Counter(); n_ok = 0
    for _ in range(N_BOOT):
        bb = b.iloc[rng.integers(0, len(b), len(b))].reset_index(drop=True)
        top3, _aus, _rk = tc.symmetric_directional_select(bb, filtered, k=3, prefiltered=True)
        if not top3:
            continue
        n_ok += 1
        for f in top3:
            feat_hits[f] += 1
            au_hits[tc.feature_au(f)] += 1
    freq_feat = {f: feat_hits.get(f, 0) / n_ok for f in FEATS}
    top_feats = pd.Series(feat_hits).sort_values(ascending=False).head(10) / n_ok
    top_aus = pd.Series(au_hits).sort_values(ascending=False).head(8) / n_ok
    print(f"[V4-A] {n_ok} valid bootstraps. Primary-feature re-selection into top-3:")
    for f in FEATS:
        print(f"        {f[-30:]:30s}: {freq_feat[f]:.2f}")
    print(f"        AU-channel top-3 frequency: {dict(top_aus.round(2))}")
    pd.DataFrame({"feature": list(feat_hits), "topk_freq": [feat_hits[k]/n_ok for k in feat_hits]}).sort_values("topk_freq", ascending=False).to_csv(OUT / "v4_bootstrap_feature_freq.csv", index=False)
    pd.DataFrame({"AU": list(au_hits), "topk_freq": [au_hits[k]/n_ok for k in au_hits]}).sort_values("topk_freq", ascending=False).to_csv(OUT / "v4_bootstrap_AU_freq.csv", index=False)

    # ---- (B) threshold sensitivity (full data) ----
    sens_rows = []
    for qc in [0.05, 0.10, 0.15]:
        badq = tc.degenerate_aus(thresh=qc)
        fl = tc.qc_filter(cand, bad_aus=badq)
        pool, _, _ = tc.symmetric_directional_select(b, fl, k=3, prefiltered=True)
        sens_rows.append({"param": f"QC={qc}", "n_dropped_AU": len(badq), "top3_AUs": [tc.feature_au(x) for x in pool], "top3": ";".join(pool)})
    for kk in [2, 3, 4]:
        pool, _, _ = tc.symmetric_directional_select(b, filtered, k=kk, prefiltered=True)
        sens_rows.append({"param": f"K={kk}", "n_dropped_AU": len(bad), "top3_AUs": [tc.feature_au(x) for x in pool], "top3": ";".join(pool)})
    sdf = pd.DataFrame(sens_rows); sdf.to_csv(OUT / "v4_threshold_sensitivity.csv", index=False)
    print("\n[V4-B] threshold sensitivity (top-3 AUs):")
    for _, r in sdf.iterrows():
        print(f"        {r['param']:12s} -> {r['top3_AUs']}")

    # figure
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    ax = axes[0]
    tf = top_feats.sort_values()
    labs = [f"{tc.feature_au(f)}:{f.split('_')[1]}..{f.split('_')[-2]}" for f in tf.index]
    colors = ["#2E7D32" if f in FEATS else "#B0B0B0" for f in tf.index]
    ax.barh(range(len(tf)), tf.values, color=colors)
    ax.set_yticks(range(len(tf))); ax.set_yticklabels(labs, fontsize=7)
    ax.set_xlabel("bootstrap top-3 re-selection frequency"); ax.set_title(f"V4-A Feature stability ({n_ok} bootstraps)\ngreen = primary top-3")
    ax = axes[1]
    ta = top_aus.sort_values()
    colors2 = ["#2E7D32" if a in PRIMARY_AUS else "#B0B0B0" for a in ta.index]
    ax.barh(range(len(ta)), ta.values, color=colors2)
    ax.set_yticks(range(len(ta))); ax.set_yticklabels(ta.index)
    ax.set_xlabel("bootstrap top-3 frequency (AU channel)"); ax.set_title("V4-A AU-channel stability\ngreen = AU17/AU10")
    plt.suptitle("V4 -- Feature-selection stability (BREATHE bootstrap)")
    plt.tight_layout(); plt.savefig(OUT / "V4_selection_stability.png", dpi=200); plt.close()
    print(f"Outputs -> {OUT}")


if __name__ == "__main__":
    main()
