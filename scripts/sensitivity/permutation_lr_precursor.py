#!/usr/bin/env python3
"""
V1 -- Permutation significance of the primary top-3 model AUROC.
  Internal: BREATHE LOSO AUROC vs label-shuffle null (shuffle ef_responder,
            recompute full LOSO AUROC).
  External: BREATHE->PSOPT transfer AUROC vs null from shuffling the BREATHE
            training labels, refitting, and applying to PSOPT (tests the whole
            develop->transfer pipeline).
"""

# --- release runtime preamble (added during publication packaging) -------------
from facial_signature.runtime import start_run
_RUN = start_run(__file__)
# ------------------------------------------------------------------------------

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from facial_signature import core as tc

from facial_signature.paths import ROOT  # resolves label/, data/, analysis_outputs/
OUT = ROOT / "analysis_outputs/V1_permutation"; OUT.mkdir(parents=True, exist_ok=True)
FEATS = tc.PRIMARY_TOP3
N_PERM_INT = 1000
N_PERM_EXT = 2000
SEED = 42


def main():
    b = tc.load_breathe().dropna(subset=FEATS + ["ef_responder", "ef_change"]).reset_index(drop=True)
    p = tc.load_psopt().dropna(subset=FEATS + ["ef_responder", "ef_change"]).reset_index(drop=True)
    rng = np.random.default_rng(SEED)

    # ---- internal LOSO permutation ----
    obs_int, _ = tc.loso_classify(b, FEATS)
    null_int = []
    for _ in range(N_PERM_INT):
        bp = b.copy(); bp["ef_responder"] = rng.permutation(b["ef_responder"].to_numpy())
        a, _ = tc.loso_classify(bp, FEATS)
        null_int.append(a)
    null_int = np.array(null_int)
    p_int = (1 + (null_int >= obs_int).sum()) / (len(null_int) + 1)
    print(f"[V1 internal] observed LOSO AUROC={obs_int:.3f} | null mean={null_int.mean():.3f} | permutation p={p_int:.4f}")

    # ---- external transfer permutation (shuffle BREATHE train labels, refit, apply to PSOPT) ----
    imp_b, mu_b, sd_b, Xb = tc._zfit(b, FEATS)
    _, _, _, Xp = tc._zfit(p, FEATS)
    yb = b["ef_responder"].astype(int).to_numpy(); yp = p["ef_responder"].astype(int).to_numpy()
    lr = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000, random_state=SEED).fit(Xb, yb)
    obs_ext = roc_auc_score(yp, lr.predict_proba(Xp)[:, 1])
    null_ext = []
    for _ in range(N_PERM_EXT):
        ybp = rng.permutation(yb)
        if len(np.unique(ybp)) < 2:
            continue
        lrp = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000, random_state=SEED).fit(Xb, ybp)
        null_ext.append(roc_auc_score(yp, lrp.predict_proba(Xp)[:, 1]))
    null_ext = np.array(null_ext)
    p_ext = (1 + (null_ext >= obs_ext).sum()) / (len(null_ext) + 1)
    print(f"[V1 external] observed transfer AUROC={obs_ext:.3f} | null mean={null_ext.mean():.3f} | permutation p={p_ext:.4f}")

    pd.DataFrame([{"level": "internal_LOSO", "observed_auroc": obs_int, "null_mean": null_int.mean(), "perm_p": p_int, "n_perm": len(null_int)},
                 {"level": "external_transfer", "observed_auroc": obs_ext, "null_mean": null_ext.mean(), "perm_p": p_ext, "n_perm": len(null_ext)}]).to_csv(OUT / "v1_permutation.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, null, obs, pp, title in [(axes[0], null_int, obs_int, p_int, "Internal (BREATHE LOSO)"),
                                     (axes[1], null_ext, obs_ext, p_ext, "External (BREATHE→PSOPT)")]:
        ax.hist(null, bins=40, color="#B0B0B0", alpha=0.8)
        ax.axvline(obs, color="#C44E52", lw=2, label=f"observed {obs:.3f}")
        ax.axvline(0.5, color="gray", ls="--", lw=1)
        ax.set_xlabel("AUROC under label permutation"); ax.set_title(f"{title}\nperm p={pp:.4f}"); ax.legend()
    plt.suptitle("V1 -- Permutation significance of primary top-3 AUROC")
    plt.tight_layout(); plt.savefig(OUT / "V1_permutation.png", dpi=200); plt.close()
    print(f"Outputs -> {OUT}")


if __name__ == "__main__":
    main()
