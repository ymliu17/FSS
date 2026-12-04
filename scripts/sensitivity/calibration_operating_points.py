#!/usr/bin/env python3
"""
V2 -- Calibration + operating characteristics of the primary top-3 model.
  Internal: BREATHE LOSO held-out probabilities.
  External: BREATHE-fit model applied to PSOPT.
Reports calibration curve + Brier score, and at (a) threshold 0.5 and
(b) Youden-optimal threshold: sensitivity, specificity, PPV, NPV, accuracy.
"""

# --- release runtime preamble (added during publication packaging) -------------
from facial_signature.runtime import start_run
_RUN = start_run(__file__)
# ------------------------------------------------------------------------------

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve, brier_score_loss
from sklearn.calibration import calibration_curve
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from facial_signature import core as tc

from facial_signature.paths import ROOT  # resolves label/, data/, analysis_outputs/
OUT = ROOT / "analysis_outputs/V2_calibration_operating"; OUT.mkdir(parents=True, exist_ok=True)
FEATS = tc.PRIMARY_TOP3


def opchar(y, prob, thr):
    pred = (prob >= thr).astype(int)
    tp = ((pred == 1) & (y == 1)).sum(); tn = ((pred == 0) & (y == 0)).sum()
    fp = ((pred == 1) & (y == 0)).sum(); fn = ((pred == 0) & (y == 1)).sum()
    sens = tp / (tp + fn) if (tp + fn) else np.nan
    spec = tn / (tn + fp) if (tn + fp) else np.nan
    ppv = tp / (tp + fp) if (tp + fp) else np.nan
    npv = tn / (tn + fn) if (tn + fn) else np.nan
    acc = (tp + tn) / len(y)
    return {"threshold": thr, "sensitivity": sens, "specificity": spec, "PPV": ppv, "NPV": npv, "accuracy": acc}


def youden_thr(y, prob):
    fpr, tpr, thr = roc_curve(y, prob)
    j = tpr - fpr
    return thr[np.argmax(j)]


def get_probs():
    b = tc.load_breathe().dropna(subset=FEATS + ["ef_responder", "ef_change"]).reset_index(drop=True)
    p = tc.load_psopt().dropna(subset=FEATS + ["ef_responder", "ef_change"]).reset_index(drop=True)
    # internal LOSO probs
    ip = tc.loso_probs(b, FEATS, "ef_responder")
    yi, pi = ip["y_true"].to_numpy(), ip["prob"].to_numpy()
    # external: fit BREATHE, apply PSOPT (per-cohort z)
    imp, mu, sd, Xb = tc._zfit(b, FEATS); _, _, _, Xp = tc._zfit(p, FEATS)
    lr = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000, random_state=42).fit(Xb, b["ef_responder"].astype(int))
    ye, pe = p["ef_responder"].astype(int).to_numpy(), lr.predict_proba(Xp)[:, 1]
    return (yi, pi), (ye, pe)


def main():
    (yi, pi), (ye, pe) = get_probs()
    rows = []
    for name, (y, pr) in [("internal_BREATHE_LOSO", (yi, pi)), ("external_PSOPT", (ye, pe))]:
        auc = roc_auc_score(y, pr); brier = brier_score_loss(y, pr)
        yt = youden_thr(y, pr)
        for thr, lab in [(0.5, "thr=0.5"), (yt, "Youden")]:
            oc = opchar(y, pr, thr); oc.update({"cohort": name, "which": lab, "auroc": auc, "brier": brier, "n": len(y), "prevalence": y.mean()})
            rows.append(oc)
        print(f"[V2 {name}] AUROC={auc:.3f} Brier={brier:.3f} prev={y.mean():.2f}")
        for thr, lab in [(0.5, "thr=0.5"), (yt, "Youden")]:
            oc = opchar(y, pr, thr)
            print(f"    {lab:8s} thr={thr:.2f}: sens={oc['sensitivity']:.2f} spec={oc['specificity']:.2f} "
                  f"PPV={oc['PPV']:.2f} NPV={oc['NPV']:.2f} acc={oc['accuracy']:.2f}")
    pd.DataFrame(rows).to_csv(OUT / "v2_operating_characteristics.csv", index=False)

    # figure: calibration curves (both) + operating-characteristic table-ish bars
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    ax = axes[0]
    for name, (y, pr), c in [("internal (BREATHE LOSO)", (yi, pi), "#4C72B0"), ("external (PSOPT)", (ye, pe), "#DD8452")]:
        nb = 5 if len(y) < 60 else 8
        frac_pos, mean_pred = calibration_curve(y, pr, n_bins=nb, strategy="quantile")
        ax.plot(mean_pred, frac_pos, "o-", color=c, label=f"{name} (Brier={brier_score_loss(y, pr):.3f})")
    ax.plot([0, 1], [0, 1], "--", color="gray", lw=1, label="perfect")
    ax.set_xlabel("mean predicted probability"); ax.set_ylabel("observed responder fraction")
    ax.set_title("V2 Calibration"); ax.legend(fontsize=8)

    ax = axes[1]
    dsum = pd.DataFrame(rows)
    yv = dsum[dsum["which"] == "Youden"].set_index("cohort")
    metrics = ["sensitivity", "specificity", "PPV", "NPV"]
    x = np.arange(len(metrics)); w = 0.38
    ax.bar(x - w/2, yv.loc["internal_BREATHE_LOSO", metrics].astype(float), w, color="#4C72B0", label="internal")
    ax.bar(x + w/2, yv.loc["external_PSOPT", metrics].astype(float), w, color="#DD8452", label="external")
    ax.set_xticks(x); ax.set_xticklabels(metrics); ax.set_ylim(0, 1)
    ax.set_ylabel("value (Youden threshold)"); ax.set_title("V2 Operating characteristics"); ax.legend()
    plt.suptitle("V2 -- Calibration & operating characteristics (primary top-3)")
    plt.tight_layout(); plt.savefig(OUT / "V2_calibration_operating.png", dpi=200); plt.close()
    print(f"Outputs -> {OUT}")


if __name__ == "__main__":
    main()
