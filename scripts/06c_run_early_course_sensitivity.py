#!/usr/bin/env python3
"""Stage 6c -- early-course sample composition, de novo early model, course-length matching.

Interval-reconstruction pipeline (features rebuilt from window-level data), as in stage 06.

  Table S9A  sessions actually contributing at each interval (participants retained)
  Table S9B  participants excluded at shorter intervals versus those retained
             (reference: BREATHE full-course interval sample; Mann-Whitney U / Fisher exact)
  Table S9C  the locked signature reconstructed early versus a DE NOVO early model: every
             candidate feature is rebuilt from the first 25% / 50% of sessions, the complete
             nested selection cascade is re-run on early data, and the resulting early signature
             is then locked and applied to PSOPT (frozen = BREATHE-early scaling; recalibrated)
  Table S10  PSOPT restricted to its first 8 sessions, or 8 evenly spaced sessions, to match the
             BREATHE course length (recalibrated; frozen = BREATHE full-course interval scaling)

No PSOPT outcome is used for any selection or scaling. About 5 minutes (two nested LOSO runs).

Usage
-----
    python scripts/06c_run_early_course_sensitivity.py --config config/paths.yaml
"""

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

from facial_signature.runtime import start_run
from facial_signature.paths import ROOT, legacy
from facial_signature import core as tc
from facial_signature import pipeline as pl
from facial_signature import participants as pt
from facial_signature.feature_construction import normalize_subject_id as norm
from facial_signature.config import output_root

_RUN = start_run(__file__)
OUT = output_root() / "supplement"
OUT.mkdir(parents=True, exist_ok=True)
D2 = legacy("D2_early_session")
E1 = legacy("E1_external_psopt")
F, DIRS = list(tc.PRIMARY_TOP3), dict(tc.PRIMARY_DIRECTIONS)


# ----------------------------------------------------------------- helpers
def fss_scaled(df, ref, feats=F, dirs=None):
    X = ref[feats].apply(pd.to_numeric, errors="coerce")
    X = X.fillna(X.median())
    return tc.facial_signature_score(df, feats=feats, mu=X.mean(), sd=X.std().replace(0, 1),
                                     directions=dirs or DIRS).to_numpy()


def report(tag, df, s, rows):
    y = df["ef_responder"].astype(int).to_numpy()
    a = roc_auc_score(y, s)
    lo, hi = pl.bootstrap_auroc_ci(y, s)
    r, p = stats.spearmanr(s, pd.to_numeric(df["ef_change"]))
    print(f"  {tag:62s} n={len(df):2d} AUROC={a:.3f} [{lo:.2f}-{hi:.2f}] rho={r:+.3f}")
    row = dict(analysis=tag, n=len(df), auroc=a, lo=lo, hi=hi, rho=r, rho_p=p)
    rows.append(row)
    return row


def sig_all_candidates(win):
    """Every candidate feature (the full window-feature list) rebuilt from the given windows."""
    win = win.sort_values(["subject_id", "session_number", "task_idx", "window_idx_in_task"])
    sess = pd.DataFrame([tc.session_stats(g, tc.WF) for _, g in win.groupby(["subject_id", "session_number"])])
    cols = [k for k in sess.columns if k not in ("subject_id", "session_number")]
    return pd.DataFrame([tc.subject_stats(g, cols) for _, g in sess.groupby("subject_id")])


def nested_fss(df, feats, ych):
    """Out-of-fold FSS with selection, signs and scaling re-derived in every LOSO fold."""
    X = df[feats].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    au = np.array([tc.feature_au(f) for f in feats])
    select = pl.make_selector_from(X, au)
    n = len(df)
    out, chosen = np.full(n, np.nan), []
    for i in range(n):
        tr = np.ones(n, bool)
        tr[i] = False
        cols, signs = select(tr, ych)
        if not cols:
            continue
        Xt = X[tr][:, cols]
        mu, sd = Xt.mean(0), Xt.std(0)
        sd[sd == 0] = 1
        out[i] = float(np.mean(np.array(signs) * ((X[i, cols] - mu) / sd)))
        chosen.append(tuple(sorted(au[c] for c in cols)))
    return out, chosen, select


def even8(win):
    keep = []
    for _, g in win.groupby("subject_id"):
        ss = np.sort(g["session_number"].dropna().unique())
        pick = ss[np.unique(np.round(np.linspace(0, len(ss) - 1, min(8, len(ss)))).astype(int))]
        keep.append(g[g["session_number"].isin(pick)])
    return pd.concat(keep)


def main() -> None:
    c = pl.load_cohorts()
    lb = c.breathe_raw.copy()
    lb["subject_id"] = norm(lb["subject_id"].astype(str))
    bw, pw = tc._prep_breathe_windows(), tc._prep_psopt_windows()
    rows = []

    def breathe_interval(frac):
        s = D2.sig_from(D2.cut(bw, "pct", frac))
        s["subject_id"] = norm(s["subject_id"].astype(str))
        return s.merge(lb[["subject_id", "ef_responder", "ef_change"]], on="subject_id", how="inner")

    # ---- locked signature at each interval (published pipeline; reproduces Table S5C)
    print("Locked signature (published interval pipeline)")
    ref, pref = {}, {}
    for frac, lab in [(0.25, "25%"), (0.5, "50%"), (1.0, "full")]:
        dd = breathe_interval(frac).dropna(subset=F + ["ef_responder", "ef_change"]).reset_index(drop=True)
        ref[frac] = dd
        report(f"BREATHE {lab} locked signature (published pipeline)", dd, fss_scaled(dd, dd), rows)
    for frac, lab in [(0.25, "25%"), (0.5, "50%"), (1.0, "full")]:
        ps = E1.merge_psopt(E1.sig_from(E1.cut(pw, "pct", frac)))
        ps = ps.dropna(subset=F + ["ef_responder", "ef_change"]).reset_index(drop=True)
        pref[frac] = ps
        report(f"PSOPT {lab} locked signature, recalibrated (published pipeline)", ps, fss_scaled(ps, ps), rows)

    # ---- Table S9B: excluded vs retained
    mt = pd.read_csv(ROOT / pt.BREATHE_MASTER)
    mt["subject_id"] = norm(mt["subject_id"].astype(str))
    mg = pd.read_csv(tc.BREATHE_MERGED, low_memory=False, dtype=str)
    mg["subject_id"] = norm(mg["subject_id"].astype(str))
    first_num = lambda s: (pd.to_numeric(s, errors="coerce").dropna().iloc[0]
                           if pd.to_numeric(s, errors="coerce").notna().any() else np.nan)
    moca = mg.groupby("subject_id")["moca_total_score"].agg(first_num)
    sex = mg.groupby("subject_id")["gender_demo"].agg(first_num)
    full = ref[1.0][["subject_id", "ef_change", "ef_responder"]].merge(
        mt[["subject_id", "age", "education_years", "cognitive_status_0HC_1MCI", "randomization_arm", "ef_pre"]],
        on="subject_id", how="left")
    full["moca"] = full["subject_id"].map(moca)
    full["female"] = (full["subject_id"].map(sex) == 2).astype(float)
    full["total_sessions"] = full["subject_id"].map(bw.groupby("subject_id")["session_number"].nunique())
    LABEL = {"age": "Age, y", "female": "Female", "education_years": "Education, y", "moca": "MoCA",
             "cognitive_status_0HC_1MCI": "MCI", "ef_pre": "Baseline EF", "ef_change": "EF change",
             "ef_responder": "EF responder", "total_sessions": "Total sessions with usable video"}
    s9b = []
    for frac in (0.25, 0.5):
        kept = full["subject_id"].isin(set(ref[frac]["subject_id"]))
        k, e = full[kept], full[~kept]
        for col, kind in [("age", "c"), ("female", "b"), ("education_years", "c"), ("moca", "c"),
                          ("cognitive_status_0HC_1MCI", "b"), ("ef_pre", "c"), ("ef_change", "c"),
                          ("ef_responder", "b"), ("total_sessions", "c")]:
            a, b = k[col].dropna(), e[col].dropna()
            p = (stats.fisher_exact([[a.sum(), len(a) - a.sum()], [b.sum(), len(b) - b.sum()]])[1] if kind == "b"
                 else stats.mannwhitneyu(a, b).pvalue)
            fmt = (lambda v: f"{v.mean():.2f}") if kind == "c" else (lambda v: f"{v.mean():.0%}")
            s9b.append({"Course fraction": f"first {frac:.0%}", "Characteristic": LABEL[col],
                        "Retained": fmt(a), "Excluded": fmt(b), "P": pt.pf(p)})
    pd.DataFrame(s9b).to_csv(OUT / "TableS9B_excluded_vs_retained.csv", index=False)

    # ---- Table S9A: sessions used
    s9a = []
    for cohort, win, refd, cutter in [("BREATHE", bw, ref, D2.cut), ("PSOPT", pw, pref, E1.cut)]:
        for frac in (0.25, 0.5, 1.0):
            if cohort == "BREATHE":
                ids = set(norm(refd[frac]["subject_id"].astype(str)))
                w = cutter(win, "pct", frac)
                w = w.assign(sid=norm(w["subject_id"].astype(str)))
            else:
                ids = set(refd[frac]["subject_id"].astype(str))
                w = cutter(win, "pct", frac)
                w = w.assign(sid=w["subject_id"].astype(str))
            used = w[w["sid"].isin(ids)].groupby("sid")["session_number"].nunique()
            s9a.append({"Cohort": cohort, "Course fraction": f"{frac:.0%}", "N": len(used),
                        "Sessions used, median (IQR; range)":
                            f"{used.median():.0f} ({used.quantile(.25):.0f}-{used.quantile(.75):.0f}; "
                            f"{used.min():.0f}-{used.max():.0f})"})
    pd.DataFrame(s9a).to_csv(OUT / "TableS9A_sessions_used.csv", index=False)

    # ---- de novo early model (Table S9C)
    print("De novo early model (selection on early data only)")
    for frac in (0.25, 0.5):
        S = sig_all_candidates(D2.cut(bw, "pct", frac))
        S["subject_id"] = norm(S["subject_id"].astype(str))
        dd = S.merge(lb[["subject_id", "ef_responder", "ef_change"]], on="subject_id", how="inner")
        dd = dd.dropna(subset=["ef_responder", "ef_change"]).reset_index(drop=True)
        feats = [f for f in c.eligible if f in dd.columns and dd[f].notna().all()]
        yc = pd.to_numeric(dd["ef_change"]).to_numpy()
        y = dd["ef_responder"].astype(int).to_numpy()
        nf, chosen, select = nested_fss(dd, feats, yc)
        ok = ~np.isnan(nf)
        a = roc_auc_score(y[ok], nf[ok])
        lo, hi = pl.bootstrap_auroc_ci(y[ok], nf[ok])
        vc = pd.Series(["+".join(k) for k in chosen]).value_counts()
        rows.append(dict(analysis=f"BREATHE first {frac:.0%} de-novo nested", n=int(ok.sum()), auroc=a, lo=lo, hi=hi,
                         rho=stats.spearmanr(nf[ok], yc[ok])[0], signature=vc.index[0]))
        print(f"  BREATHE first {frac:.0%} de novo nested: n={ok.sum()} AUROC={a:.3f} modal {vc.index[0]}")
        cols, signs = select(np.ones(len(dd), bool), yc)
        ef = [feats[k] for k in cols]
        edirs = {f: int(s) for f, s in zip(ef, signs)}
        P = E1.merge_psopt(sig_all_candidates(E1.cut(pw, "pct", frac)))
        P = P.dropna(subset=ef + ["ef_responder", "ef_change"]).reset_index(drop=True)
        for mode, refdf in [("frozen (BREATHE-early scaling)", dd), ("recalibrated", P)]:
            rr = report(f"PSOPT first {frac:.0%} early signature, {mode}", P, fss_scaled(P, refdf, ef, edirs), rows)
            rr["signature"] = "+".join(f.replace("training_", "") for f in ef)

    # ---- PSOPT course-length matching (Table S10)
    print("PSOPT restricted to 8 sessions")
    bfull = ref[1.0]
    for tag, win in [("first 8 sessions", E1.cut(pw, "range", (1, 8))), ("8 evenly spaced sessions", even8(pw)),
                     ("all sessions (reference)", pw)]:
        ps = E1.merge_psopt(E1.sig_from(win)).dropna(subset=F + ["ef_responder", "ef_change"]).reset_index(drop=True)
        report(f"PSOPT {tag}, recalibrated", ps, fss_scaled(ps, ps), rows)
        report(f"PSOPT {tag}, frozen (BREATHE full-course interval scaling)", ps, fss_scaled(ps, bfull), rows)

    r = pd.DataFrame(rows)
    keep = r[r["analysis"].str.contains("de-novo|early signature|locked signature")].copy()
    s9c = pd.DataFrame({"Analysis": keep["analysis"], "N": keep["n"],
                        "AUROC (95% CI)": [pt.ci(a, lo, hi) for a, lo, hi in keep[["auroc", "lo", "hi"]].values],
                        "Spearman ρ": keep["rho"].map(lambda v: f"{v:+.2f}"),
                        "Selected features": keep.get("signature", pd.Series(index=keep.index, dtype=object))
                                                 .fillna("AU10, AU17, AU05 (locked)")})
    s9c.to_csv(OUT / "TableS9C_early_model_locked_vs_denovo.csv", index=False)
    s10 = r[r["analysis"].str.startswith("PSOPT") & r["analysis"].str.contains("sessions")]
    pd.DataFrame({"Analysis": s10["analysis"], "N": s10["n"],
                  "AUROC (95% CI)": [pt.ci(a, lo, hi) for a, lo, hi in s10[["auroc", "lo", "hi"]].values],
                  "Spearman ρ (P)": [f"{v:+.2f} ({pt.pf(p)})" for v, p in s10[["rho", "rho_p"]].values]}
                 ).to_csv(OUT / "TableS10_psopt_session_matching.csv", index=False)
    for name in ("TableS9A_sessions_used", "TableS9B_excluded_vs_retained",
                 "TableS9C_early_model_locked_vs_denovo", "TableS10_psopt_session_matching"):
        _RUN.note_output(OUT / f"{name}.csv")
        print(f"  -> {OUT / name}.csv")


if __name__ == "__main__":
    main()
