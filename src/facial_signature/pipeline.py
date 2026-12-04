"""The primary FSS analysis, factored into one function per reported stage.

This module holds the computation that produces every primary number in the
paper. It was factored out of a single script; the arithmetic, the ordering of
operations, and the seeding are unchanged, so each stage reproduces its
published values exactly. ``tests/test_expected_outputs.py`` asserts this.

Stage map
---------
:func:`develop_fixed_signature`
    Fixed-signature BREATHE evaluation and the locked probability link.
:func:`nested_loso_fss`
    Nested leave-one-subject-out development, re-deriving features, directions
    and standardisation inside every training fold.
:func:`external_validation`
    PSOPT frozen (primary) and recalibrated (sensitivity) validation.
:func:`early_course`
    First-25%, first-50% and full-course analyses, with features rebuilt from
    window-level data for each interval.
:func:`permutation_tests`
    Internal full-pipeline null (selection re-run under permutation) and
    external conditional null.

Every stage returns plain dictionaries; writing them out is the caller's job.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from sklearn.metrics import brier_score_loss, roc_auc_score

from facial_signature import core as tc
from facial_signature.feature_construction import normalize_subject_id as norm

SEED = 42
N_PERM = 1000
N_BOOT = 2000
#: Fractions of the training course used by the early-course analyses.
INTERVALS: tuple[tuple[float, str], ...] = (
    (0.25, "first 25%"), (0.50, "first 50%"), (1.00, "full course"),
)


# --------------------------------------------------------------------- helpers
def bootstrap_auroc_ci(y: np.ndarray, score: np.ndarray, *,
                       n_boot: int = N_BOOT, seed: int = SEED) -> tuple[float, float]:
    """Percentile bootstrap 95% CI for AUROC. Seeded, so order-independent."""
    rng = np.random.default_rng(seed)
    out: list[float] = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) > 1:
            out.append(roc_auc_score(y[i], score[i]))
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def calibration(y: np.ndarray, prob: np.ndarray) -> tuple[float, float, float]:
    """Calibration slope, calibration intercept, and Brier score."""
    eps = 1e-6
    prob = np.clip(prob, eps, 1 - eps)
    logit = np.log(prob / (1 - prob))
    model = sm.Logit(y, sm.add_constant(logit)).fit(disp=0)
    return float(model.params[1]), float(model.params[0]), float(brier_score_loss(y, prob))


@dataclass
class Cohorts:
    """Prepared development and validation data, shared by every stage."""

    features: list[str]
    directions: dict[str, int]
    breathe_raw: pd.DataFrame
    psopt_raw: pd.DataFrame
    eligible: list[str]
    dev: pd.DataFrame
    ext: pd.DataFrame
    y_dev: np.ndarray
    y_ext: np.ndarray
    ef_dev: np.ndarray
    ef_ext: np.ndarray
    X: np.ndarray = field(repr=False)
    au: np.ndarray = field(repr=False)

    @property
    def n_dev(self) -> int:
        return len(self.dev)

    def fss(self, df: pd.DataFrame, mu, sd) -> np.ndarray:
        """FSS for ``df`` under the given standardisation parameters."""
        return tc.facial_signature_score(
            df, feats=self.features, mu=mu, sd=sd, directions=self.directions
        ).to_numpy()

    def dev_scaling(self):
        """Development-cohort standardisation parameters (used for frozen validation)."""
        X = self.dev[self.features].apply(pd.to_numeric, errors="coerce")
        X = X.fillna(X.median())
        return X.mean(), X.std().replace(0, 1)

    def ext_scaling(self):
        """External predictor-only standardisation (the recalibration sensitivity analysis).

        Estimated from the PSOPT predictor distribution alone. No outcome
        information enters, so this remains an external validation.
        """
        X = self.ext[self.features].apply(pd.to_numeric, errors="coerce")
        X = X.fillna(X.median())
        return X.mean(), X.std().replace(0, 1)


def load_cohorts() -> Cohorts:
    """Load both cohorts, apply quality control, and restrict to complete cases."""
    F, D = tc.PRIMARY_TOP3, tc.PRIMARY_DIRECTIONS
    b = tc.load_breathe()
    p = tc.load_psopt()
    eligible = tc.qc_filter(tc.common_candidates(b, p))
    dev = b.dropna(subset=list(F) + ["ef_change", "ef_responder"]).reset_index(drop=True)
    ext = p.dropna(subset=list(F) + ["ef_change", "ef_responder"]).reset_index(drop=True)
    X = dev[eligible].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    return Cohorts(
        features=list(F), directions=dict(D), breathe_raw=b, psopt_raw=p,
        eligible=list(eligible), dev=dev, ext=ext,
        y_dev=dev["ef_responder"].astype(int).to_numpy(),
        y_ext=ext["ef_responder"].astype(int).to_numpy(),
        ef_dev=pd.to_numeric(dev["ef_change"], errors="coerce").to_numpy(),
        ef_ext=pd.to_numeric(ext["ef_change"], errors="coerce").to_numpy(),
        X=X, au=np.array([tc.feature_au(f) for f in eligible]),
    )


# ------------------------------------------------------- the selection cascade
def make_selector(c: Cohorts) -> Callable[[np.ndarray, np.ndarray], tuple[list[int], list[float]]]:
    """Return a selector implementing the full outcome-informed cascade.

    The returned function performs, using only the rows in ``mask``:
    Spearman screen at p<0.05 -> per-AU deduplication by largest
    |biweight midcorrelation| -> top-3 by |biweight midcorrelation| subject to a
    bidirectional-coverage constraint. It is outcome-informed, which is why the
    nested cross-validation and the internal permutation null both call it
    inside each fold / each permutation rather than once up front.
    """
    return make_selector_from(c.X, c.au)


def make_selector_from(X: np.ndarray, au: np.ndarray):
    """The same cascade as :func:`make_selector`, over an arbitrary feature matrix.

    ``X`` is participants x eligible features and ``au`` the action unit of each
    column. Used when the analysis sample is a subset of the development cohort
    (e.g. complete cases for a covariate model in the incremental analyses).
    """

    def select_on(mask: np.ndarray, ef_change: np.ndarray) -> tuple[list[int], list[float]]:
        Xs = X[mask]
        ys = ef_change[mask]
        dfree = mask.sum() - 2
        Rs = np.apply_along_axis(stats.rankdata, 0, Xs)
        Rsc = Rs - Rs.mean(0)
        Rsn = np.sqrt((Rsc ** 2).sum(0))
        ry = stats.rankdata(ys)
        ryc = ry - ry.mean()
        ryn = np.sqrt((ryc ** 2).sum())
        sr = (Rsc.T @ ryc) / (Rsn * ryn)
        with np.errstate(divide="ignore", invalid="ignore"):
            ts = sr * np.sqrt(dfree / (1 - sr ** 2))
        sp = 2 * stats.t.sf(np.abs(ts), dfree)
        idx = np.where((sp < 0.05) & np.isfinite(sr))[0]
        if len(idx) == 0:
            return [], []
        order = idx[np.argsort(-np.abs(sr[idx]))]
        rr = [(i, au[i], np.sign(sr[i]),
               abs(tc.biweight_midcorr(pd.Series(Xs[:, i]), pd.Series(ys))))
              for i in order]
        bd = pd.DataFrame(rr, columns=["i", "au", "sign", "abs_b"])
        best = bd.sort_values("abs_b", ascending=False).drop_duplicates("au").reset_index(drop=True)
        rk = best.sort_values("abs_b", ascending=False).reset_index(drop=True)
        top = rk.head(3).copy()
        if top["sign"].nunique() < 2:
            miss = rk[rk["sign"] == -top["sign"].iloc[0]]
            if len(miss):
                top = pd.concat([top.iloc[:-1], miss.head(1)])
        return top["i"].astype(int).tolist(), top["sign"].tolist()

    return select_on


# ------------------------------------------------------------------- stage (1)
def nested_loso_fss(c: Cohorts) -> tuple[dict[str, Any], np.ndarray]:
    """Nested LOSO: features, directions and scaling all re-derived per fold."""
    select_on = make_selector(c)
    n = c.n_dev
    fss = np.full(n, np.nan)
    for i in range(n):
        tr = np.ones(n, bool)
        tr[i] = False
        cols, signs = select_on(tr, c.ef_dev)
        if not cols:
            continue
        Xt = c.X[tr][:, cols]
        mu, sd = Xt.mean(0), Xt.std(0)
        sd[sd == 0] = 1
        fss[i] = float(np.mean(np.array(signs) * ((c.X[i, cols] - mu) / sd)))
    ok = ~np.isnan(fss)
    if (~ok).any():
        print(f"    [nested] {int((~ok).sum())} fold(s) yielded no surviving feature "
              f"and are excluded from the nested estimate (n={int(ok.sum())}).")
    auc = roc_auc_score(c.y_dev[ok], fss[ok])
    lo, hi = bootstrap_auroc_ci(c.y_dev[ok], fss[ok])
    rho, p = stats.spearmanr(fss[ok], c.ef_dev[ok])
    return dict(
        analysis="BREATHE nested LOSO (FSS)", n=int(ok.sum()),
        status="features+directions+scaling re-derived per fold",
        auroc=round(auc, 3), ci=f"{lo:.2f}-{hi:.2f}", rho=round(rho, 3),
        rho_p=f"{p:.3g}", brier="", slope="", intercept="",
    ), fss


# ------------------------------------------------------------------- stage (2)
def develop_fixed_signature(c: Cohorts):
    """Fixed-signature BREATHE evaluation and the locked probability link.

    Returns ``(row, fss, link)``. ``link`` is the two-parameter development-fitted
    logistic link used for probability estimation and calibration only.
    """
    mu, sd = c.dev_scaling()
    fss = c.fss(c.dev, mu, sd)
    auc = roc_auc_score(c.y_dev, fss)
    lo, hi = bootstrap_auroc_ci(c.y_dev, fss)
    rho, p = stats.spearmanr(fss, c.ef_dev)
    link = sm.Logit(c.y_dev, sm.add_constant(fss)).fit(disp=0)
    prob = link.predict(sm.add_constant(fss))
    row = dict(
        analysis="BREATHE fixed-signature (FSS)", n=len(c.y_dev),
        status="features fixed; scaling from development",
        auroc=round(auc, 3), ci=f"{lo:.2f}-{hi:.2f}", rho=round(rho, 3),
        rho_p=f"{p:.3g}", brier=round(brier_score_loss(c.y_dev, prob), 3),
        slope="1.00 (by construction)", intercept="0.00 (by construction)",
    )
    return row, fss, link


# ------------------------------------------------------------------- stage (3)
def external_validation(c: Cohorts, link) -> list[dict[str, Any]]:
    """PSOPT frozen (primary) and recalibrated (sensitivity) validation.

    Frozen applies the development standardisation unchanged. Recalibrated
    re-estimates the standardisation from the external predictor distribution
    alone; no PSOPT outcome information is used in either case.
    """
    mu_b, sd_b = c.dev_scaling()
    mu_p, sd_p = c.ext_scaling()
    rows = []
    for name, mu, sd in [("PSOPT frozen (FSS)", mu_b, sd_b),
                         ("PSOPT recalibrated (FSS)", mu_p, sd_p)]:
        fss = c.fss(c.ext, mu, sd)
        auc = roc_auc_score(c.y_ext, fss)
        lo, hi = bootstrap_auroc_ci(c.y_ext, fss)
        rho, p = stats.spearmanr(fss, c.ef_ext)
        prob = link.predict(sm.add_constant(fss))
        slope, intercept, brier = calibration(c.y_ext, prob)
        rows.append(dict(
            analysis=name, n=len(c.y_ext),
            status=("locked FSS formula + locked link; frozen standardisation"
                    if "frozen" in name else
                    "locked FSS formula + locked link; standardisation "
                    "re-estimated (outcome-independent)"),
            auroc=round(auc, 3), ci=f"{lo:.2f}-{hi:.2f}", rho=round(rho, 3),
            rho_p=f"{p:.3f}", brier=round(brier, 3),
            slope=round(slope, 2), intercept=round(intercept, 2),
        ))
    return rows


# ------------------------------------------------------------------- stage (4)
def early_course(c: Cohorts, *, cut_breathe, sig_breathe,
                 cut_psopt, sig_psopt, merge_psopt) -> list[dict[str, Any]]:
    """First-25%, first-50% and full-course analyses.

    Features are REBUILT from window-level data for each interval. This is a
    different construction from the precomputed participant-level table used by
    the primary analysis, and it yields a different sample size (BREATHE full
    course n=88 versus n=87 for the primary fixed-signature analysis). The two
    are distinct estimates of the same quantity, not a discrepancy.
    """
    F = c.features
    bw, pw = tc._prep_breathe_windows(), tc._prep_psopt_windows()
    lb = c.breathe_raw.copy()
    lb["subject_id"] = norm(lb["subject_id"].astype(str))
    rows = []
    for frac, label in INTERVALS:
        s = sig_breathe(cut_breathe(bw, "pct", frac))
        s["subject_id"] = norm(s["subject_id"].astype(str))
        dd = (s[["subject_id"] + F]
              .merge(lb[["subject_id", "ef_responder", "ef_change"]],
                     on="subject_id", how="inner")
              .dropna(subset=F + ["ef_responder", "ef_change"])
              .reset_index(drop=True))
        Xi = dd[F].apply(pd.to_numeric, errors="coerce")
        Xi = Xi.fillna(Xi.median())
        fss = c.fss(dd, Xi.mean(), Xi.std().replace(0, 1))
        y = dd["ef_responder"].astype(int).to_numpy()
        auc = roc_auc_score(y, fss)
        lo, hi = bootstrap_auroc_ci(y, fss)
        rho, p = stats.spearmanr(fss, pd.to_numeric(dd["ef_change"], errors="coerce"))
        rows.append(dict(
            analysis=f"BREATHE {label} (FSS)", n=len(dd),
            status="interval-rebuilt features; internal",
            auroc=round(auc, 3), ci=f"{lo:.2f}-{hi:.2f}", rho=round(rho, 3),
            rho_p=f"{p:.3g}", brier="", slope="", intercept="",
        ))
    for frac, label in INTERVALS[:2]:
        ps = (merge_psopt(sig_psopt(cut_psopt(pw, "pct", frac)))
              .dropna(subset=F + ["ef_responder", "ef_change"]).reset_index(drop=True))
        Xi = ps[F].apply(pd.to_numeric, errors="coerce")
        Xi = Xi.fillna(Xi.median())
        fss = c.fss(ps, Xi.mean(), Xi.std().replace(0, 1))
        y = ps["ef_responder"].astype(int).to_numpy()
        auc = roc_auc_score(y, fss)
        lo, hi = bootstrap_auroc_ci(y, fss)
        rho, p = stats.spearmanr(fss, pd.to_numeric(ps["ef_change"], errors="coerce"))
        rows.append(dict(
            analysis=f"PSOPT {label} (FSS, recalibrated)", n=len(ps),
            status="interval-rebuilt; outcome-independent recalibration",
            auroc=round(auc, 3), ci=f"{lo:.2f}-{hi:.2f}", rho=round(rho, 3),
            rho_p=f"{p:.3f}", brier="", slope="", intercept="",
        ))
    return rows


# ------------------------------------------------------------------- stage (5)
def permutation_tests(c: Cohorts, *, n_perm: int = N_PERM):
    """Internal full-pipeline and external conditional permutation tests.

    The internal null permutes the outcome and re-runs the ENTIRE pipeline
    including feature selection, so it accounts for selection optimism. The
    external null is conditional on the locked signature. Both are one-sided.
    """
    select_on = make_selector(c)
    n = c.n_dev
    X = c.X

    def fss_auc(cols: Sequence[int], signs: Sequence[float], y: np.ndarray) -> float:
        Xc = X[:, cols]
        mu, sd = Xc.mean(0), Xc.std(0)
        sd[sd == 0] = 1
        return roc_auc_score(y, ((Xc - mu) / sd * np.array(signs)).mean(1))

    allm = np.ones(n, bool)
    cols, signs = select_on(allm, c.ef_dev)
    obs_int = fss_auc(cols, signs, c.y_dev)
    rng = np.random.default_rng(SEED)
    null_int = []
    for _ in range(n_perm):
        pm = rng.permutation(n)
        c_, s_ = select_on(allm, c.ef_dev[pm])
        null_int.append(fss_auc(c_, s_, c.y_dev[pm]) if c_ else 0.5)
    null_int = np.array(null_int)
    p_int = (1 + np.sum(null_int >= obs_int)) / (n_perm + 1)

    mu_b, sd_b = c.dev_scaling()
    fss_frozen = c.fss(c.ext, mu_b, sd_b)
    obs_ext = roc_auc_score(c.y_ext, fss_frozen)
    rng2 = np.random.default_rng(SEED + 1)
    null_ext = []
    for _ in range(n_perm):
        yp = rng2.permutation(c.y_ext)
        if len(np.unique(yp)) > 1:
            null_ext.append(roc_auc_score(yp, fss_frozen))
    null_ext = np.array(null_ext)
    p_ext = (1 + np.sum(null_ext >= obs_ext)) / (len(null_ext) + 1)

    summary = [
        dict(test="internal_full_pipeline_FSS", observed=obs_int,
             null_mean=float(null_int.mean()), p=p_int, n_perm=n_perm),
        dict(test="external_frozen_FSS", observed=obs_ext,
             null_mean=float(null_ext.mean()), p=p_ext, n_perm=len(null_ext)),
    ]
    return summary, null_int, null_ext


#: Canonical row order of results/final_metrics/fss_primary_results.csv.
RESULT_ORDER = (
    "BREATHE nested LOSO (FSS)",
    "BREATHE fixed-signature (FSS)",
    "PSOPT frozen (FSS)",
    "PSOPT recalibrated (FSS)",
    "BREATHE first 25% (FSS)",
    "BREATHE first 50% (FSS)",
    "BREATHE full course (FSS)",
    "PSOPT first 25% (FSS, recalibrated)",
    "PSOPT first 50% (FSS, recalibrated)",
)


def collect_results(stage_rows: dict[str, list[dict[str, Any]]]) -> pd.DataFrame:
    """Assemble stage outputs into the published row order."""
    flat = [r for rows in stage_rows.values() for r in rows]
    by_name = {r["analysis"]: r for r in flat}
    ordered = [by_name[k] for k in RESULT_ORDER if k in by_name]
    ordered += [r for r in flat if r["analysis"] not in RESULT_ORDER]
    return pd.DataFrame(ordered)
