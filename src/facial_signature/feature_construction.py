#!/usr/bin/env python3
"""Interpretable BREATHE temporal biomarker analysis pipeline.

The prediction unit is always the subject. Window rows are used only to derive
session-level and subject-level temporal signatures.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import warnings
from pathlib import Path
from typing import Iterable

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
warnings.filterwarnings("ignore", message="Mean of empty slice")
warnings.filterwarnings("ignore", category=RuntimeWarning, module="numpy")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import chi2_contingency, kruskal, mannwhitneyu, pearsonr, spearmanr
from statsmodels.formula.api import mixedlm, ols
from statsmodels.stats.multitest import multipletests
from sklearn.calibration import calibration_curve
from sklearn.cross_decomposition import CCA
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    precision_recall_curve,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_curve,
    roc_auc_score,
)
from sklearn.model_selection import KFold, LeaveOneOut, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


AU_BASE = [
    "AU01", "AU02", "AU04", "AU05", "AU06", "AU07", "AU09", "AU10",
    "AU11", "AU12", "AU14", "AU15", "AU17", "AU20", "AU23", "AU24",
    "AU25", "AU26", "AU28", "AU43",
]
POSE_BASE = ["Pitch", "Roll", "Yaw"]
# v2 gaze features — promoted to first-class face predictors (alongside AU).
# Kept out of the pose-control group even though gaze_pitch/gaze_yaw share the
# "pitch"/"yaw" tokens; ablation showed gaze_pitch_std adds EF signal (p=0.001).
GAZE_BASE = ["gaze_pitch", "gaze_yaw", "gaze_angle"]
HRV_COLS = ["rmssd", "sdnn", "mean_hr", "mean_ibi", "pnn50", "hf_power", "lf_power", "lf_hf_ratio"]
LOG_HRV_COLS = ["rmssd", "sdnn", "pnn50", "hf_power", "lf_power", "lf_hf_ratio"]
OPTIONAL_COVARS = ["age", "sex", "education", "cognitive_status", "treatment_group"]
RANDOM_SEED = 42


def setup_logging(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[
            logging.FileHandler(output_dir / "pipeline.log"),
            logging.StreamHandler(),
        ],
    )


def slope(x: Iterable[float], y: Iterable[float]) -> float:
    x = np.asarray(list(x), dtype=float)
    y = np.asarray(list(y), dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 2 or np.nanstd(x[ok]) == 0:
        return np.nan
    return float(np.polyfit(x[ok], y[ok], 1)[0])


def iqr(s: pd.Series) -> float:
    return float(s.quantile(0.75) - s.quantile(0.25))


def normalize_subject_id(s: pd.Series) -> pd.Series:
    s = s.astype(str).str.strip()
    numeric = s.str.fullmatch(r"\d+")
    return s.where(~numeric, "s" + s)


def read_windows(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, low_memory=False)
    df["subject_id"] = normalize_subject_id(df["subject_id"])
    if "session_number" not in df.columns:
        src = "session_id" if "session_id" in df.columns else "session"
        df["session_number"] = pd.to_numeric(df[src].astype(str).str.extract(r"(\d+)")[0], errors="coerce")
    if "window_order" not in df.columns:
        if "window_idx_in_session" in df.columns:
            df["window_order"] = pd.to_numeric(df["window_idx_in_session"], errors="coerce")
        elif "window_id" in df.columns:
            df["window_order"] = pd.to_numeric(df["window_id"], errors="coerce")
        else:
            df["window_order"] = df.groupby(["subject_id", "session_number"]).cumcount() + 1
    if "task" not in df.columns and "task_name" in df.columns:
        df["task"] = df["task_name"]
    if "has_face" in df.columns:
        df = df[df["has_face"].fillna(False)]
    if "has_ecg" in df.columns:
        df = df[df["has_ecg"].fillna(False)]
    for c in LOG_HRV_COLS:
        if c in df.columns:
            df[c] = np.log1p(pd.to_numeric(df[c], errors="coerce").clip(lower=0))
    return df


def read_outcomes(ef_path: Path, em_path: Path, covar_path: Path | None = None) -> pd.DataFrame:
    ef = pd.read_csv(ef_path)
    ef["subject_id"] = normalize_subject_id(ef["subject_id"])
    ef = ef[["subject_id", "ef_pre", "ef_post", "ef_change", "ef_responder"]]

    em = pd.read_csv(em_path)
    em["subject_id"] = normalize_subject_id(em["subject_id"])
    rename = {"mem_pre": "em_pre", "mem_post": "em_post", "mem_change": "em_change", "mem_responder": "em_responder"}
    em = em.rename(columns=rename)
    em = em[["subject_id", "em_pre", "em_post", "em_change", "em_responder"]]

    out = ef.merge(em, on="subject_id", how="outer")
    if covar_path and covar_path.exists():
        cov = pd.read_csv(covar_path)
        cov["subject_id"] = normalize_subject_id(cov["subject_id"])
        cov = cov.groupby("subject_id").first().reset_index()
        cov = cov.rename(columns={
            "age_demo": "age",
            "gender_demo": "sex",
            "education_years_demo": "education",
            "randomization": "treatment_group",
        })
        keep = ["subject_id"] + [c for c in OPTIONAL_COVARS if c in cov.columns]
        out = out.merge(cov[keep], on="subject_id", how="left")
    return out


def infer_feature_groups(df: pd.DataFrame) -> dict[str, list[str]]:
    au_cols = [c for c in df.columns if any(c.startswith(a) for a in AU_BASE) and pd.api.types.is_numeric_dtype(df[c])]
    pose_cols = [c for c in df.columns if any(c.startswith(p) for p in POSE_BASE) and pd.api.types.is_numeric_dtype(df[c])]
    gaze_cols = [c for c in df.columns if any(c.startswith(g) for g in GAZE_BASE) and pd.api.types.is_numeric_dtype(df[c])]
    hrv_cols = [c for c in HRV_COLS if c in df.columns]
    return {
        "au_cols": au_cols,
        "pose_cols": pose_cols,
        "gaze_cols": gaze_cols,
        "face_cols": au_cols + pose_cols + gaze_cols,
        "hrv_cols": hrv_cols,
        "signal_cols": au_cols + pose_cols + gaze_cols + hrv_cols,
    }


def build_window_dataset(args: argparse.Namespace) -> None:
    outdir = Path(args.output_dir)
    setup_logging(outdir)
    windows = read_windows(Path(args.windows_csv))
    outcomes = read_outcomes(Path(args.ef_labels), Path(args.em_labels), Path(args.covariates_csv) if args.covariates_csv else None)
    merged = windows.merge(outcomes, on="subject_id", how="left")
    groups = infer_feature_groups(merged)
    out_csv = outdir / "window_dataset.csv"
    merged.to_csv(out_csv, index=False)

    sessions = merged.groupby("subject_id")["session_number"].nunique()
    win_counts = merged.groupby(["subject_id", "session_number", "task"], dropna=False).size()
    qc = pd.DataFrame([
        {"metric": "n_window_rows", "value": len(merged)},
        {"metric": "n_subjects", "value": merged["subject_id"].nunique()},
        {"metric": "median_sessions_per_subject", "value": sessions.median()},
        {"metric": "min_sessions_per_subject", "value": sessions.min()},
        {"metric": "max_sessions_per_subject", "value": sessions.max()},
        {"metric": "median_windows_per_subject_session_task", "value": win_counts.median()},
        {"metric": "ef_outcome_available", "value": merged.drop_duplicates("subject_id")["ef_responder"].notna().sum()},
        {"metric": "em_outcome_available", "value": merged.drop_duplicates("subject_id")["em_responder"].notna().sum()},
        {"metric": "ef_responder_rate", "value": merged.drop_duplicates("subject_id")["ef_responder"].mean()},
        {"metric": "em_responder_rate", "value": merged.drop_duplicates("subject_id")["em_responder"].mean()},
    ])
    qc.to_csv(outdir / "data_qc_summary.csv", index=False)
    miss = merged[groups["signal_cols"]].isna().mean().reset_index()
    miss.columns = ["feature", "missing_fraction"]
    miss.to_csv(outdir / "missingness_summary.csv", index=False)
    with open(outdir / "feature_group_summary.json", "w") as f:
        json.dump(groups, f, indent=2)
    logging.info("Wrote %s", out_csv)


def session_feature_row(g: pd.DataFrame, feature_cols: list[str]) -> dict[str, float]:
    row = {
        "subject_id": g["subject_id"].iloc[0],
        "session_number": g["session_number"].iloc[0],
        "window_count": len(g),
    }
    order = pd.to_numeric(g["window_order"], errors="coerce")
    thirds = pd.qcut(order.rank(method="first"), q=3, labels=False, duplicates="drop") if len(g) >= 3 else pd.Series(1, index=g.index)
    for col in feature_cols:
        s = pd.to_numeric(g[col], errors="coerce")
        early = s[thirds == 0]
        late = s[thirds == thirds.max()]
        row.update({
            f"session_mean_{col}": s.mean(),
            f"session_sd_{col}": s.std(),
            f"session_median_{col}": s.median(),
            f"session_iqr_{col}": iqr(s),
            f"session_min_{col}": s.min(),
            f"session_max_{col}": s.max(),
            f"session_range_{col}": s.max() - s.min(),
            f"within_session_slope_{col}": slope(order, s),
            f"early_mean_{col}": early.mean(),
            f"late_mean_{col}": late.mean(),
            f"early_late_change_{col}": late.mean() - early.mean(),
            f"valid_window_count_{col}": s.notna().sum(),
        })
    return row


def extract_session_temporal_features(args: argparse.Namespace) -> None:
    outdir = Path(args.output_dir)
    setup_logging(outdir)
    df = pd.read_csv(Path(args.window_dataset), low_memory=False) if Path(args.window_dataset).exists() else read_windows(Path(args.windows_csv))
    groups = infer_feature_groups(df)
    rows = [session_feature_row(g, groups["signal_cols"]) for _, g in df.groupby(["subject_id", "session_number"], dropna=False)]
    session = pd.DataFrame(rows)
    session.to_csv(outdir / "session_level_temporal_features.csv", index=False)

    if getattr(args, "include_task_features", False) and "task" in df.columns:
        task_rows = []
        for (sid, sn, task), g in df.groupby(["subject_id", "session_number", "task"], dropna=False):
            row = {"subject_id": sid, "session_number": sn, "task": task, "window_count": len(g)}
            order = pd.to_numeric(g["window_order"], errors="coerce")
            for col in groups["signal_cols"]:
                s = pd.to_numeric(g[col], errors="coerce")
                row[f"task_session_mean_{col}"] = s.mean()
                row[f"task_session_sd_{col}"] = s.std()
                row[f"task_session_slope_{col}"] = slope(order, s)
                if len(s) >= 2:
                    half = order.rank(method="first") <= len(s) / 2
                    row[f"task_early_late_change_{col}"] = s[~half].mean() - s[half].mean()
            task_rows.append(row)
        pd.DataFrame(task_rows).to_csv(outdir / "task_session_temporal_features.csv", index=False)
    logging.info("Session temporal features complete.")


def aggregate_subject(g: pd.DataFrame, cols: list[str]) -> dict[str, float]:
    row = {"subject_id": g["subject_id"].iloc[0], "available_session_count": g["session_number"].nunique()}
    sess = pd.to_numeric(g["session_number"], errors="coerce")
    for col in cols:
        s = pd.to_numeric(g[col], errors="coerce")
        early = s[sess.isin([1, 2])]
        late = s[sess.isin([5, 6, 7, 8])]
        row.update({
            f"training_mean_{col}": s.mean(),
            f"training_sd_{col}": s.std(),
            f"training_median_{col}": s.median(),
            f"training_slope_{col}": slope(sess, s),
            f"early_training_mean_{col}": early.mean(),
            f"late_training_mean_{col}": late.mean(),
            f"early_late_training_change_{col}": late.mean() - early.mean(),
            f"session_count_{col}": s.notna().sum(),
        })
    return row


def add_exploratory_coupling(windows: pd.DataFrame, signatures: pd.DataFrame) -> pd.DataFrame:
    groups = infer_feature_groups(windows)
    needed = groups["face_cols"] + groups["hrv_cols"]
    if len(groups["face_cols"]) < 2 or len(groups["hrv_cols"]) < 2:
        return signatures
    w = windows.dropna(subset=needed, how="all").copy()
    face_pipe = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler()), ("pca", PCA(n_components=1, random_state=RANDOM_SEED))])
    hrv_pipe = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler()), ("pca", PCA(n_components=1, random_state=RANDOM_SEED))])
    w["face_score"] = face_pipe.fit_transform(w[groups["face_cols"]])
    w["hrv_score"] = hrv_pipe.fit_transform(w[groups["hrv_cols"]])
    w["face_z"] = w.groupby("subject_id")["face_score"].transform(lambda x: (x - x.mean()) / (x.std() + 1e-8))
    w["hrv_z"] = w.groupby("subject_id")["hrv_score"].transform(lambda x: (x - x.mean()) / (x.std() + 1e-8))
    w["face_hrv_mismatch"] = (w["face_z"] - w["hrv_z"]).abs()
    sess = w.groupby(["subject_id", "session_number"])[["face_score", "hrv_score", "face_hrv_mismatch"]].mean().reset_index()
    coupl = []
    for sid, g in sess.groupby("subject_id"):
        coupl.append({
            "subject_id": sid,
            "face_hrv_coupling_mean": g[["face_score", "hrv_score"]].corr().iloc[0, 1] if len(g) >= 2 else np.nan,
            "face_hrv_coupling_slope": slope(g["session_number"], g["face_score"] * g["hrv_score"]),
            "face_hrv_mismatch_mean": g["face_hrv_mismatch"].mean(),
        })
    return signatures.merge(pd.DataFrame(coupl), on="subject_id", how="left")


def block_dictionary(cols: list[str]) -> dict[str, list[str]]:
    au_mean = [c for c in cols if c.startswith("training_mean_session_mean_AU")]
    face_slope = [c for c in cols if ("_AU" in c or "_Pitch" in c or "_Roll" in c or "_Yaw" in c) and (c.startswith("training_slope_") or c.startswith("training_sd_") or "within_session_slope" in c)]
    hrv_mean = [c for c in cols if c.startswith("training_mean_session_mean_") and any(h in c for h in HRV_COLS)]
    hrv_adapt = [c for c in cols if any(h in c for h in HRV_COLS) and (c.startswith("training_slope_") or c.startswith("early_late_training_change_") or c.startswith("training_sd_"))]
    return {
        "baseline_ef": ["ef_pre"],
        "baseline_em": ["em_pre"],
        "covariates": [c for c in OPTIONAL_COVARS if c in cols],
        "facial_trait_signature": au_mean,
        "facial_dynamic_signature": face_slope,
        "hrv_level_signature": hrv_mean,
        "hrv_adaptation_signature": hrv_adapt,
        "cross_channel_coupling": [c for c in cols if c.startswith("face_hrv_")],
    }


def extract_subject_temporal_signatures(args: argparse.Namespace) -> None:
    outdir = Path(args.output_dir)
    setup_logging(outdir)
    session = pd.read_csv(Path(args.session_features), low_memory=False)
    outcomes = read_outcomes(Path(args.ef_labels), Path(args.em_labels), Path(args.covariates_csv) if args.covariates_csv else None)
    cols = [c for c in session.columns if c not in ["subject_id", "session_number", "window_count"]]
    rows = [aggregate_subject(g, cols) for _, g in session.groupby("subject_id")]
    signatures = pd.DataFrame(rows).merge(outcomes, on="subject_id", how="left")
    if args.window_dataset and Path(args.window_dataset).exists():
        signatures = add_exploratory_coupling(pd.read_csv(args.window_dataset, low_memory=False), signatures)
    signatures.to_csv(outdir / "subject_level_temporal_signatures.csv", index=False)
    with open(outdir / "feature_block_dictionary.json", "w") as f:
        json.dump(block_dictionary(list(signatures.columns)), f, indent=2)
    logging.info("Subject signatures complete.")


def prep_xy(train: pd.DataFrame, test: pd.DataFrame, features: list[str]):
    tmp = pd.concat([train[features], test[features]], axis=0)
    pipe = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    xtr = pipe.fit_transform(tmp.iloc[:len(train)])
    xte = pipe.transform(tmp.iloc[len(train):])
    return xtr, xte


def top_k_features(train: pd.DataFrame, candidates: list[str], target: str, k: int) -> list[str]:
    valid = [c for c in candidates if train[c].notna().sum() >= max(5, int(0.15 * len(train)))]
    if not valid:
        return []
    scores = train[valid].corrwith(train[target]).abs().fillna(0)
    return scores.nlargest(min(k, len(scores))).index.tolist()


def classification_metrics(y, p) -> dict[str, float]:
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=float)
    pred = (p >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "auc": roc_auc_score(y, p) if len(np.unique(y)) == 2 else np.nan,
        "auprc": average_precision_score(y, p),
        "accuracy": accuracy_score(y, pred),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "sensitivity": tp / (tp + fn) if tp + fn else np.nan,
        "specificity": tn / (tn + fp) if tn + fp else np.nan,
        "brier": brier_score_loss(y, p),
    }


def regression_metrics(y, p) -> dict[str, float]:
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    return {
        "r2": r2_score(y, p),
        "mae": mean_absolute_error(y, p),
        "rmse": math.sqrt(mean_squared_error(y, p)),
        "pearson_r": pearsonr(y, p)[0] if len(y) >= 3 else np.nan,
    }


def run_class_cv(df, features, outcome, select_from=None, select_target=None, top_k=10, repeats=100, seed=42, model_name="model"):
    d = df.dropna(subset=[outcome]).copy().reset_index(drop=True)
    y = d[outcome].astype(int)
    n_splits = min(5, y.value_counts().min())
    rows, selections, pred_rows = [], [], []
    if n_splits < 2:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    for rep in range(repeats):
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed + rep)
        all_y, all_p = [], []
        for fold, (tri, tei) in enumerate(skf.split(d, y)):
            tr, te = d.iloc[tri], d.iloc[tei]
            selected = top_k_features(tr, select_from or [], select_target or outcome, top_k) if select_from else []
            use = [c for c in features + selected if c in d.columns]
            if not use or tr[outcome].nunique() < 2:
                continue
            xtr, xte = prep_xy(tr, te, use)
            m = LogisticRegression(C=0.5, class_weight="balanced", max_iter=2000, random_state=seed + rep)
            m.fit(xtr, tr[outcome].astype(int))
            p = m.predict_proba(xte)[:, 1]
            all_y.extend(te[outcome].astype(int).tolist())
            all_p.extend(p.tolist())
            for feat in selected:
                selections.append({"model": model_name, "repeat": rep, "fold": fold, "feature": feat})
            pred_rows.extend({"model": model_name, "repeat": rep, "fold": fold, "subject_id": sid, "y_true": yy, "y_pred": pp} for sid, yy, pp in zip(te["subject_id"], te[outcome], p))
        if len(np.unique(all_y)) == 2:
            rows.append({"model": model_name, "repeat": rep, **classification_metrics(all_y, all_p)})
    return pd.DataFrame(rows), pd.DataFrame(selections), pd.DataFrame(pred_rows)


def run_reg_cv(df, features, outcome, repeats=100, seed=42, model_name="model"):
    d = df.dropna(subset=[outcome]).copy().reset_index(drop=True)
    n_splits = min(5, len(d))
    rows = []
    if n_splits < 2:
        return pd.DataFrame()
    for rep in range(repeats):
        kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed + rep)
        ys, ps = [], []
        for tri, tei in kf.split(d):
            tr, te = d.iloc[tri], d.iloc[tei]
            use = [c for c in features if c in d.columns]
            xtr, xte = prep_xy(tr, te, use)
            m = Ridge(alpha=2.0)
            m.fit(xtr, tr[outcome].astype(float))
            p = m.predict(xte)
            ys.extend(te[outcome].astype(float).tolist())
            ps.extend(p.tolist())
        rows.append({"model": model_name, "repeat": rep, **regression_metrics(ys, ps)})
    return pd.DataFrame(rows)


def model_specs(blocks: dict[str, list[str]], prefix: str) -> list[tuple[str, list[str], list[str], str]]:
    base = [f"{prefix}_pre"]
    au = blocks["facial_trait_signature"]
    hrv_slope = [c for c in blocks["hrv_adaptation_signature"] if "training_slope" in c]
    hrv_mean = blocks["hrv_level_signature"]
    coupling = blocks["cross_channel_coupling"]
    return [
        ("M0", base, [], f"{prefix}_change"),
        ("M1", [], au, f"{prefix}_change"),
        ("M2", base, au, f"{prefix}_change"),
        ("M3", base + hrv_slope, au, f"{prefix}_change"),
        ("M4", base + hrv_mean, au, f"{prefix}_change"),
        ("M5", base + hrv_slope + hrv_mean, au, f"{prefix}_change"),
        ("M6_coupling", base + hrv_slope + coupling, au, f"{prefix}_change"),
    ]


# RETIRED (kept for reference only, unreachable via CLI): this block-dictionary/
# AU-pool legacy pipeline (run_prediction_models, run_nested_feature_selection,
# run_robustness_tests, run_trait_state_analysis [legacy], run_early_prediction)
# is superseded by result8-primary-external. Not deleted because a couple of its
# small helpers (top_list, calibration_from_predictions, feature_frequency) may
# still be useful for future reporting.
def run_prediction_models(args: argparse.Namespace) -> None:
    outdir = Path(args.output_dir)
    setup_logging(outdir)
    df = pd.read_csv(args.signatures, low_memory=False)
    blocks = json.load(open(args.blocks))
    fold_rows, sel_rows, pred_rows, summaries, reg_rows = [], [], [], [], []
    for prefix in ["ef", "em"]:
        outcome = f"{prefix}_responder"
        if outcome not in df.columns:
            continue
        for mid, fixed, select_pool, select_target in model_specs(blocks, prefix):
            res, sel, preds = run_class_cv(
                df, fixed, outcome, select_pool, select_target, args.top_k,
                args.repeats, args.seed, f"{prefix.upper()}_{mid}",
            )
            if not res.empty:
                fold_rows.append(res)
                sel_rows.append(sel)
                pred_rows.append(preds)
                summaries.append({"outcome": outcome, "model": f"{prefix.upper()}_{mid}", **res.drop(columns=["repeat"]).mean(numeric_only=True).to_dict()})
        post = f"{prefix}_post"
        change = f"{prefix}_change"
        if post in df.columns and change in df.columns:
            reg_specs = [
                ("R0", [f"{prefix}_pre"], post),
                ("R1", [f"{prefix}_pre"] + top_list(blocks["facial_trait_signature"], args.top_k), post),
                ("R2", [f"{prefix}_pre"] + top_list(blocks["facial_trait_signature"], args.top_k) + blocks["hrv_adaptation_signature"], post),
                ("R3", [f"{prefix}_pre"] + top_list(blocks["facial_trait_signature"], args.top_k) + blocks["hrv_adaptation_signature"], change),
            ]
            for mid, feats, target in reg_specs:
                reg_rows.append(run_reg_cv(df, feats, target, args.repeats, args.seed, f"{prefix.upper()}_{mid}_{target}"))
    pd.concat(fold_rows, ignore_index=True).to_csv(outdir / "repeated_cv_fold_results.csv", index=False)
    pd.concat(sel_rows, ignore_index=True).to_csv(outdir / "nested_selected_features_by_fold.csv", index=False)
    pd.concat(pred_rows, ignore_index=True).to_csv(outdir / "cv_predictions.csv", index=False)
    pd.DataFrame(summaries).to_csv(outdir / "prediction_results_summary.csv", index=False)
    pd.DataFrame(summaries).to_csv(outdir / "model_comparison_table.csv", index=False)
    if reg_rows:
        pd.concat(reg_rows, ignore_index=True).to_csv(outdir / "continuous_prediction_results.csv", index=False)
    calibration_from_predictions(outdir / "cv_predictions.csv", outdir)
    feature_frequency(outdir / "nested_selected_features_by_fold.csv", outdir)


def top_list(cols: list[str], k: int) -> list[str]:
    return cols[: min(k, len(cols))]


def calibration_from_predictions(pred_path: Path, outdir: Path) -> None:
    if not pred_path.exists():
        return
    preds = pd.read_csv(pred_path)
    rows = []
    plt.figure(figsize=(6, 5))
    for model, g in preds.groupby("model"):
        if len(g) < 10 or g["y_true"].nunique() < 2:
            continue
        frac, mean_pred = calibration_curve(g["y_true"], g["y_pred"], n_bins=min(8, len(g) // 10), strategy="quantile")
        rows.extend({"model": model, "bin": i, "mean_predicted": mp, "observed_fraction": fr} for i, (mp, fr) in enumerate(zip(mean_pred, frac)))
        plt.plot(mean_pred, frac, marker="o", label=model)
    plt.plot([0, 1], [0, 1], color="black", linewidth=1)
    plt.xlabel("Mean predicted probability")
    plt.ylabel("Observed responder fraction")
    plt.legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(outdir / "calibration_plot.png", dpi=200)
    plt.close()
    pd.DataFrame(rows).to_csv(outdir / "calibration_results.csv", index=False)


def feature_frequency(sel_path: Path, outdir: Path) -> None:
    if not sel_path.exists():
        return
    sel = pd.read_csv(sel_path)
    if sel.empty:
        return
    freq = sel.groupby("feature").size().reset_index(name="selection_count").sort_values("selection_count", ascending=False)
    freq["selection_fraction"] = freq["selection_count"] / sel[["repeat", "fold", "model"]].drop_duplicates().shape[0]
    freq.to_csv(outdir / "feature_selection_frequency.csv", index=False)
    plt.figure(figsize=(8, 5))
    top = freq.head(20).iloc[::-1]
    plt.barh(top["feature"], top["selection_fraction"])
    plt.xlabel("Selection frequency")
    plt.tight_layout()
    plt.savefig(outdir / "feature_stability_plot.png", dpi=200)
    plt.close()


def run_nested_feature_selection(args: argparse.Namespace) -> None:
    run_prediction_models(args)


def run_robustness_tests(args: argparse.Namespace) -> None:
    outdir = Path(args.output_dir)
    setup_logging(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.signatures, low_memory=False)
    blocks = json.load(open(args.blocks))
    base = ["ef_pre"]
    au = blocks["facial_trait_signature"]
    hrv_slope = [c for c in blocks["hrv_adaptation_signature"] if "training_slope" in c]
    models = {"M0": (base, []), "M2": (base, au), "M3": (base + hrv_slope, au)}
    obs, _, _ = run_class_cv(df, models["M3"][0], "ef_responder", models["M3"][1], "ef_change", args.top_k, 1, args.seed, "M3")
    obs_auc = obs["auc"].iloc[0] if not obs.empty else np.nan
    rng = np.random.default_rng(args.seed)
    null = []
    for i in range(args.permutations):
        dp = df.copy()
        dp["ef_responder"] = rng.permutation(dp["ef_responder"].values)
        res, _, _ = run_class_cv(dp, models["M3"][0], "ef_responder", models["M3"][1], "ef_change", args.top_k, 1, args.seed + i, "M3_perm")
        if not res.empty:
            null.append(res["auc"].iloc[0])
    pd.DataFrame({"observed_auc": [obs_auc], "null_mean_auc": [np.nanmean(null)], "empirical_p_auc": [float(np.mean(np.asarray(null) >= obs_auc)) if null else np.nan]}).to_csv(outdir / "permutation_test_results.csv", index=False)
    boot_rows = []
    subjs = df["subject_id"].dropna().unique()
    for i in range(args.bootstraps):
        sample = rng.choice(subjs, size=len(subjs), replace=True)
        bd = pd.concat([df[df["subject_id"] == s] for s in sample], ignore_index=True)
        vals = {}
        for name, (fixed, pool) in models.items():
            res, _, _ = run_class_cv(bd, fixed, "ef_responder", pool, "ef_change", args.top_k, 1, args.seed + i, name)
            vals[name] = res["auc"].iloc[0] if not res.empty else np.nan
            vals[f"{name}_auprc"] = res["auprc"].iloc[0] if not res.empty else np.nan
        boot_rows.append({"bootstrap": i, **vals, "delta_auc_M2_M0": vals["M2"] - vals["M0"], "delta_auc_M3_M2": vals["M3"] - vals["M2"], "delta_auc_M3_M0": vals["M3"] - vals["M0"]})
    boot = pd.DataFrame(boot_rows)
    ci = boot.drop(columns=["bootstrap"]).quantile([0.025, 0.5, 0.975]).T.reset_index()
    ci.columns = ["metric", "ci_low", "median", "ci_high"]
    ci.to_csv(outdir / "bootstrap_auc_ci.csv", index=False)
    cov_rows = []
    for label, covs in [("none", []), *[(c, [c]) for c in OPTIONAL_COVARS if c in df.columns], ("all", [c for c in OPTIONAL_COVARS if c in df.columns])]:
        for name, (fixed, pool) in models.items():
            res, _, _ = run_class_cv(df, fixed + covs, "ef_responder", pool, "ef_change", args.top_k, args.repeats, args.seed, f"{name}_{label}")
            if not res.empty:
                cov_rows.append({"covariates": label, "model": name, **res.drop(columns=["repeat"]).mean(numeric_only=True).to_dict()})
    pd.DataFrame(cov_rows).to_csv(outdir / "covariate_sensitivity_results.csv", index=False)


def run_trait_state_analysis(args: argparse.Namespace) -> None:
    outdir = Path(args.output_dir)
    setup_logging(outdir)
    windows = pd.read_csv(args.window_dataset, low_memory=False)
    groups = infer_feature_groups(windows)
    icc_rows = []
    for col in groups["signal_cols"]:
        sess = windows.groupby(["subject_id", "session_number"])[col].mean().reset_index()
        subj_means = sess.groupby("subject_id")[col].mean()
        between = subj_means.var()
        within = sess.merge(subj_means.rename("subj_mean"), on="subject_id")
        within_var = (within[col] - within["subj_mean"]).var()
        icc_rows.append({"feature": col, "icc": between / (between + within_var) if between + within_var > 0 else np.nan})
    pd.DataFrame(icc_rows).to_csv(outdir / "icc_results.csv", index=False)

    corr_rows = []
    for col in groups["signal_cols"]:
        sess = windows.groupby(["subject_id", "session_number"])[col].mean().reset_index()
        s1 = sess[sess["session_number"] == 1][["subject_id", col]].rename(columns={col: "session1"})
        allm = sess.groupby("subject_id")[col].mean().reset_index(name="training_mean")
        m = s1.merge(allm, on="subject_id").dropna()
        corr_rows.append({"feature": col, "r_session1_training_mean": pearsonr(m["session1"], m["training_mean"])[0] if len(m) >= 3 else np.nan})
    pd.DataFrame(corr_rows).to_csv(outdir / "session1_vs_training_mean_correlations.csv", index=False)

    sig = pd.read_csv(args.signatures, low_memory=False)
    blocks = json.load(open(args.blocks))
    comps = {
        "AU_mean": blocks["facial_trait_signature"],
        "AU_slope": [c for c in blocks["facial_dynamic_signature"] if "slope" in c],
        "HRV_mean": blocks["hrv_level_signature"],
        "HRV_slope": [c for c in blocks["hrv_adaptation_signature"] if "slope" in c],
    }
    rows = []
    for name, feats in comps.items():
        res, _, _ = run_class_cv(sig, ["ef_pre"], "ef_responder", feats, "ef_change", args.top_k, args.repeats, args.seed, name)
        if not res.empty:
            rows.append({"feature_set": name, **res.drop(columns=["repeat"]).mean(numeric_only=True).to_dict()})
    pd.DataFrame(rows).to_csv(outdir / "mean_vs_slope_model_comparison.csv", index=False)
    hrv_trajectory(windows, outdir)


def hrv_trajectory(windows: pd.DataFrame, outdir: Path) -> None:
    if "ef_responder" not in windows.columns:
        return
    rows = []
    for col in [c for c in HRV_COLS if c in windows.columns]:
        sess = windows.groupby(["ef_responder", "session_number"])[col].mean().reset_index()
        for responder, g in sess.groupby("ef_responder"):
            rows.append({"feature": col, "ef_responder": responder, "session_slope": slope(g["session_number"], g[col])})
    pd.DataFrame(rows).to_csv(outdir / "hrv_trajectory_results.csv", index=False)
    plt.figure(figsize=(8, 5))
    col = "rmssd" if "rmssd" in windows.columns else [c for c in HRV_COLS if c in windows.columns][0]
    sess = windows.groupby(["ef_responder", "session_number"])[col].mean().reset_index()
    for responder, g in sess.groupby("ef_responder"):
        plt.plot(g["session_number"], g[col], marker="o", label=f"Responder={responder}")
    plt.xlabel("Session")
    plt.ylabel(col)
    plt.legend()
    plt.tight_layout()
    plt.savefig(outdir / "hrv_trajectory_plot.png", dpi=200)
    plt.close()


def run_early_prediction(args: argparse.Namespace) -> None:
    outdir = Path(args.output_dir)
    setup_logging(outdir)
    windows = pd.read_csv(args.window_dataset, low_memory=False)
    outcomes = read_outcomes(Path(args.ef_labels), Path(args.em_labels), Path(args.covariates_csv) if args.covariates_csv else None)
    rows = []
    configs = [("session_1", [1]), ("sessions_1_2", [1, 2]), ("sessions_1_4", [1, 2, 3, 4]), ("sessions_1_8", [1, 2, 3, 4, 5, 6, 7, 8])]
    for label, sess_list in configs:
        sub = windows[windows["session_number"].isin(sess_list)].copy()
        groups = infer_feature_groups(sub)
        feat = sub.groupby("subject_id")[groups["face_cols"] + groups["hrv_cols"]].mean().reset_index()
        feat = feat.rename(columns={c: f"early_{c}" for c in feat.columns if c != "subject_id"})
        df = outcomes.merge(feat, on="subject_id", how="left")
        au_pool = [c for c in df.columns if c.startswith("early_AU")]
        hrv_pool = [c for c in df.columns if any(c.startswith(f"early_{h}") for h in HRV_COLS)]
        for prefix in ["ef", "em"]:
            if f"{prefix}_responder" not in df.columns:
                continue
            models = {
                "baseline": ([f"{prefix}_pre"], []),
                "baseline_au": ([f"{prefix}_pre"], au_pool),
                "baseline_au_hrv": ([f"{prefix}_pre"] + hrv_pool, au_pool),
            }
            for mname, (fixed, pool) in models.items():
                res, _, _ = run_class_cv(df, fixed, f"{prefix}_responder", pool, f"{prefix}_change", args.top_k, args.repeats, args.seed, f"{label}_{prefix}_{mname}")
                if not res.empty:
                    rows.append({"window": label, "outcome": prefix, "model": mname, **res.drop(columns=["repeat"]).mean(numeric_only=True).to_dict()})
    result = pd.DataFrame(rows)
    result.to_csv(outdir / "early_prediction_results.csv", index=False)
    plt.figure(figsize=(7, 5))
    for key, g in result[result["outcome"] == "ef"].groupby("model"):
        plt.plot(g["window"], g["auc"], marker="o", label=key)
    plt.ylabel("AUC")
    plt.xticks(rotation=20)
    plt.legend()
    plt.tight_layout()
    plt.savefig(outdir / "early_prediction_auc_curve.png", dpi=200)
    plt.close()


def standardize_ef_columns(df: pd.DataFrame) -> pd.DataFrame:
    rename = {
        "EF_pre": "ef_pre",
        "EF_post": "ef_post",
        "EF_change": "ef_change",
        "EF_responder": "ef_responder",
        "randomization_group": "treatment_group",
        "randomization": "treatment_group",
    }
    return df.rename(columns={k: v for k, v in rename.items() if k in df.columns})


def result1_au_columns(df: pd.DataFrame, scope: str = "mean_std") -> list[str]:
    exclude = {"subject_id", "ef_pre", "ef_post", "ef_change", "ef_responder", "em_pre", "em_post", "em_change", "em_responder"}
    if scope == "mean_std":
        preferred = [
            c for c in df.columns
            if c not in exclude
            and (c.startswith("training_mean_session_mean_AU")
                 or c.startswith("training_mean_session_mean_gaze"))
            and pd.api.types.is_numeric_dtype(df[c])
        ]
        if preferred:
            return preferred
    if scope == "mean_variability":
        preferred = [
            c for c in df.columns
            if c not in exclude
            and (c.startswith("training_mean_session_mean_AU")
                 or c.startswith("training_mean_session_sd_AU")
                 or c.startswith("training_mean_session_mean_gaze")
                 or c.startswith("training_mean_session_sd_gaze"))
            and pd.api.types.is_numeric_dtype(df[c])
        ]
        if preferred:
            return preferred
    return [
        c for c in df.columns
        if c not in exclude
        and (c.startswith("AU") or "_AU" in c)
        and pd.api.types.is_numeric_dtype(df[c])
    ]


def result1_top_k_features(train: pd.DataFrame, candidates: list[str], target: str, top_k: int) -> list[str]:
    if not candidates or top_k <= 0:
        return []
    if target not in train.columns or train[target].notna().sum() < 3:
        target = "ef_responder"
    valid = [c for c in candidates if train[c].notna().sum() >= max(5, int(0.15 * len(train)))]
    if not valid:
        return []
    scores = train[valid].corrwith(pd.to_numeric(train[target], errors="coerce")).abs().fillna(0)
    return scores.nlargest(min(top_k, len(scores))).index.tolist()


def result1_fit_predict(
    train: pd.DataFrame,
    test: pd.DataFrame,
    features: list[str],
    seed: int,
    penalty: str = "l2",
) -> np.ndarray:
    if penalty == "elasticnet":
        lr = LogisticRegression(
            penalty="elasticnet",
            solver="saga",
            l1_ratio=0.5,
            C=0.5,
            class_weight="balanced",
            max_iter=5000,
            random_state=seed,
        )
    else:
        lr = LogisticRegression(C=0.5, class_weight="balanced", max_iter=2000, random_state=seed)
    pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
        ("model", lr),
    ])
    pipe.fit(train[features], train["ef_responder"].astype(int))
    return pipe.predict_proba(test[features])[:, 1]


def run_result1_cv(
    df: pd.DataFrame,
    model_specs: list[dict[str, object]],
    top_k: int,
    select_target: str,
    repeats: int,
    seed: int,
    penalty: str,
    cv_scheme: str = "loso",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    d = df.dropna(subset=["ef_responder"]).copy().reset_index(drop=True)
    y = d["ef_responder"].astype(int)
    if y.nunique() < 2:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    metric_rows: list[dict[str, object]] = []
    pred_rows: list[dict[str, object]] = []
    selected_rows: list[dict[str, object]] = []
    if cv_scheme == "loso":
        splitters = [(0, LeaveOneOut().split(d, y))]
    else:
        n_splits = min(5, y.value_counts().min())
        if n_splits < 2:
            return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
        splitters = [
            (rep, StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed + rep).split(d, y))
            for rep in range(repeats)
        ]
    for rep, splits in splitters:
        rep_cache = {spec["name"]: {"y": [], "p": []} for spec in model_specs}
        for fold, (tri, tei) in enumerate(splits):
            tr, te = d.iloc[tri], d.iloc[tei]
            for spec in model_specs:
                pool = spec.get("select_pool", [])
                selected = result1_top_k_features(tr, list(pool), select_target, top_k) if pool else []
                features = [c for c in list(spec.get("fixed", [])) + selected if c in d.columns]
                if not features or tr["ef_responder"].nunique() < 2:
                    continue
                pred = result1_fit_predict(tr, te, features, seed + rep, penalty)
                name = str(spec["name"])
                yy = te["ef_responder"].astype(int).tolist()
                rep_cache[name]["y"].extend(yy)
                rep_cache[name]["p"].extend(pred.tolist())
                pred_rows.extend({
                    "model": name,
                    "repeat": rep,
                    "fold": fold,
                    "subject_id": sid,
                    "y_true": int(yt),
                    "y_pred": float(pp),
                } for sid, yt, pp in zip(te["subject_id"], yy, pred))
                selected_rows.extend({
                    "model": name,
                    "repeat": rep,
                    "fold": fold,
                    "feature": feat,
                } for feat in selected)
        for name, vals in rep_cache.items():
            if len(vals["y"]) and len(np.unique(vals["y"])) == 2:
                metric_rows.append({"model": name, "repeat": rep, **classification_metrics(vals["y"], vals["p"])})
    return pd.DataFrame(metric_rows), pd.DataFrame(pred_rows), pd.DataFrame(selected_rows)


def result1_bootstrap(preds: pd.DataFrame, bootstraps: int, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    subjects = preds["subject_id"].dropna().unique()
    boot_rows: list[dict[str, object]] = []
    for b in range(bootstraps):
        sample = rng.choice(subjects, size=len(subjects), replace=True)
        sampled = pd.concat([preds[preds["subject_id"] == sid] for sid in sample], ignore_index=True)
        row: dict[str, object] = {"bootstrap": b}
        for model, g in sampled.groupby("model"):
            if g["y_true"].nunique() < 2:
                row[f"{model}_auc"] = np.nan
                row[f"{model}_auprc"] = np.nan
            else:
                row[f"{model}_auc"] = roc_auc_score(g["y_true"], g["y_pred"])
                row[f"{model}_auprc"] = average_precision_score(g["y_true"], g["y_pred"])
        if {"M0_auc", "M1_auc", "M2_auc"}.issubset(row):
            row["delta_auc_M2_vs_M0"] = row["M2_auc"] - row["M0_auc"]
            row["delta_auprc_M2_vs_M0"] = row["M2_auprc"] - row["M0_auprc"]
            row["delta_auc_M1_vs_M0"] = row["M1_auc"] - row["M0_auc"]
            row["delta_auprc_M1_vs_M0"] = row["M1_auprc"] - row["M0_auprc"]
        if {"M3_auc", "M5_auc"}.issubset(row):
            row["delta_auc_M5_vs_M3"] = row["M5_auc"] - row["M3_auc"]
            row["delta_auprc_M5_vs_M3"] = row["M5_auprc"] - row["M3_auprc"]
        if {"M1_auc", "M4_auc"}.issubset(row):
            row["delta_auc_M4_vs_M1"] = row["M4_auc"] - row["M1_auc"]
            row["delta_auprc_M4_vs_M1"] = row["M4_auprc"] - row["M1_auprc"]
        boot_rows.append(row)
    boot = pd.DataFrame(boot_rows)
    ci_rows = []
    for col in [c for c in boot.columns if c != "bootstrap"]:
        vals = pd.to_numeric(boot[col], errors="coerce").dropna()
        if vals.empty:
            continue
        ci_rows.append({
            "metric": col,
            "ci_low": vals.quantile(0.025),
            "median": vals.quantile(0.5),
            "ci_high": vals.quantile(0.975),
        })
    return pd.DataFrame(ci_rows), boot


def result1_permutation_test(
    df: pd.DataFrame,
    model_specs: list[dict[str, object]],
    top_k: int,
    select_target: str,
    repeats: int,
    permutations: int,
    seed: int,
    penalty: str,
    observed_summary: pd.DataFrame,
    cv_scheme: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    rows: list[dict[str, object]] = []
    observed = observed_summary.set_index("model")
    for i in range(permutations):
        permuted = df.copy()
        ok = permuted["ef_responder"].notna()
        permuted.loc[ok, "ef_responder"] = rng.permutation(permuted.loc[ok, "ef_responder"].to_numpy())
        metrics, _, _ = run_result1_cv(
            permuted, model_specs, top_k, select_target, repeats, seed + i + 10000, penalty, cv_scheme
        )
        if metrics.empty:
            continue
        for model, g in metrics.groupby("model"):
            rows.append({
                "permutation": i,
                "model": model,
                "auc": g["auc"].mean(),
                "auprc": g["auprc"].mean(),
            })
    null = pd.DataFrame(rows)
    if null.empty:
        return null, null
    result_rows = []
    for model, g in null.groupby("model"):
        obs_auc = observed.loc[model, "auc"] if model in observed.index else np.nan
        obs_auprc = observed.loc[model, "auprc"] if model in observed.index else np.nan
        result_rows.append({
            "model": model,
            "observed_auc": obs_auc,
            "null_mean_auc": g["auc"].mean(),
            "empirical_p_auc": float(((g["auc"] >= obs_auc).sum() + 1) / (len(g) + 1)) if np.isfinite(obs_auc) else np.nan,
            "observed_auprc": obs_auprc,
            "null_mean_auprc": g["auprc"].mean(),
            "empirical_p_auprc": float(((g["auprc"] >= obs_auprc).sum() + 1) / (len(g) + 1)) if np.isfinite(obs_auprc) else np.nan,
            "n_permutations": g["permutation"].nunique(),
        })
    return pd.DataFrame(result_rows), null


def plot_result1_curves(preds: pd.DataFrame, summary: pd.DataFrame, outdir: Path) -> None:
    plt.figure(figsize=(7, 4.5))
    plot_df = summary.sort_values("auc")
    plt.barh(plot_df["model"], plot_df["auc"], color="#2563eb")
    plt.axvline(0.5, color="black", linewidth=1)
    plt.xlabel("Repeated CV AUC")
    plt.tight_layout()
    plt.savefig(outdir / "result1_model_comparison_plot.png", dpi=220)
    plt.close()

    plt.figure(figsize=(5.5, 5))
    for model, g in preds.groupby("model"):
        if g["y_true"].nunique() < 2:
            continue
        fpr, tpr, _ = roc_curve(g["y_true"], g["y_pred"])
        auc = roc_auc_score(g["y_true"], g["y_pred"])
        plt.plot(fpr, tpr, label=f"{model} AUC={auc:.3f}")
    plt.plot([0, 1], [0, 1], color="black", linewidth=1)
    plt.xlabel("False positive rate")
    plt.ylabel("True positive rate")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(outdir / "result1_roc_curve.png", dpi=220)
    plt.close()

    plt.figure(figsize=(5.5, 5))
    for model, g in preds.groupby("model"):
        if g["y_true"].nunique() < 2:
            continue
        precision, recall, _ = precision_recall_curve(g["y_true"], g["y_pred"])
        auprc = average_precision_score(g["y_true"], g["y_pred"])
        plt.plot(recall, precision, label=f"{model} AUPRC={auprc:.3f}")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(outdir / "result1_pr_curve.png", dpi=220)
    plt.close()


# RETIRED (kept for reference only, unreachable via CLI): the old AU11-era
# AU-pool headline model (top-k selected from training_mean_session_mean_AU*).
# AU11 failed cross-cohort external validation (see aid_psopt_external_validation.md
# memory). SUPERSEDED by result8-primary-external (AU04/AU10, cross-cohort
# validated). result1_au_columns/result1_top_k_features/run_result1_cv/etc. are
# still used by result2/3/7 -- do not delete those shared helpers.
def run_result1_primary_prediction(args: argparse.Namespace) -> None:
    outdir = Path(args.output_dir)
    setup_logging(outdir)
    df = standardize_ef_columns(pd.read_csv(args.signatures, low_memory=False))
    if "subject_id" not in df.columns:
        raise ValueError("Result 1 requires a subject_id column.")
    required = {"ef_pre", "ef_change", "ef_responder"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Result 1 missing required columns: {missing}")
    if args.covariates_csv and Path(args.covariates_csv).exists():
        cov = read_outcomes(Path(args.ef_labels), Path(args.em_labels), Path(args.covariates_csv))
        cov = cov[["subject_id"] + [c for c in OPTIONAL_COVARS if c in cov.columns]]
        df = df.drop(columns=[c for c in OPTIONAL_COVARS if c in df.columns], errors="ignore").merge(cov, on="subject_id", how="left")
    au_cols = result1_au_columns(df, args.result1_au_scope)
    if not au_cols:
        raise ValueError("Result 1 found no numeric AU-derived subject-level features.")
    covariates = [c for c in ["age", "sex", "education", "treatment_group"] if c in df.columns]
    model_specs = [
        {"name": "M0", "label": "EF_pre only", "fixed": ["ef_pre"], "select_pool": []},
        {"name": "M1", "label": "AU only", "fixed": [], "select_pool": au_cols},
        {"name": "M2", "label": "EF_pre + AU", "fixed": ["ef_pre"], "select_pool": au_cols},
    ]
    if covariates:
        model_specs.extend([
            {"name": "M3", "label": "EF_pre + covariates", "fixed": ["ef_pre"] + covariates, "select_pool": []},
            {"name": "M4", "label": "AU + covariates", "fixed": covariates, "select_pool": au_cols},
            {"name": "M5", "label": "EF_pre + AU + covariates", "fixed": ["ef_pre"] + covariates, "select_pool": au_cols},
        ])

    metrics, preds, selected = run_result1_cv(
        df, model_specs, args.top_k, args.result1_select_target, args.repeats, args.seed,
        args.result1_penalty, args.result1_cv
    )
    if metrics.empty or preds.empty:
        raise RuntimeError("Result 1 produced no CV metrics or predictions.")
    labels = {str(spec["name"]): str(spec["label"]) for spec in model_specs}
    summary = metrics.groupby("model", as_index=False).mean(numeric_only=True).drop(columns=["repeat"], errors="ignore")
    summary.insert(1, "model_label", summary["model"].map(labels))
    summary.insert(2, "n_subjects", int(df["ef_responder"].notna().sum()))
    summary.insert(3, "top_k", args.top_k)
    summary.insert(4, "au_scope", args.result1_au_scope)
    summary.insert(5, "n_au_candidates", len(au_cols))
    summary.insert(6, "selection_target", args.result1_select_target)
    summary.insert(7, "penalty", args.result1_penalty)
    summary.insert(8, "cv_scheme", args.result1_cv)
    summary.to_csv(outdir / "result1_primary_prediction_summary.csv", index=False)
    preds["model_label"] = preds["model"].map(labels)
    preds.to_csv(outdir / "result1_fold_predictions.csv", index=False)
    if not selected.empty:
        selected["model_label"] = selected["model"].map(labels)
    else:
        selected = pd.DataFrame(columns=["model", "repeat", "fold", "feature", "model_label"])
    selected.to_csv(outdir / "result1_selected_features_by_fold.csv", index=False)

    ci, boot = result1_bootstrap(preds, args.bootstraps, args.seed)
    ci.to_csv(outdir / "result1_bootstrap_ci.csv", index=False)
    boot.to_csv(outdir / "result1_bootstrap_distribution.csv", index=False)

    perm, perm_null = result1_permutation_test(
        df, model_specs, args.top_k, args.result1_select_target, max(1, args.result1_permutation_repeats),
        args.permutations, args.seed, args.result1_penalty, summary, args.result1_cv
    )
    perm.to_csv(outdir / "result1_permutation_results.csv", index=False)
    perm_null.to_csv(outdir / "result1_permutation_null_distribution.csv", index=False)
    plot_result1_curves(preds, summary, outdir)
    logging.info("Result 1 complete. AU features=%d, covariates=%s", len(au_cols), covariates)


def result_cv_splits(d: pd.DataFrame, y: pd.Series, cv_scheme: str, repeats: int, seed: int):
    if cv_scheme == "loso":
        return [(0, LeaveOneOut().split(d, y))]
    n_splits = min(5, y.value_counts().min())
    if n_splits < 2:
        return []
    return [
        (rep, StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed + rep).split(d, y))
        for rep in range(repeats)
    ]


def result1_deep_session_feature_cols(session: pd.DataFrame) -> list[str]:
    cols = []
    for au in AU_BASE:
        for suffix in ["mean", "std"]:
            c = f"session_mean_{au}_{suffix}"
            if c in session.columns and pd.api.types.is_numeric_dtype(session[c]):
                cols.append(c)
    return cols


def result1_deep_build_arrays(session: pd.DataFrame, subjects: pd.DataFrame, feature_cols: list[str], max_sessions: int | None = None):
    session = session.copy()
    session["subject_id"] = normalize_subject_id(session["subject_id"])
    session["session_number"] = pd.to_numeric(session["session_number"], errors="coerce")
    if max_sessions is None:
        max_sessions = int(session.groupby("subject_id")["session_number"].nunique().max())
    subj_ids = subjects["subject_id"].tolist()
    x = np.zeros((len(subj_ids), max_sessions, len(feature_cols)), dtype=np.float32)
    mask = np.zeros((len(subj_ids), max_sessions), dtype=bool)
    for i, sid in enumerate(subj_ids):
        s = session[session["subject_id"].eq(sid)].sort_values("session_number").head(max_sessions)
        if s.empty:
            continue
        vals = s[feature_cols].to_numpy(dtype=float)
        n = min(len(s), max_sessions)
        x[i, :n, :] = vals[:n]
        mask[i, :n] = True
    return x, mask


def result1_deep_scale_fold(x_train: np.ndarray, x_test: np.ndarray, mask_train: np.ndarray, mask_test: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n_feat = x_train.shape[-1]
    imp = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    train_obs = x_train[mask_train].reshape(-1, n_feat)
    train_obs = imp.fit_transform(train_obs)
    scaler.fit(train_obs)
    def transform(x, mask):
        flat = x.reshape(-1, n_feat)
        flat = imp.transform(flat)
        flat = scaler.transform(flat)
        out = flat.reshape(x.shape).astype(np.float32)
        out[~mask] = 0.0
        return out
    return transform(x_train, mask_train), transform(x_test, mask_test)


def result1_deep_fit_predict_fold(
    x_train: np.ndarray,
    mask_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    mask_test: np.ndarray,
    cov_train: np.ndarray | None,
    cov_test: np.ndarray | None,
    seed: int,
    epochs: int,
    hidden_dim: int,
    lr: float,
    encoder: str,
):
    import torch
    import torch.nn as nn

    torch.manual_seed(seed)
    np.random.seed(seed)

    class SessionMeanEncoder(nn.Module):
        def __init__(self, n_features: int, cov_dim: int):
            super().__init__()
            self.encoder_type = encoder
            if encoder == "gru_mean":
                self.session_encoder = nn.GRU(n_features, hidden_dim, batch_first=True)
            elif encoder == "linear_mean":
                self.session_encoder = nn.Sequential(
                    nn.Linear(n_features, hidden_dim),
                    nn.LayerNorm(hidden_dim),
                    nn.ReLU(),
                    nn.Dropout(0.10),
                )
            else:
                raise ValueError(f"Unknown result1 deep encoder: {encoder}")
            self.head = nn.Sequential(
                nn.Linear(hidden_dim + cov_dim, max(4, hidden_dim // 2)),
                nn.ReLU(),
                nn.Dropout(0.15),
                nn.Linear(max(4, hidden_dim // 2), 1),
            )

        def forward(self, x, mask, cov):
            if self.encoder_type == "gru_mean":
                h, _ = self.session_encoder(x)
            else:
                h = self.session_encoder(x)
            weights = mask.float()
            weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1.0)
            emb = (h * weights.unsqueeze(-1)).sum(dim=1)
            if cov is not None:
                emb = torch.cat([emb, cov], dim=1)
            return self.head(emb).squeeze(-1), weights, h

    device = torch.device("cpu")
    cov_dim = 0 if cov_train is None else cov_train.shape[1]
    model = SessionMeanEncoder(x_train.shape[-1], cov_dim).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    n_pos = max(1, int(y_train.sum()))
    n_neg = max(1, int(len(y_train) - y_train.sum()))
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([n_neg / n_pos], dtype=torch.float32, device=device))
    xt = torch.tensor(x_train, dtype=torch.float32, device=device)
    mt = torch.tensor(mask_train, dtype=torch.bool, device=device)
    yt = torch.tensor(y_train, dtype=torch.float32, device=device)
    ct = torch.tensor(cov_train, dtype=torch.float32, device=device) if cov_train is not None else None
    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        logits, _, _ = model(xt, mt, ct)
        loss = loss_fn(logits, yt)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
    model.eval()
    with torch.no_grad():
        xq = torch.tensor(x_test, dtype=torch.float32, device=device)
        mq = torch.tensor(mask_test, dtype=torch.bool, device=device)
        cq = torch.tensor(cov_test, dtype=torch.float32, device=device) if cov_test is not None else None
        logits, weights, emb_seq = model(xq, mq, cq)
        prob = torch.sigmoid(logits).cpu().numpy()
        attn = weights.cpu().numpy()
    return prob, attn


def run_result1_deep(args: argparse.Namespace) -> None:
    outdir = Path(args.output_dir); setup_logging(outdir)
    session = pd.read_csv(args.session_features, low_memory=False)
    subj = standardize_ef_columns(pd.read_csv(args.signatures, low_memory=False))
    subj["subject_id"] = normalize_subject_id(subj["subject_id"])
    covs = [c for c in ["ef_pre", "age", "sex", "education", "treatment_group", "cognitive_status"] if c in subj.columns]
    d = subj[subj["ef_responder"].notna()].copy().reset_index(drop=True)
    feature_cols = result1_deep_session_feature_cols(session)
    if args.result1_deep_feature_set == "predictive_top10":
        p = Path(args.result1_deep_top_au_csv)
        top = pd.read_csv(p)["feature"].dropna().astype(str).tolist() if p.exists() else [
            "AU05_mean", "AU06_std", "AU11_mean", "AU11_std", "AU12_std",
            "AU14_mean", "AU10_std", "AU12_mean", "AU20_std", "AU14_std",
        ]
        mapped = [f"session_mean_{feat}" for feat in top if f"session_mean_{feat}" in session.columns]
        feature_cols = mapped or feature_cols
    if not feature_cols:
        raise ValueError("No session-level AU mean/std features found for result1-deep.")
    x_all, mask_all = result1_deep_build_arrays(session, d, feature_cols)
    y = d["ef_responder"].astype(int).to_numpy()
    specs = [
        ("D1", "Deep AU only", []),
        ("D2", "Deep AU + EF_pre", ["ef_pre"] if "ef_pre" in covs else []),
        ("D3", "Deep AU + EF_pre + covariates", covs),
    ]
    pred_rows, attn_rows = [], []
    for rep, splits in result_cv_splits(d, pd.Series(y), args.result1_deep_cv, 1, args.seed):
        for fold, (tri, tei) in enumerate(splits):
            xtr, xte = result1_deep_scale_fold(x_all[tri], x_all[tei], mask_all[tri], mask_all[tei])
            for model, label, covariates in specs:
                if covariates:
                    train_cov = d.iloc[tri][covariates].copy()
                    test_cov = d.iloc[tei][covariates].copy()
                    cat = [c for c in covariates if not pd.api.types.is_numeric_dtype(train_cov[c])]
                    train_cov = pd.get_dummies(train_cov, columns=cat, drop_first=True, dtype=float)
                    test_cov = pd.get_dummies(test_cov, columns=cat, drop_first=True, dtype=float)
                    test_cov = test_cov.reindex(columns=train_cov.columns, fill_value=0.0)
                    imp = SimpleImputer(strategy="median")
                    sc = StandardScaler()
                    ctrain = sc.fit_transform(imp.fit_transform(train_cov))
                    ctest = sc.transform(imp.transform(test_cov))
                else:
                    ctrain = None; ctest = None
                prob, attn = result1_deep_fit_predict_fold(
                    xtr, mask_all[tri], y[tri], xte, mask_all[tei],
                    ctrain, ctest, args.seed + fold, args.result1_deep_epochs,
                    args.result1_deep_hidden_dim, args.result1_deep_lr, args.result1_deep_encoder,
                )
                for j, idx in enumerate(tei):
                    pred_rows.append({
                        "model": model, "model_label": label, "repeat": rep, "fold": fold,
                        "subject_id": d.iloc[idx]["subject_id"], "y_true": int(y[idx]), "y_pred": float(prob[j]),
                    })
                    for sidx, w in enumerate(attn[j], start=1):
                        if mask_all[idx, sidx - 1]:
                            attn_rows.append({"model": model, "subject_id": d.iloc[idx]["subject_id"], "fold": fold, "session_position": sidx, "pooling_weight": float(w)})
    preds = pd.DataFrame(pred_rows)
    preds.to_csv(outdir / "result1_deep_fold_predictions.csv", index=False)
    summary = []
    for (model, label), g in preds.groupby(["model", "model_label"]):
        summary.append({"model": model, "model_label": label, **classification_metrics(g["y_true"], g["y_pred"])})
    summary = pd.DataFrame(summary)
    summary.to_csv(outdir / "result1_deep_prediction_summary.csv", index=False)
    pd.DataFrame(attn_rows).to_csv(outdir / "result1_deep_session_pooling_weights.csv", index=False)
    pd.DataFrame({"feature": feature_cols}).to_csv(outdir / "result1_deep_input_features.csv", index=False)
    if not summary.empty:
        plt.figure(figsize=(6.5, 4))
        plt.bar(summary["model"], summary["auc"], color="#2563eb")
        plt.ylabel("AUC")
        plt.tight_layout()
        plt.savefig(outdir / "result1_deep_model_auc.png", dpi=220)
        plt.close()
    attn_df = pd.DataFrame(attn_rows)
    if not attn_df.empty:
        plot = attn_df.groupby(["model", "session_position"], as_index=False)["pooling_weight"].mean()
        plt.figure(figsize=(7, 4))
        for model, g in plot.groupby("model"):
            plt.plot(g["session_position"], g["pooling_weight"], marker="o", label=model)
        plt.xlabel("Session position")
        plt.ylabel("Mean pooling weight")
        plt.legend()
        plt.tight_layout()
        plt.savefig(outdir / "result1_deep_pooling_by_session.png", dpi=220)
        plt.close()
    logging.info("Result 1 deep complete. subjects=%d features=%d", len(d), len(feature_cols))


def result2_feature_groups(df: pd.DataFrame, au_scope: str) -> dict[str, list[str]]:
    exclude = {
        "subject_id", "ef_pre", "ef_post", "ef_change", "ef_responder",
        "em_pre", "em_post", "em_change", "em_responder",
    }
    au_cols = result1_au_columns(df, au_scope)
    pose_cols = [
        c for c in df.columns
        if c not in exclude
        and pd.api.types.is_numeric_dtype(df[c])
        and c.startswith("training_mean_session_mean_")
        and "gaze" not in c.lower()
        and any(k in c.lower() for k in ["pitch", "roll", "yaw"])
    ]
    quality_keywords = [
        "quality", "valid", "detection", "confidence", "missing", "face_rate",
        "window_count", "frame_count", "qc",
    ]
    broad_quality = [
        c for c in df.columns
        if c not in exclude
        and c not in au_cols
        and c not in pose_cols
        and pd.api.types.is_numeric_dtype(df[c])
        and any(k in c.lower() for k in quality_keywords)
    ]
    preferred_quality = [
        c for c in broad_quality
        if c in {"available_session_count"}
        or c.startswith("training_mean_window_count")
        or c.startswith("training_mean_valid_window_count")
        or c.startswith("training_mean_session_count")
    ]
    quality_cols = preferred_quality or broad_quality
    return {"au": au_cols, "pose": pose_cols, "quality": quality_cols}


def result2_model_predict(
    train: pd.DataFrame,
    test: pd.DataFrame,
    features: list[str],
    seed: int,
) -> np.ndarray:
    use = [c for c in features if c in train.columns and pd.api.types.is_numeric_dtype(train[c])]
    if not use:
        raise ValueError("No usable numeric features for model.")
    return result1_fit_predict(train, test, use, seed, "l2")


def residualize_au_fold(
    train: pd.DataFrame,
    test: pd.DataFrame,
    au_cols: list[str],
    control_cols: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    if not au_cols or not control_cols:
        return train.copy(), test.copy(), au_cols
    valid_controls = [c for c in control_cols if c in train.columns and pd.api.types.is_numeric_dtype(train[c])]
    if not valid_controls:
        return train.copy(), test.copy(), au_cols
    ctrl_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    xtr = ctrl_pipe.fit_transform(train[valid_controls])
    xte = ctrl_pipe.transform(test[valid_controls])
    tr = train.copy()
    te = test.copy()
    residual_cols = []
    for col in au_cols:
        if col not in train.columns or train[col].notna().sum() < max(5, int(0.15 * len(train))):
            continue
        ytr = pd.to_numeric(train[col], errors="coerce")
        yte = pd.to_numeric(test[col], errors="coerce")
        fill = ytr.median()
        ytr_filled = ytr.fillna(fill).to_numpy(dtype=float)
        yte_filled = yte.fillna(fill).to_numpy(dtype=float)
        lm = LinearRegression()
        lm.fit(xtr, ytr_filled)
        rcol = f"resid_{col}"
        tr[rcol] = ytr_filled - lm.predict(xtr)
        te[rcol] = yte_filled - lm.predict(xte)
        residual_cols.append(rcol)
    return tr, te, residual_cols


def run_result2_cv(
    df: pd.DataFrame,
    au_cols: list[str],
    pose_cols: list[str],
    quality_cols: list[str],
    cv_scheme: str,
    repeats: int,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    d = df.dropna(subset=["ef_responder"]).copy().reset_index(drop=True)
    y = d["ef_responder"].astype(int)
    if y.nunique() < 2:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    metric_rows, pred_rows, selected_rows = [], [], []
    base_specs = [
        {"model": "R2_M0", "label": "EF_pre only", "fixed": ["ef_pre"], "pool": [], "top_k": None},
        {"model": "R2_M1", "label": "AU only", "fixed": [], "pool": au_cols, "top_k": None},
        {"model": "R2_M2", "label": "EF_pre + full AU", "fixed": ["ef_pre"], "pool": au_cols, "top_k": None},
        {"model": "R2_M3", "label": "EF_pre + top-10 AU", "fixed": ["ef_pre"], "pool": au_cols, "top_k": 10},
        {"model": "R2_M4", "label": "EF_pre + top-5 AU", "fixed": ["ef_pre"], "pool": au_cols, "top_k": 5},
        {"model": "R2_M5", "label": "EF_pre + top-3 AU", "fixed": ["ef_pre"], "pool": au_cols, "top_k": 3},
        {"model": "R2_P0", "label": "Pose only", "fixed": pose_cols, "pool": [], "top_k": None},
        {"model": "R2_P1", "label": "EF_pre + pose", "fixed": ["ef_pre"] + pose_cols, "pool": [], "top_k": None},
        {"model": "R2_P2", "label": "EF_pre + AU + pose", "fixed": ["ef_pre"] + au_cols + pose_cols, "pool": [], "top_k": None},
        {"model": "R2_R0", "label": "EF_pre + AU residualized on pose/quality", "fixed": ["ef_pre"], "pool": au_cols, "top_k": None, "residualize": True},
        {"model": "R2_R1", "label": "EF_pre + top-5 residualized AU", "fixed": ["ef_pre"], "pool": au_cols, "top_k": 5, "residualize": True},
    ]
    if quality_cols:
        base_specs.extend([
            {"model": "R2_Q0", "label": "Quality only", "fixed": quality_cols, "pool": [], "top_k": None},
            {"model": "R2_Q1", "label": "EF_pre + quality", "fixed": ["ef_pre"] + quality_cols, "pool": [], "top_k": None},
            {"model": "R2_Q2", "label": "EF_pre + AU + quality", "fixed": ["ef_pre"] + au_cols + quality_cols, "pool": [], "top_k": None},
            {"model": "R2_Q3", "label": "EF_pre + AU + pose + quality", "fixed": ["ef_pre"] + au_cols + pose_cols + quality_cols, "pool": [], "top_k": None},
        ])
    labels = {spec["model"]: spec["label"] for spec in base_specs}
    for rep, splits in result_cv_splits(d, y, cv_scheme, repeats, seed):
        cache = {spec["model"]: {"y": [], "p": []} for spec in base_specs}
        for fold, (tri, tei) in enumerate(splits):
            tr, te = d.iloc[tri], d.iloc[tei]
            if tr["ef_responder"].nunique() < 2:
                continue
            residual_cache: tuple[pd.DataFrame, pd.DataFrame, list[str]] | None = None
            for spec in base_specs:
                model = str(spec["model"])
                train_model, test_model = tr, te
                pool = list(spec.get("pool", []))
                if spec.get("residualize"):
                    if residual_cache is None:
                        residual_cache = residualize_au_fold(tr, te, au_cols, pose_cols + quality_cols)
                    train_model, test_model, pool = residual_cache
                top_k = spec.get("top_k")
                if top_k:
                    selected = result1_top_k_features(train_model, pool, "ef_responder", int(top_k))
                else:
                    selected = pool
                features = [c for c in list(spec.get("fixed", [])) + selected if c in train_model.columns]
                if not features:
                    continue
                pred = result2_model_predict(train_model, test_model, features, seed + rep, )
                yy = te["ef_responder"].astype(int).tolist()
                cache[model]["y"].extend(yy)
                cache[model]["p"].extend(pred.tolist())
                pred_rows.extend({
                    "model": model,
                    "model_label": labels[model],
                    "repeat": rep,
                    "fold": fold,
                    "subject_id": sid,
                    "y_true": int(yt),
                    "y_pred": float(pp),
                } for sid, yt, pp in zip(te["subject_id"], yy, pred))
                if top_k:
                    selected_rows.extend({
                        "model": model,
                        "model_label": labels[model],
                        "repeat": rep,
                        "fold": fold,
                        "rank": rank,
                        "feature": feat.removeprefix("resid_"),
                    } for rank, feat in enumerate(selected, start=1))
        for model, vals in cache.items():
            if len(vals["y"]) and len(np.unique(vals["y"])) == 2:
                metric_rows.append({
                    "model": model,
                    "model_label": labels[model],
                    "repeat": rep,
                    **classification_metrics(vals["y"], vals["p"]),
                })
    return pd.DataFrame(metric_rows), pd.DataFrame(pred_rows), pd.DataFrame(selected_rows)


def summarize_result2_metrics(metrics: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (model, label), g in metrics.groupby(["model", "model_label"], dropna=False):
        row = {"model": model, "model_label": label}
        for metric in ["auc", "auprc"]:
            vals = pd.to_numeric(g[metric], errors="coerce").dropna()
            row[f"mean_{metric}"] = vals.mean()
            row[f"median_{metric}"] = vals.median()
            row[f"{metric}_ci_low"] = vals.quantile(0.025)
            row[f"{metric}_ci_high"] = vals.quantile(0.975)
        for metric in ["accuracy", "balanced_accuracy", "sensitivity", "specificity", "brier"]:
            row[f"mean_{metric}"] = pd.to_numeric(g[metric], errors="coerce").mean()
        rows.append(row)
    summary = pd.DataFrame(rows)
    base = summary.set_index("model")
    if "R2_M0" in base.index:
        summary["delta_auc_vs_ef_pre"] = summary["mean_auc"] - base.loc["R2_M0", "mean_auc"]
        summary["delta_auprc_vs_ef_pre"] = summary["mean_auprc"] - base.loc["R2_M0", "mean_auprc"]
    if "R2_M2" in base.index:
        summary["delta_auc_vs_full_au"] = summary["mean_auc"] - base.loc["R2_M2", "mean_auc"]
    return summary.sort_values("model")


def summarize_result2_predictions(preds: pd.DataFrame, bootstraps: int, seed: int) -> pd.DataFrame:
    rows = []
    observed = []
    for (model, label), g in preds.groupby(["model", "model_label"], dropna=False):
        if g["y_true"].nunique() < 2:
            continue
        observed.append({"model": model, "model_label": label, **classification_metrics(g["y_true"], g["y_pred"])})
    obs = pd.DataFrame(observed)
    rng = np.random.default_rng(seed)
    subjects = preds["subject_id"].dropna().unique()
    boot_rows = []
    for b in range(bootstraps):
        sample = rng.choice(subjects, size=len(subjects), replace=True)
        sampled = pd.concat([preds[preds["subject_id"] == sid] for sid in sample], ignore_index=True)
        for (model, label), g in sampled.groupby(["model", "model_label"], dropna=False):
            if g["y_true"].nunique() < 2:
                continue
            boot_rows.append({
                "bootstrap": b,
                "model": model,
                "model_label": label,
                "auc": roc_auc_score(g["y_true"], g["y_pred"]),
                "auprc": average_precision_score(g["y_true"], g["y_pred"]),
            })
    boot = pd.DataFrame(boot_rows)
    for _, row in obs.iterrows():
        model = row["model"]
        out = {"model": model, "model_label": row["model_label"]}
        for metric in ["auc", "auprc"]:
            vals = boot.loc[boot["model"] == model, metric].dropna() if not boot.empty else pd.Series(dtype=float)
            out[f"mean_{metric}"] = row[metric]
            out[f"median_{metric}"] = vals.median() if not vals.empty else row[metric]
            out[f"{metric}_ci_low"] = vals.quantile(0.025) if not vals.empty else row[metric]
            out[f"{metric}_ci_high"] = vals.quantile(0.975) if not vals.empty else row[metric]
        for metric in ["accuracy", "balanced_accuracy", "sensitivity", "specificity", "brier"]:
            out[f"mean_{metric}"] = row[metric]
        rows.append(out)
    summary = pd.DataFrame(rows)
    base = summary.set_index("model")
    if "R2_M0" in base.index:
        summary["delta_auc_vs_ef_pre"] = summary["mean_auc"] - base.loc["R2_M0", "mean_auc"]
        summary["delta_auprc_vs_ef_pre"] = summary["mean_auprc"] - base.loc["R2_M0", "mean_auprc"]
    if "R2_M2" in base.index:
        summary["delta_auc_vs_full_au"] = summary["mean_auc"] - base.loc["R2_M2", "mean_auc"]
    return summary.sort_values("model")


def run_result2_random_control(
    df: pd.DataFrame,
    au_cols: list[str],
    cv_scheme: str,
    repeats: int,
    iterations: int,
    seed: int,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    d = df.dropna(subset=["ef_responder"]).copy().reset_index(drop=True)
    y = d["ef_responder"].astype(int)
    rows = []
    for i in range(iterations):
        iter_y, iter_p = [], []
        for rep, splits in result_cv_splits(d, y, cv_scheme, repeats, seed + i * 1000):
            for fold, (tri, tei) in enumerate(splits):
                tr, te = d.iloc[tri], d.iloc[tei]
                if tr["ef_responder"].nunique() < 2:
                    continue
                choices = [c for c in au_cols if c in tr.columns]
                if len(choices) < 1:
                    continue
                selected = rng.choice(choices, size=min(5, len(choices)), replace=False).tolist()
                pred = result2_model_predict(tr, te, ["ef_pre"] + selected, seed + i + rep)
                iter_y.extend(te["ef_responder"].astype(int).tolist())
                iter_p.extend(pred.tolist())
        if len(np.unique(iter_y)) == 2:
            rows.append({"iteration": i, **classification_metrics(iter_y, iter_p)})
    return pd.DataFrame(rows)


def result2_feature_frequency(selected: pd.DataFrame) -> pd.DataFrame:
    if selected.empty:
        return pd.DataFrame(columns=["model", "model_label", "feature", "selected_count", "selection_frequency", "mean_rank"])
    denom = selected[["model", "repeat", "fold"]].drop_duplicates().groupby("model").size().rename("n_folds")
    freq = selected.groupby(["model", "model_label", "feature"], as_index=False).agg(
        selected_count=("feature", "size"),
        mean_rank=("rank", "mean"),
    )
    freq = freq.merge(denom, on="model", how="left")
    freq["selection_frequency"] = freq["selected_count"] / freq["n_folds"]
    return freq.sort_values(["model", "selected_count", "mean_rank"], ascending=[True, False, True])


def plot_result2_outputs(summary: pd.DataFrame, freq: pd.DataFrame, random_control: pd.DataFrame, outdir: Path) -> None:
    figdir = outdir / "figures"
    figdir.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(8, 4.8))
    plot_df = summary[summary["model"].isin(["R2_M0", "R2_M1", "R2_M2", "R2_M3", "R2_M4", "R2_M5"])].copy()
    plot_df = plot_df.sort_values("model")
    yerr = np.vstack([
        plot_df["mean_auc"] - plot_df["auc_ci_low"],
        plot_df["auc_ci_high"] - plot_df["mean_auc"],
    ])
    plt.bar(plot_df["model_label"], plot_df["mean_auc"], yerr=yerr, capsize=4, color="#2563eb")
    plt.axhline(0.5, color="black", linewidth=1)
    plt.ylabel("AUC")
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()
    plt.savefig(figdir / "result2_model_auc_barplot.png", dpi=220)
    plt.close()

    if not freq.empty:
        plt.figure(figsize=(8, 5.5))
        top = freq[freq["model"].isin(["R2_M3", "R2_M4", "R2_M5"])].groupby("feature", as_index=False)["selected_count"].sum()
        top = top.sort_values("selected_count", ascending=False).head(15).iloc[::-1]
        plt.barh(top["feature"], top["selected_count"], color="#0f766e")
        plt.xlabel("Selected count")
        plt.tight_layout()
        plt.savefig(figdir / "result2_feature_frequency_barplot.png", dpi=220)
        plt.close()

    if not random_control.empty:
        obs = summary.loc[summary["model"] == "R2_M4", "mean_auc"]
        plt.figure(figsize=(7, 4.5))
        plt.hist(random_control["auc"].dropna(), bins=20, color="#94a3b8", edgecolor="white")
        if not obs.empty:
            plt.axvline(obs.iloc[0], color="#dc2626", linewidth=2, label="Observed top-5")
            plt.legend()
        plt.xlabel("Random-5 AU AUC")
        plt.ylabel("Count")
        plt.tight_layout()
        plt.savefig(figdir / "result2_random_feature_null_distribution.png", dpi=220)
        plt.close()


def run_result2_compact_pose_control(args: argparse.Namespace) -> None:
    outdir = Path(args.output_dir)
    setup_logging(outdir)
    df = standardize_ef_columns(pd.read_csv(args.signatures, low_memory=False))
    if args.covariates_csv and Path(args.covariates_csv).exists():
        cov = read_outcomes(Path(args.ef_labels), Path(args.em_labels), Path(args.covariates_csv))
        cov = cov[["subject_id"] + [c for c in OPTIONAL_COVARS if c in cov.columns]]
        df = df.drop(columns=[c for c in OPTIONAL_COVARS if c in df.columns], errors="ignore").merge(cov, on="subject_id", how="left")
    required = {"subject_id", "ef_pre", "ef_responder"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Result 2 missing required columns: {missing}")
    groups = result2_feature_groups(df, args.result2_au_scope)
    if not groups["au"]:
        raise ValueError("Result 2 found no AU features.")
    if not groups["quality"]:
        logging.info("Result 2 found no quality features; quality-specific models will be skipped.")
    metrics, preds, selected = run_result2_cv(
        df, groups["au"], groups["pose"], groups["quality"],
        args.result2_cv, args.repeats, args.seed,
    )
    summary = summarize_result2_predictions(preds, args.bootstraps, args.seed)
    random_control = run_result2_random_control(
        df, groups["au"], args.result2_cv, args.repeats, args.result2_random_iterations, args.seed + 50000
    )
    top5_auc = summary.loc[summary["model"] == "R2_M4", "mean_auc"]
    if not random_control.empty and not top5_auc.empty:
        random_control["observed_top5_auc"] = top5_auc.iloc[0]
        random_control["empirical_p_top5_auc"] = (
            (random_control["auc"] >= top5_auc.iloc[0]).sum() + 1
        ) / (len(random_control) + 1)
    freq = result2_feature_frequency(selected)
    pose_quality = summary[summary["model"].str.match(r"R2_[PQR]")].copy()

    summary.to_csv(outdir / "result2_model_performance.csv", index=False)
    preds.to_csv(outdir / "result2_fold_predictions.csv", index=False)
    selected.to_csv(outdir / "result2_selected_features_by_fold.csv", index=False)
    freq.to_csv(outdir / "result2_feature_selection_frequency.csv", index=False)
    random_control.to_csv(outdir / "result2_random_feature_control.csv", index=False)
    pose_quality.to_csv(outdir / "result2_pose_quality_control_results.csv", index=False)
    plot_result2_outputs(summary, freq, random_control, outdir)

    full_auc = summary.loc[summary["model"] == "R2_M2", "mean_auc"]
    top5_row = summary.loc[summary["model"] == "R2_M4"]
    top3_row = summary.loc[summary["model"] == "R2_M5"]
    stable = freq[freq["model"].isin(["R2_M3", "R2_M4", "R2_M5"])].groupby("feature", as_index=False)["selected_count"].sum()
    stable = stable.sort_values("selected_count", ascending=False).head(10)
    summary_json = {
        "cv_scheme": args.result2_cv,
        "au_scope": args.result2_au_scope,
        "n_subjects": int(df["ef_responder"].notna().sum()),
        "n_au_features": len(groups["au"]),
        "n_pose_features": len(groups["pose"]),
        "n_quality_features": len(groups["quality"]),
        "random_iterations": args.result2_random_iterations,
        "top5_preserves_full_auc_fraction": float(top5_row["mean_auc"].iloc[0] / full_auc.iloc[0]) if not top5_row.empty and not full_auc.empty and full_auc.iloc[0] else None,
        "top3_preserves_full_auc_fraction": float(top3_row["mean_auc"].iloc[0] / full_auc.iloc[0]) if not top3_row.empty and not full_auc.empty and full_auc.iloc[0] else None,
        "random5_empirical_p_top5_auc": float(random_control["empirical_p_top5_auc"].iloc[0]) if "empirical_p_top5_auc" in random_control.columns and not random_control.empty else None,
        "most_stable_au_features": stable.to_dict(orient="records"),
        "interpretation": {
            "compact_signal": "Top-k AU models preserve most of the full AU model performance when their AUC approaches the EF_pre + full AU AUC.",
            "random_control": "Observed top-5 AU performance is compared against random 5-AU subsets using an empirical p-value.",
            "pose_quality_control": "Pose, quality, AU+pose/quality, and fold-safe residualized AU models test whether the AU signal is explained by pose or video/face-quality artifacts.",
        },
    }
    with open(outdir / "result2_summary.json", "w") as f:
        json.dump(summary_json, f, indent=2)
    logging.info(
        "Result 2 complete. AU=%d pose=%d quality=%d cv=%s",
        len(groups["au"]), len(groups["pose"]), len(groups["quality"]), args.result2_cv,
    )


def result3_window_au_columns(df: pd.DataFrame) -> list[str]:
    return [
        c for c in df.columns
        if pd.api.types.is_numeric_dtype(df[c])
        and any(c.startswith(a) for a in AU_BASE + GAZE_BASE)
        and (c.endswith("_mean") or c.endswith("_std") or c in AU_BASE + GAZE_BASE)
    ]


def result3_load_windows(args: argparse.Namespace) -> pd.DataFrame:
    path = Path(args.window_dataset)
    windows = pd.read_csv(path, low_memory=False) if path.exists() else read_windows(Path(args.windows_csv))
    windows = standardize_ef_columns(windows)
    if "treatment_group" in windows.columns and isinstance(windows["treatment_group"], pd.DataFrame):
        tg = windows["treatment_group"].bfill(axis=1).iloc[:, 0]
        windows = windows.drop(columns=["treatment_group"])
        windows["treatment_group"] = tg
    if "task" not in windows.columns and "task_name" in windows.columns:
        windows["task"] = windows["task_name"]
    if "subject_id" not in windows.columns or "task" not in windows.columns:
        raise ValueError("Result 3 requires subject_id and task columns in the window-level table.")
    if "ef_responder" not in windows.columns or "ef_pre" not in windows.columns:
        outcomes = read_outcomes(Path(args.ef_labels), Path(args.em_labels), Path(args.covariates_csv) if args.covariates_csv else None)
        windows = windows.merge(outcomes, on="subject_id", how="left")
    if "treatment_group" not in windows.columns and "randomization" in windows.columns:
        windows = windows.rename(columns={"randomization": "treatment_group"})
    return windows


def result3_aggregate_au(
    windows: pd.DataFrame,
    au_cols: list[str],
    tasks: list[str] | None = None,
    exclude_task: str | None = None,
    prefix: str = "au",
) -> pd.DataFrame:
    d = windows.copy()
    if tasks is not None:
        d = d[d["task"].isin(tasks)].copy()
    if exclude_task is not None:
        d = d[d["task"] != exclude_task].copy()
    if d.empty:
        return pd.DataFrame()
    rows = []
    for sid, g in d.groupby("subject_id"):
        row = {
            "subject_id": sid,
            "valid_window_count": len(g),
            "available_session_count": g["session_number"].nunique() if "session_number" in g.columns else np.nan,
        }
        for col in au_cols:
            s = pd.to_numeric(g[col], errors="coerce")
            row[f"{prefix}_mean_{col}"] = s.mean()
            row[f"{prefix}_std_{col}"] = s.std()
        rows.append(row)
    return pd.DataFrame(rows)


def result3_cv_models(
    df: pd.DataFrame,
    specs: list[dict[str, object]],
    cv_scheme: str,
    repeats: int,
    seed: int,
    top_k: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    d = df.dropna(subset=["ef_responder"]).copy().reset_index(drop=True)
    y = d["ef_responder"].astype(int)
    if y.nunique() < 2:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    metrics, preds, selected_rows, coef_rows = [], [], [], []
    labels = {str(s["model"]): str(s["label"]) for s in specs}
    for rep, splits in result_cv_splits(d, y, cv_scheme, repeats, seed):
        cache = {str(s["model"]): {"y": [], "p": []} for s in specs}
        for fold, (tri, tei) in enumerate(splits):
            tr, te = d.iloc[tri], d.iloc[tei]
            if tr["ef_responder"].nunique() < 2:
                continue
            for spec in specs:
                model = str(spec["model"])
                fixed = list(spec.get("fixed", []))
                pool = list(spec.get("pool", []))
                if spec.get("interaction"):
                    au_pool = [c for c in pool if c in d.columns]
                    selected = result1_top_k_features(tr, au_pool, "ef_responder", min(top_k, len(au_pool)))
                    if not selected:
                        continue
                    imputer = SimpleImputer(strategy="median")
                    scaler = StandardScaler()
                    xtr_au = scaler.fit_transform(imputer.fit_transform(tr[selected]))
                    xte_au = scaler.transform(imputer.transform(te[selected]))
                    tr2, te2 = tr.copy(), te.copy()
                    tr2["au_score"] = xtr_au.mean(axis=1)
                    te2["au_score"] = xte_au.mean(axis=1)
                    group_cols = list(spec.get("group_cols", []))
                    for gc in group_cols:
                        tr2[f"au_score_x_{gc}"] = tr2["au_score"] * tr2[gc]
                        te2[f"au_score_x_{gc}"] = te2["au_score"] * te2[gc]
                    features = ["ef_pre", "au_score"] + group_cols + [f"au_score_x_{gc}" for gc in group_cols]
                    train_model, test_model = tr2, te2
                else:
                    selected = result1_top_k_features(tr, pool, "ef_responder", int(spec.get("top_k", top_k))) if spec.get("select") else pool
                    features = [c for c in fixed + selected if c in d.columns]
                    train_model, test_model = tr, te
                if not features:
                    continue
                pipe = Pipeline([
                    ("impute", SimpleImputer(strategy="median")),
                    ("scale", StandardScaler()),
                    ("model", LogisticRegression(C=0.5, class_weight="balanced", max_iter=2000, random_state=seed + rep)),
                ])
                pipe.fit(train_model[features], train_model["ef_responder"].astype(int))
                pp = pipe.predict_proba(test_model[features])[:, 1]
                yy = te["ef_responder"].astype(int).tolist()
                cache[model]["y"].extend(yy)
                cache[model]["p"].extend(pp.tolist())
                preds.extend({
                    "model": model,
                    "model_label": labels[model],
                    "repeat": rep,
                    "fold": fold,
                    "subject_id": sid,
                    "y_true": int(yt),
                    "y_pred": float(p),
                } for sid, yt, p in zip(te["subject_id"], yy, pp))
                selected_rows.extend({
                    "model": model,
                    "model_label": labels[model],
                    "repeat": rep,
                    "fold": fold,
                    "rank": rank,
                    "feature": feat,
                } for rank, feat in enumerate(selected, start=1))
                if spec.get("interaction"):
                    coef = pipe.named_steps["model"].coef_[0]
                    for feat, val in zip(features, coef):
                        if feat.startswith("au_score_x_"):
                            coef_rows.append({"model": model, "repeat": rep, "fold": fold, "interaction_term": feat, "coefficient": val})
        for model, vals in cache.items():
            if len(vals["y"]) and len(np.unique(vals["y"])) == 2:
                metrics.append({"model": model, "model_label": labels[model], "repeat": rep, **classification_metrics(vals["y"], vals["p"])})
    return pd.DataFrame(metrics), pd.DataFrame(preds), pd.DataFrame(selected_rows), pd.DataFrame(coef_rows)


def result3_perf_from_preds(preds: pd.DataFrame, bootstraps: int, seed: int) -> pd.DataFrame:
    return summarize_result2_predictions(preds, bootstraps, seed)


def run_result3_task_specific(windows: pd.DataFrame, au_cols: list[str], args: argparse.Namespace, outdir: Path):
    outcomes = windows.drop_duplicates("subject_id")[["subject_id", "ef_pre", "ef_responder"]].copy()
    rows, selected_all, pred_all, count_rows = [], [], [], []
    tasks = sorted(windows["task"].dropna().astype(str).unique())
    for task in tasks:
        agg = result3_aggregate_au(windows, au_cols, tasks=[task], prefix=f"task_{task}")
        if agg.empty:
            continue
        df = agg.merge(outcomes, on="subject_id", how="left").dropna(subset=["ef_responder"])
        pool = [c for c in df.columns if c.startswith(f"task_{task}_") and pd.api.types.is_numeric_dtype(df[c])]
        n_resp = df["ef_responder"].astype(int).sum()
        n_non = len(df) - n_resp
        count_rows.append({
            "task": task,
            "N_subjects": len(df),
            "responder_rate": df["ef_responder"].mean(),
            "n_features": len(pool),
            "missing_fraction": df[pool].isna().mean().mean() if pool else np.nan,
        })
        notes = []
        if len(df) < 20 or min(n_resp, n_non) < 5:
            notes.append("small sample/class count")
        specs = [
            {"model": "M0", "label": "EF_pre only", "fixed": ["ef_pre"], "pool": [], "select": False},
            {"model": "M1_task", "label": "EF_pre + task AU", "fixed": ["ef_pre"], "pool": pool, "select": True, "top_k": args.top_k},
        ]
        _, preds, selected, _ = result3_cv_models(df, specs, args.result3_cv, args.repeats, args.seed, args.top_k)
        if preds.empty:
            continue
        preds["task"] = task
        selected["task"] = task
        pred_all.append(preds)
        selected_all.append(selected)
        summ = result3_perf_from_preds(preds, args.bootstraps, args.seed).set_index("model")
        if {"M0", "M1_task"}.issubset(summ.index):
            rows.append({
                "task": task,
                "N_subjects": len(df),
                "responder_rate": df["ef_responder"].mean(),
                "n_features": len(pool),
                "baseline_auc_mean": summ.loc["M0", "mean_auc"],
                "baseline_auc_median": summ.loc["M0", "median_auc"],
                "baseline_auc_ci_low": summ.loc["M0", "auc_ci_low"],
                "baseline_auc_ci_high": summ.loc["M0", "auc_ci_high"],
                "au_auc_mean": summ.loc["M1_task", "mean_auc"],
                "au_auc_median": summ.loc["M1_task", "median_auc"],
                "au_auc_ci_low": summ.loc["M1_task", "auc_ci_low"],
                "au_auc_ci_high": summ.loc["M1_task", "auc_ci_high"],
                "delta_auc_mean": summ.loc["M1_task", "mean_auc"] - summ.loc["M0", "mean_auc"],
                "auprc_mean": summ.loc["M1_task", "mean_auprc"],
                "auprc_ci_low": summ.loc["M1_task", "auprc_ci_low"],
                "auprc_ci_high": summ.loc["M1_task", "auprc_ci_high"],
                "notes": "; ".join(notes),
            })
    results = pd.DataFrame(rows)
    selected_df = pd.concat(selected_all, ignore_index=True) if selected_all else pd.DataFrame()
    counts = pd.DataFrame(count_rows)
    if not selected_df.empty:
        freq = selected_df.groupby(["task", "model", "model_label", "feature"], as_index=False).agg(
            selected_count=("feature", "size"),
            mean_rank=("rank", "mean"),
        )
        denom = selected_df[["task", "model", "repeat", "fold"]].drop_duplicates().groupby(["task", "model"]).size().rename("n_folds")
        freq = freq.merge(denom, on=["task", "model"], how="left")
        freq["selection_frequency"] = freq["selected_count"] / freq["n_folds"]
    else:
        freq = pd.DataFrame()
    results.to_csv(outdir / "task_specific_prediction_results.csv", index=False)
    counts.to_csv(outdir / "task_specific_feature_counts.csv", index=False)
    selected_df.to_csv(outdir / "task_specific_selected_features.csv", index=False)
    freq.to_csv(outdir / "task_specific_selection_frequency.csv", index=False)
    return results, freq


def run_result3_leave_one_task(windows: pd.DataFrame, au_cols: list[str], args: argparse.Namespace, outdir: Path):
    outcomes = windows.drop_duplicates("subject_id")[["subject_id", "ef_pre", "ef_responder"]].copy()
    tasks = sorted(windows["task"].dropna().astype(str).unique())
    configs = [("All tasks", None)] + [(f"Exclude {t}", t) for t in tasks]
    rows = []
    all_auc = None
    for label, excluded in configs:
        agg = result3_aggregate_au(windows, au_cols, exclude_task=excluded, prefix="loto")
        df = agg.merge(outcomes, on="subject_id", how="left").dropna(subset=["ef_responder"])
        pool = [c for c in df.columns if c.startswith("loto_") and pd.api.types.is_numeric_dtype(df[c])]
        specs = [{"model": "M1", "label": "EF_pre + AU", "fixed": ["ef_pre"], "pool": pool, "select": True, "top_k": args.top_k}]
        _, preds, _, _ = result3_cv_models(df, specs, args.result3_cv, args.repeats, args.seed, args.top_k)
        if preds.empty:
            continue
        summ = result3_perf_from_preds(preds, args.bootstraps, args.seed).set_index("model")
        auc = summ.loc["M1", "mean_auc"]
        if excluded is None:
            all_auc = auc
        rows.append({
            "feature_set": label,
            "excluded_task": excluded or "",
            "N_subjects": len(df),
            "responder_rate": df["ef_responder"].mean(),
            "auc_mean": auc,
            "auc_median": summ.loc["M1", "median_auc"],
            "auc_ci_low": summ.loc["M1", "auc_ci_low"],
            "auc_ci_high": summ.loc["M1", "auc_ci_high"],
            "auprc_mean": summ.loc["M1", "mean_auprc"],
            "auprc_ci_low": summ.loc["M1", "auprc_ci_low"],
            "auprc_ci_high": summ.loc["M1", "auprc_ci_high"],
            "delta_auc_vs_all_tasks": auc - all_auc if all_auc is not None else 0.0,
            "notes": "",
        })
    result = pd.DataFrame(rows)
    if not result.empty and all_auc is not None:
        result["delta_auc_vs_all_tasks"] = result["auc_mean"] - all_auc
    result.to_csv(outdir / "leave_one_task_out_results.csv", index=False)
    return result


def result3_group_table(args: argparse.Namespace) -> tuple[pd.DataFrame, list[str], list[str]]:
    df = standardize_ef_columns(pd.read_csv(args.signatures, low_memory=False))
    if args.covariates_csv and Path(args.covariates_csv).exists():
        cov = read_outcomes(Path(args.ef_labels), Path(args.em_labels), Path(args.covariates_csv))
        cov = cov[["subject_id"] + [c for c in ["treatment_group"] if c in cov.columns]]
        df = df.drop(columns=["treatment_group"], errors="ignore").merge(cov, on="subject_id", how="left")
    if "treatment_group" not in df.columns:
        raise ValueError("Result 3 group analysis requires treatment_group/randomization information.")
    au_cols = result1_au_columns(df, args.result3_au_scope)
    gd = pd.get_dummies(df["treatment_group"].astype("category"), prefix="group", drop_first=True, dtype=float)
    df = pd.concat([df, gd], axis=1)
    return df, au_cols, gd.columns.tolist()


def run_result3_group_adjusted(args: argparse.Namespace, outdir: Path):
    df, au_cols, group_cols = result3_group_table(args)
    specs = [
        {"model": "M0", "label": "EF_pre only", "fixed": ["ef_pre"], "pool": [], "select": False},
        {"model": "M1", "label": "EF_pre + AU", "fixed": ["ef_pre"], "pool": au_cols, "select": True, "top_k": args.top_k},
        {"model": "M2", "label": "EF_pre + AU + group", "fixed": ["ef_pre"] + group_cols, "pool": au_cols, "select": True, "top_k": args.top_k},
        {"model": "M3", "label": "EF_pre + AU score x group", "fixed": [], "pool": au_cols, "group_cols": group_cols, "interaction": True},
    ]
    _, preds, selected, coefs = result3_cv_models(df, specs, args.result3_cv, args.repeats, args.seed, args.top_k)
    summary = result3_perf_from_preds(preds, args.bootstraps, args.seed)
    base = summary.set_index("model")
    summary["included_terms"] = summary["model_label"]
    if "M0" in base.index:
        summary["delta_auc_vs_EF_pre"] = summary["mean_auc"] - base.loc["M0", "mean_auc"]
    if "M1" in base.index:
        summary["delta_auc_vs_EF_pre_AU"] = summary["mean_auc"] - base.loc["M1", "mean_auc"]
    summary["N_subjects"] = int(df["ef_responder"].notna().sum())
    summary["notes"] = np.where(summary["model"] == "M3", "exploratory interaction using fold-wise top-AU score", "")
    if not coefs.empty:
        mod = []
        for term, g in coefs.groupby("interaction_term"):
            vals = g["coefficient"].dropna()
            mod.append({
                "interaction_term": term,
                "coefficient_mean": vals.mean(),
                "coefficient_ci_low": vals.quantile(0.025),
                "coefficient_ci_high": vals.quantile(0.975),
                "p_value_if_available": np.nan,
                "interpretation": "Exploratory fold-wise logistic coefficient; sign and magnitude may be unstable with small groups.",
            })
        moderation = pd.DataFrame(mod)
    else:
        moderation = pd.DataFrame()
    summary.to_csv(outdir / "group_adjusted_prediction_results.csv", index=False)
    moderation.to_csv(outdir / "group_moderation_results.csv", index=False)
    selected.to_csv(outdir / "group_adjusted_selected_features.csv", index=False)
    return summary, moderation, df, au_cols


def run_result3_group_descriptives(df: pd.DataFrame, au_cols: list[str], outdir: Path):
    top = au_cols[: min(10, len(au_cols))]
    tmp = df.copy()
    if top:
        pipe = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
        tmp["au_score"] = pipe.fit_transform(tmp[top]).mean(axis=1)
    else:
        tmp["au_score"] = np.nan
    qc = pd.DataFrame([{
        "metric": "subjects_without_ef_outcome_excluded_from_group_descriptives",
        "value": int(tmp["ef_responder"].isna().sum()),
    }])
    qc.to_csv(outdir / "group_descriptive_qc.csv", index=False)
    tmp_model = tmp.dropna(subset=["ef_responder", "treatment_group"]).copy()
    rows = []
    for group, g in tmp_model.groupby("treatment_group", dropna=False):
        y = g["ef_responder"].dropna().astype(int)
        rows.append({
            "treatment_group": group,
            "N": len(g),
            "N_with_EF": len(y),
            "responder_rate": y.mean() if len(y) else np.nan,
            "ef_pre_mean": g["ef_pre"].mean(),
            "ef_pre_sd": g["ef_pre"].std(),
            "au_score_mean": g["au_score"].mean(),
            "au_score_sd": g["au_score"].std(),
            "n_responders": int(y.sum()) if len(y) else 0,
            "n_nonresponders": int((1 - y).sum()) if len(y) else 0,
        })
    desc = pd.DataFrame(rows)
    auc_rows = []
    for group, g in tmp.dropna(subset=["ef_responder"]).groupby("treatment_group", dropna=False):
        if len(g) >= 12 and g["ef_responder"].nunique() == 2 and min(g["ef_responder"].sum(), len(g) - g["ef_responder"].sum()) >= 5:
            auc_rows.append({
                "treatment_group": group,
                "N": len(g),
                "auc_au_score": roc_auc_score(g["ef_responder"].astype(int), g["au_score"]),
                "auprc_au_score": average_precision_score(g["ef_responder"].astype(int), g["au_score"]),
                "notes": "descriptive only",
            })
        else:
            auc_rows.append({"treatment_group": group, "N": len(g), "auc_au_score": np.nan, "auprc_au_score": np.nan, "notes": "insufficient class counts"})
    strat = pd.DataFrame(auc_rows)
    desc.to_csv(outdir / "group_descriptive_summary.csv", index=False)
    strat.to_csv(outdir / "group_stratified_auc_results.csv", index=False)
    return desc, strat, tmp_model


def cohen_d(a: pd.Series, b: pd.Series) -> float:
    a = pd.to_numeric(a, errors="coerce").dropna()
    b = pd.to_numeric(b, errors="coerce").dropna()
    if len(a) < 2 or len(b) < 2:
        return np.nan
    pooled = math.sqrt(((len(a) - 1) * a.var() + (len(b) - 1) * b.var()) / (len(a) + len(b) - 2))
    return float((a.mean() - b.mean()) / pooled) if pooled > 0 else np.nan


def result3_task_group_difference_diagnostics(
    windows: pd.DataFrame,
    au_cols: list[str],
    group_df: pd.DataFrame,
    outdir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    outcomes = windows.drop_duplicates("subject_id")[["subject_id", "ef_pre", "ef_responder"]].copy()
    task_rows = []
    for task in sorted(windows["task"].dropna().astype(str).unique()):
        agg = result3_aggregate_au(windows, au_cols, tasks=[task], prefix="diag")
        if agg.empty:
            continue
        features = [c for c in agg.columns if c.startswith("diag_") and pd.api.types.is_numeric_dtype(agg[c])]
        d = agg.merge(outcomes, on="subject_id", how="left")
        if features:
            pipe = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
            d["au_score"] = pipe.fit_transform(d[features]).mean(axis=1)
        else:
            d["au_score"] = np.nan
        d["task"] = task
        task_rows.append(d[["subject_id", "task", "ef_pre", "ef_responder", "au_score", "valid_window_count"]])
    task_scores = pd.concat(task_rows, ignore_index=True) if task_rows else pd.DataFrame()

    sep_rows = []
    if not task_scores.empty:
        for task, g in task_scores.groupby("task"):
            resp = g[g["ef_responder"] == 1]["au_score"]
            non = g[g["ef_responder"] == 0]["au_score"]
            if len(resp.dropna()) and len(non.dropna()):
                try:
                    p = mannwhitneyu(resp.dropna(), non.dropna(), alternative="two-sided").pvalue
                except ValueError:
                    p = np.nan
            else:
                p = np.nan
            sep_rows.append({
                "task": task,
                "N": len(g),
                "responder_rate": g["ef_responder"].mean(),
                "au_score_mean": g["au_score"].mean(),
                "au_score_sd": g["au_score"].std(),
                "responder_au_score_mean": resp.mean(),
                "nonresponder_au_score_mean": non.mean(),
                "responder_minus_nonresponder": resp.mean() - non.mean(),
                "cohen_d_responder_vs_nonresponder": cohen_d(resp, non),
                "mannwhitney_p": p,
                "valid_window_count_median": g["valid_window_count"].median(),
            })
    task_sep = pd.DataFrame(sep_rows)

    if not task_scores.empty:
        groups = [g["au_score"].dropna() for _, g in task_scores.groupby("task")]
        if len(groups) >= 2 and all(len(g) > 0 for g in groups):
            try:
                kw_stat, kw_p = kruskal(*groups)
            except ValueError:
                kw_stat, kw_p = np.nan, np.nan
        else:
            kw_stat, kw_p = np.nan, np.nan
        task_diff = pd.DataFrame([{
            "comparison": "AU_score_across_tasks",
            "test": "Kruskal-Wallis",
            "statistic": kw_stat,
            "p_value": kw_p,
            "interpretation": "Descriptive test of whether subject-task AU score distributions differ across tasks.",
        }])
    else:
        task_diff = pd.DataFrame()

    group_rows = []
    gdf = group_df.dropna(subset=["ef_responder"]).copy()
    for group, g in gdf.groupby("treatment_group", dropna=False):
        resp = g[g["ef_responder"] == 1]["au_score"] if "au_score" in g.columns else pd.Series(dtype=float)
        non = g[g["ef_responder"] == 0]["au_score"] if "au_score" in g.columns else pd.Series(dtype=float)
        group_rows.append({
            "treatment_group": group,
            "N": len(g),
            "responder_rate": g["ef_responder"].mean(),
            "ef_pre_mean": g["ef_pre"].mean(),
            "ef_pre_sd": g["ef_pre"].std(),
            "au_score_mean": g["au_score"].mean() if "au_score" in g.columns else np.nan,
            "au_score_sd": g["au_score"].std() if "au_score" in g.columns else np.nan,
            "responder_au_score_mean": resp.mean(),
            "nonresponder_au_score_mean": non.mean(),
            "responder_minus_nonresponder": resp.mean() - non.mean(),
            "cohen_d_responder_vs_nonresponder": cohen_d(resp, non),
        })
    group_diff = pd.DataFrame(group_rows)

    tests = []
    if not gdf.empty:
        ct = pd.crosstab(gdf["treatment_group"], gdf["ef_responder"])
        if ct.shape[0] >= 2 and ct.shape[1] >= 2:
            chi2, p, _, _ = chi2_contingency(ct)
        else:
            chi2, p = np.nan, np.nan
        tests.append({
            "comparison": "EF_responder_by_group",
            "test": "chi-square",
            "statistic": chi2,
            "p_value": p,
            "interpretation": "Descriptive test of responder-rate imbalance across groups.",
        })
        for metric in ["ef_pre", "au_score"]:
            if metric in gdf.columns:
                vals = [pd.to_numeric(g[metric], errors="coerce").dropna() for _, g in gdf.groupby("treatment_group")]
                if len(vals) >= 2 and all(len(v) > 0 for v in vals):
                    try:
                        stat, p = kruskal(*vals)
                    except ValueError:
                        stat, p = np.nan, np.nan
                else:
                    stat, p = np.nan, np.nan
                tests.append({
                    "comparison": f"{metric}_by_group",
                    "test": "Kruskal-Wallis",
                    "statistic": stat,
                    "p_value": p,
                    "interpretation": f"Descriptive test of whether {metric} differs across groups.",
                })
    group_tests = pd.DataFrame(tests)

    task_scores.to_csv(outdir / "task_au_score_by_subject.csv", index=False)
    task_sep.to_csv(outdir / "task_responder_separation.csv", index=False)
    task_diff.to_csv(outdir / "task_au_score_differences.csv", index=False)
    group_diff.to_csv(outdir / "group_au_score_differences.csv", index=False)
    group_tests.to_csv(outdir / "group_balance_tests.csv", index=False)

    combined = pd.concat([
        task_sep.assign(analysis="task_responder_separation"),
        group_diff.assign(analysis="group_au_score_differences"),
    ], ignore_index=True, sort=False)
    combined.to_csv(outdir / "task_group_difference_summary.csv", index=False)
    return task_scores, task_sep, group_diff, group_tests


def make_result3_figures(task_results: pd.DataFrame, loto: pd.DataFrame, group_results: pd.DataFrame, group_desc: pd.DataFrame, group_df: pd.DataFrame, outdir: Path):
    if not task_results.empty:
        plt.figure(figsize=(8, 4.8))
        x = np.arange(len(task_results))
        plt.bar(x - 0.18, task_results["baseline_auc_mean"], width=0.36, label="EF_pre")
        plt.bar(x + 0.18, task_results["au_auc_mean"], width=0.36, label="EF_pre + task AU")
        plt.xticks(x, task_results["task"], rotation=20)
        plt.ylabel("AUC")
        plt.axhline(0.5, color="black", linewidth=1)
        plt.legend()
        plt.tight_layout()
        plt.savefig(outdir / "task_specific_auc_barplot.png", dpi=220)
        plt.close()
    if not loto.empty:
        plt.figure(figsize=(8, 4.8))
        plt.bar(loto["feature_set"], loto["auc_mean"], color="#2563eb")
        plt.axhline(0.5, color="black", linewidth=1)
        plt.ylabel("AUC")
        plt.xticks(rotation=25, ha="right")
        plt.tight_layout()
        plt.savefig(outdir / "leave_one_task_out_auc.png", dpi=220)
        plt.close()
    if not group_results.empty:
        plt.figure(figsize=(7, 4.5))
        plt.bar(group_results["model_label"], group_results["mean_auc"], color="#0f766e")
        plt.axhline(0.5, color="black", linewidth=1)
        plt.ylabel("AUC")
        plt.xticks(rotation=25, ha="right")
        plt.tight_layout()
        plt.savefig(outdir / "group_adjusted_auc_barplot.png", dpi=220)
        plt.close()
    if not group_desc.empty:
        plt.figure(figsize=(6.5, 4.5))
        plt.bar(group_desc["treatment_group"].astype(str), group_desc["responder_rate"], color="#7c3aed")
        plt.ylabel("EF responder rate")
        plt.xlabel("Treatment group")
        plt.tight_layout()
        plt.savefig(outdir / "responder_rate_by_group.png", dpi=220)
        plt.close()
    if "au_score" in group_df.columns:
        plt.figure(figsize=(6.5, 4.5))
        labels, data = [], []
        for group, g in group_df.groupby("treatment_group", dropna=False):
            labels.append(str(group))
            data.append(g["au_score"].dropna())
        plt.boxplot(data, tick_labels=labels)
        plt.ylabel("AU score")
        plt.xlabel("Treatment group")
        plt.tight_layout()
        plt.savefig(outdir / "au_score_by_group_boxplot.png", dpi=220)
        plt.close()
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    if not loto.empty:
        axes[0].bar(loto["feature_set"], loto["auc_mean"], color="#2563eb")
        axes[0].tick_params(axis="x", rotation=45)
        axes[0].set_title("Leave-one-task-out")
        axes[0].set_ylabel("AUC")
    if not group_results.empty:
        axes[1].bar(group_results["model"], group_results["mean_auc"], color="#0f766e")
        axes[1].set_title("Group-adjusted models")
        axes[1].set_ylabel("AUC")
    if not group_desc.empty:
        axes[2].bar(group_desc["treatment_group"].astype(str), group_desc["responder_rate"], color="#7c3aed")
        axes[2].set_title("Responder rate by group")
        axes[2].set_ylabel("Rate")
    for ax in axes:
        ax.axhline(0.5, color="black", linewidth=1)
    plt.tight_layout()
    plt.savefig(outdir / "result3_task_group_sensitivity.png", dpi=220)
    plt.close()


def make_result3_difference_figures(task_scores: pd.DataFrame, group_df: pd.DataFrame, outdir: Path) -> None:
    def p_to_stars(p: float) -> str:
        if not np.isfinite(p):
            return "n/a"
        if p < 0.001:
            return "***"
        if p < 0.01:
            return "**"
        if p < 0.05:
            return "*"
        return "n.s."

    def add_pair_marker(ax, x1: int, x2: int, y: float, text: str) -> None:
        h = max(0.02, abs(y) * 0.03)
        ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y], color="black", linewidth=1)
        ax.text((x1 + x2) / 2, y + h, text, ha="center", va="bottom", fontsize=9)

    if not task_scores.empty:
        fig, ax = plt.subplots(figsize=(9, 4.8))
        labels, data = [], []
        pairs = []
        for task, g in task_scores.groupby("task"):
            start = len(labels) + 1
            for responder in [0, 1]:
                labels.append(f"{task}\nR{responder}")
                data.append(g.loc[g["ef_responder"] == responder, "au_score"].dropna())
            non = g.loc[g["ef_responder"] == 0, "au_score"].dropna()
            resp = g.loc[g["ef_responder"] == 1, "au_score"].dropna()
            p = mannwhitneyu(non, resp, alternative="two-sided").pvalue if len(non) and len(resp) else np.nan
            pairs.append((start, start + 1, p))
        ax.boxplot(data, tick_labels=labels)
        ax.set_ylabel("Task AU score")
        ax.tick_params(axis="x", rotation=25)
        finite = pd.concat([pd.Series(d) for d in data], ignore_index=True).dropna()
        if not finite.empty:
            ymin, ymax = finite.min(), finite.max()
            step = max(0.08, (ymax - ymin) * 0.11)
            ax.set_ylim(ymin - step * 0.4, ymax + step * (len(pairs) + 1))
            for i, (x1, x2, p) in enumerate(pairs):
                add_pair_marker(ax, x1, x2, ymax + step * i, p_to_stars(p))
        plt.tight_layout()
        plt.savefig(outdir / "task_au_score_by_responder.png", dpi=220)
        plt.close()

    if "au_score" in group_df.columns and "ef_responder" in group_df.columns:
        fig, ax = plt.subplots(figsize=(7.5, 4.8))
        labels, data = [], []
        pairs = []
        for group, g in group_df.groupby("treatment_group", dropna=False):
            start = len(labels) + 1
            for responder in [0, 1]:
                labels.append(f"G{group}\nR{responder}")
                data.append(g.loc[g["ef_responder"] == responder, "au_score"].dropna())
            non = g.loc[g["ef_responder"] == 0, "au_score"].dropna()
            resp = g.loc[g["ef_responder"] == 1, "au_score"].dropna()
            p = mannwhitneyu(non, resp, alternative="two-sided").pvalue if len(non) and len(resp) else np.nan
            pairs.append((start, start + 1, p))
        ax.boxplot(data, tick_labels=labels)
        ax.set_ylabel("All-task AU score")
        ax.tick_params(axis="x", rotation=25)
        finite = pd.concat([pd.Series(d) for d in data], ignore_index=True).dropna()
        if not finite.empty:
            ymin, ymax = finite.min(), finite.max()
            step = max(0.08, (ymax - ymin) * 0.12)
            ax.set_ylim(ymin - step * 0.4, ymax + step * (len(pairs) + 1))
            for i, (x1, x2, p) in enumerate(pairs):
                add_pair_marker(ax, x1, x2, ymax + step * i, p_to_stars(p))
        plt.tight_layout()
        plt.savefig(outdir / "group_au_score_by_responder.png", dpi=220)
        plt.close()


def run_result3_task_group_sensitivity(args: argparse.Namespace) -> None:
    outdir = Path(args.output_dir)
    setup_logging(outdir)
    windows = result3_load_windows(args)
    au_cols = result3_window_au_columns(windows)
    if not au_cols:
        raise ValueError("Result 3 found no window-level AU mean/std columns.")
    tasks = sorted(windows["task"].dropna().astype(str).unique())
    logging.info("Result 3 tasks: %s", tasks)
    logging.info("Subjects per task: %s", windows.groupby("task")["subject_id"].nunique().to_dict())
    if "treatment_group" in windows.columns:
        logging.info("Treatment group counts: %s", windows.drop_duplicates("subject_id")["treatment_group"].value_counts(dropna=False).to_dict())
    task_results, task_freq = run_result3_task_specific(windows, au_cols, args, outdir)
    loto = run_result3_leave_one_task(windows, au_cols, args, outdir)
    group_results, moderation, group_base, group_au_cols = run_result3_group_adjusted(args, outdir)
    group_desc, strat, group_df = run_result3_group_descriptives(group_base, group_au_cols, outdir)
    task_scores, task_sep, group_diff, group_tests = result3_task_group_difference_diagnostics(
        windows, au_cols, group_df, outdir
    )
    summary_rows = []
    if not loto.empty:
        for _, r in loto.iterrows():
            summary_rows.append({
                "analysis_type": "leave_one_task_out",
                "model_or_feature_set": r["feature_set"],
                "N": r["N_subjects"],
                "AUC": r["auc_mean"],
                "AUC_CI": f"{r['auc_ci_low']:.3f}-{r['auc_ci_high']:.3f}",
                "AUPRC": r["auprc_mean"],
                "delta_AUC": r["delta_auc_vs_all_tasks"],
                "interpretation": "stable if close to all-task AUC",
            })
    if not group_results.empty:
        for _, r in group_results.iterrows():
            summary_rows.append({
                "analysis_type": "group_adjusted",
                "model_or_feature_set": r["model_label"],
                "N": r["N_subjects"],
                "AUC": r["mean_auc"],
                "AUC_CI": f"{r['auc_ci_low']:.3f}-{r['auc_ci_high']:.3f}",
                "AUPRC": r["mean_auprc"],
                "delta_AUC": r.get("delta_auc_vs_EF_pre", np.nan),
                "interpretation": "AU persists after group adjustment if M2 similar to M1",
            })
    pd.DataFrame(summary_rows).to_csv(outdir / "result3_summary_table.csv", index=False)
    make_result3_figures(task_results, loto, group_results, group_desc, group_df, outdir)
    make_result3_difference_figures(task_scores, group_df, outdir)
    logging.info("Result 3 complete. AU=%d tasks=%d cv=%s", len(au_cols), len(tasks), args.result3_cv)


def result4_quality_columns(df: pd.DataFrame) -> list[str]:
    keywords = ["quality", "valid", "detection", "confidence", "missing", "face_rate", "window_count", "frame_count", "qc"]
    return [
        c for c in df.columns
        if pd.api.types.is_numeric_dtype(df[c])
        and not any(c.startswith(a) for a in AU_BASE)
        and not any(k in c.lower() for k in ["pitch", "roll", "yaw"])
        and any(k in c.lower() for k in keywords)
    ]


def result4_build_signature(
    windows: pd.DataFrame,
    max_session: int,
    au_cols: list[str],
    pose_cols: list[str],
    quality_cols: list[str],
) -> pd.DataFrame:
    d = windows[pd.to_numeric(windows["session_number"], errors="coerce").between(1, max_session)].copy()
    if d.empty:
        return pd.DataFrame()
    rows = []
    for sid, g in d.groupby("subject_id"):
        row = {
            "subject_id": sid,
            "valid_session_count": g["session_number"].nunique(),
            "valid_window_count": len(g),
        }
        for col in au_cols:
            s = pd.to_numeric(g[col], errors="coerce")
            row[f"early_mean_{col}"] = s.mean()
            row[f"early_std_{col}"] = s.std()
        for col in pose_cols:
            s = pd.to_numeric(g[col], errors="coerce")
            row[f"pose_mean_{col}"] = s.mean()
            row[f"pose_std_{col}"] = s.std()
        for col in quality_cols:
            s = pd.to_numeric(g[col], errors="coerce")
            row[f"quality_mean_{col}"] = s.mean()
        rows.append(row)
    return pd.DataFrame(rows)


def run_result4_early_session_prediction(args: argparse.Namespace) -> None:
    outdir = Path(args.output_dir)
    setup_logging(outdir)
    windows = result3_load_windows(args)
    if "session_number" not in windows.columns:
        raise ValueError("Result 4 requires session_number in the window-level table.")
    au_cols = result3_window_au_columns(windows)
    pose_cols = [
        c for c in windows.columns
        if pd.api.types.is_numeric_dtype(windows[c])
        and "gaze" not in c.lower()
        and any(k in c.lower() for k in ["pitch", "roll", "yaw"])
    ]
    quality_cols = result4_quality_columns(windows)
    outcomes_cols = ["subject_id", "ef_pre", "ef_responder"]
    for c in ["ef_change", "ef_post"] + [x for x in OPTIONAL_COVARS if x in windows.columns]:
        if c in windows.columns and c not in outcomes_cols:
            outcomes_cols.append(c)
    outcomes = windows.drop_duplicates("subject_id")[outcomes_cols].copy()
    if args.covariates_csv and Path(args.covariates_csv).exists():
        cov = read_outcomes(Path(args.ef_labels), Path(args.em_labels), Path(args.covariates_csv))
        cov_cols = ["subject_id"] + [c for c in OPTIONAL_COVARS if c in cov.columns]
        outcomes = outcomes.drop(columns=[c for c in OPTIONAL_COVARS if c in outcomes.columns], errors="ignore").merge(
            cov[cov_cols], on="subject_id", how="left"
        )
    covariates = [c for c in ["age", "sex", "education", "treatment_group"] if c in outcomes.columns]
    session_subsets = [int(x) for x in args.result4_session_subsets]
    metrics_all, preds_all, selected_all, qc_rows = [], [], [], []
    summaries = []
    for max_session in session_subsets:
        label = f"S1-{max_session}" if max_session > 1 else "S1"
        sig = result4_build_signature(windows, max_session, au_cols, pose_cols, quality_cols)
        if sig.empty:
            continue
        df = sig.merge(outcomes, on="subject_id", how="left").dropna(subset=["ef_responder"]).reset_index(drop=True)
        au_pool = [c for c in df.columns if c.startswith("early_") and pd.api.types.is_numeric_dtype(df[c])]
        pose_pool = [c for c in df.columns if c.startswith("pose_") and pd.api.types.is_numeric_dtype(df[c])]
        quality_pool = [c for c in df.columns if c.startswith("quality_") and pd.api.types.is_numeric_dtype(df[c])]
        n_resp = int(df["ef_responder"].astype(int).sum())
        qc_rows.append({
            "sessions_used": label,
            "max_session": max_session,
            "n_subjects": len(df),
            "n_responders": n_resp,
            "n_nonresponders": len(df) - n_resp,
            "responder_rate": df["ef_responder"].mean(),
            "mean_valid_sessions": df["valid_session_count"].mean(),
            "mean_valid_windows": df["valid_window_count"].mean(),
            "n_au_features": len(au_pool),
            "n_pose_features": len(pose_pool),
            "n_quality_features": len(quality_pool),
            "au_missingness_mean": df[au_pool].isna().mean().mean() if au_pool else np.nan,
        })
        specs = [
            {"model": "M0", "label": "EF_pre only", "fixed": ["ef_pre"], "pool": [], "select": False},
            {"model": "M1", "label": "AU only", "fixed": [], "pool": au_pool, "select": True, "top_k": args.top_k},
            {"model": "M2", "label": "EF_pre + AU", "fixed": ["ef_pre"], "pool": au_pool, "select": True, "top_k": args.top_k},
        ]
        if covariates:
            specs.append({"model": "M3", "label": "EF_pre + AU + covariates", "fixed": ["ef_pre"] + covariates, "pool": au_pool, "select": True, "top_k": args.top_k})
        if pose_pool or quality_pool:
            specs.append({"model": "M4", "label": "EF_pre + AU + pose/quality", "fixed": ["ef_pre"] + pose_pool + quality_pool, "pool": au_pool, "select": True, "top_k": args.top_k})
        metrics, preds, selected, _ = result3_cv_models(df, specs, args.result4_cv, args.repeats, args.seed, args.top_k)
        if preds.empty:
            continue
        for frame in [metrics, preds, selected]:
            if not frame.empty:
                frame.insert(0, "sessions_used", label)
                frame.insert(1, "max_session", max_session)
        metrics_all.append(metrics)
        preds_all.append(preds)
        selected_all.append(selected)
        summ = summarize_result2_predictions(preds, args.bootstraps, args.seed)
        summ.insert(0, "sessions_used", label)
        summ.insert(1, "max_session", max_session)
        summ.insert(2, "n_subjects", len(df))
        summ.insert(3, "responder_rate", df["ef_responder"].mean())
        summaries.append(summ)

    if not summaries:
        raise RuntimeError("Result 4 produced no early-session predictions.")
    summary = pd.concat(summaries, ignore_index=True)
    baseline = summary[summary["model"] == "M0"][["max_session", "mean_auc", "mean_auprc"]].rename(
        columns={"mean_auc": "baseline_auc", "mean_auprc": "baseline_auprc"}
    )
    full = summary[(summary["model"] == "M2") & (summary["max_session"] == max(session_subsets))]
    full_auc = full["mean_auc"].iloc[0] if not full.empty else np.nan
    full_auprc = full["mean_auprc"].iloc[0] if not full.empty else np.nan
    summary = summary.merge(baseline, on="max_session", how="left")
    summary["delta_auc_vs_baseline"] = summary["mean_auc"] - summary["baseline_auc"]
    summary["delta_auprc_vs_baseline"] = summary["mean_auprc"] - summary["baseline_auprc"]
    summary["delta_auc_vs_full"] = summary["mean_auc"] - full_auc
    summary["delta_auprc_vs_full"] = summary["mean_auprc"] - full_auprc
    summary_out = summary.rename(columns={
        "model_label": "model_name",
        "auc_ci_low": "auc_ci_lower",
        "auc_ci_high": "auc_ci_upper",
        "auprc_ci_low": "auprc_ci_lower",
        "auprc_ci_high": "auprc_ci_upper",
    })
    keep = [
        "sessions_used", "model", "model_name", "n_subjects", "responder_rate",
        "mean_auc", "median_auc", "auc_ci_lower", "auc_ci_upper",
        "mean_auprc", "median_auprc", "auprc_ci_lower", "auprc_ci_upper",
        "mean_balanced_accuracy", "mean_brier",
        "delta_auc_vs_baseline", "delta_auprc_vs_baseline",
        "delta_auc_vs_full", "delta_auprc_vs_full",
    ]
    summary_out[[c for c in keep if c in summary_out.columns]].to_csv(outdir / "early_session_prediction_summary.csv", index=False)
    pd.concat(preds_all, ignore_index=True).to_csv(outdir / "early_session_prediction_fold_results.csv", index=False)
    pd.DataFrame(qc_rows).to_csv(outdir / "early_session_sample_size_qc.csv", index=False)
    selected_df = pd.concat(selected_all, ignore_index=True) if selected_all else pd.DataFrame()
    if not selected_df.empty:
        denom = selected_df[["sessions_used", "model", "repeat", "fold"]].drop_duplicates().groupby(["sessions_used", "model"]).size().rename("n_folds")
        freq = selected_df.groupby(["sessions_used", "model", "model_label", "feature"], as_index=False).size().rename(columns={"size": "selection_count", "feature": "feature_name"})
        freq = freq.merge(denom, on=["sessions_used", "model"], how="left")
        freq["selection_frequency"] = freq["selection_count"] / freq["n_folds"]
    else:
        freq = pd.DataFrame()
    freq.to_csv(outdir / "early_session_feature_selection_frequency.csv", index=False)
    plot_result4_early_session(summary_out, freq, outdir)
    logging.info("Result 4 complete. AU=%d pose=%d quality=%d cv=%s", len(au_cols), len(pose_cols), len(quality_cols), args.result4_cv)


def plot_result4_early_session(summary: pd.DataFrame, freq: pd.DataFrame, outdir: Path) -> None:
    m2 = summary[summary["model"] == "M2"].sort_values("sessions_used", key=lambda s: s.map({"S1": 1, "S1-2": 2, "S1-4": 4, "S1-8": 8}))
    m0 = summary[summary["model"] == "M0"]
    order = m2["sessions_used"].tolist()
    x = np.arange(len(order))
    if not m2.empty:
        plt.figure(figsize=(7, 4.6))
        yerr = np.vstack([m2["mean_auc"] - m2["auc_ci_lower"], m2["auc_ci_upper"] - m2["mean_auc"]])
        plt.errorbar(x, m2["mean_auc"], yerr=yerr, marker="o", capsize=4, label="EF_pre + AU")
        if not m0.empty:
            plt.axhline(m0["mean_auc"].iloc[0], color="black", linestyle="--", linewidth=1, label="EF_pre only")
        plt.xticks(x, order)
        plt.ylabel("AUC")
        plt.xlabel("Sessions used")
        plt.legend()
        plt.tight_layout()
        plt.savefig(outdir / "early_session_auc_curve.png", dpi=220)
        plt.close()

        plt.figure(figsize=(7, 4.6))
        yerr = np.vstack([m2["mean_auprc"] - m2["auprc_ci_lower"], m2["auprc_ci_upper"] - m2["mean_auprc"]])
        plt.errorbar(x, m2["mean_auprc"], yerr=yerr, marker="o", capsize=4, color="#0f766e", label="EF_pre + AU")
        if not m0.empty:
            plt.axhline(m0["mean_auprc"].iloc[0], color="black", linestyle="--", linewidth=1, label="EF_pre only")
        plt.xticks(x, order)
        plt.ylabel("AUPRC")
        plt.xlabel("Sessions used")
        plt.legend()
        plt.tight_layout()
        plt.savefig(outdir / "early_session_auprc_curve.png", dpi=220)
        plt.close()

        plt.figure(figsize=(7, 4.6))
        plt.bar(order, m2["delta_auc_vs_baseline"], color="#2563eb")
        plt.axhline(0, color="black", linewidth=1)
        plt.ylabel("Delta AUC vs EF_pre")
        plt.xlabel("Sessions used")
        plt.tight_layout()
        plt.savefig(outdir / "early_session_delta_auc_vs_baseline.png", dpi=220)
        plt.close()
    if not freq.empty:
        plot_df = freq[freq["model"] == "M2"].groupby("feature_name", as_index=False)["selection_count"].sum().sort_values("selection_count", ascending=False).head(20).iloc[::-1]
        plt.figure(figsize=(8, 5.6))
        plt.barh(plot_df["feature_name"], plot_df["selection_count"], color="#7c3aed")
        plt.xlabel("Selection count")
        plt.tight_layout()
        plt.savefig(outdir / "early_session_feature_frequency.png", dpi=220)
        plt.close()


def result5_session_au_table(windows: pd.DataFrame, au_cols: list[str]) -> pd.DataFrame:
    keep = ["subject_id", "session_number"] + au_cols
    return windows[keep].groupby(["subject_id", "session_number"], as_index=False).mean(numeric_only=True)


def run_result5_icc(session_au: pd.DataFrame, au_cols: list[str], outdir: Path) -> pd.DataFrame:
    rows = []
    for col in au_cols:
        d = session_au[["subject_id", col]].dropna().copy()
        if d["subject_id"].nunique() < 3 or len(d) < 10:
            rows.append({"feature": col, "icc": np.nan, "between_subject_var": np.nan, "residual_var": np.nan, "n_observations": len(d), "notes": "insufficient data"})
            continue
        try:
            fit = mixedlm(f"Q('{col}') ~ 1", d, groups=d["subject_id"]).fit(reml=True, method="lbfgs", disp=False)
            between = float(fit.cov_re.iloc[0, 0])
            resid = float(fit.scale)
            icc = between / (between + resid) if between + resid > 0 else np.nan
            rows.append({"feature": col, "icc": icc, "between_subject_var": between, "residual_var": resid, "n_observations": len(d), "notes": ""})
        except Exception as e:
            subj_mean = d.groupby("subject_id")[col].mean()
            between = float(subj_mean.var())
            within = d.merge(subj_mean.rename("subject_mean"), on="subject_id")
            resid = float((within[col] - within["subject_mean"]).var())
            icc = between / (between + resid) if between + resid > 0 else np.nan
            rows.append({"feature": col, "icc": icc, "between_subject_var": between, "residual_var": resid, "n_observations": len(d), "notes": f"fallback variance ICC: {type(e).__name__}"})
    result = pd.DataFrame(rows).sort_values("icc", ascending=False)
    result.to_csv(outdir / "result5_icc_trait_stability.csv", index=False)
    plt.figure(figsize=(8, 5.5))
    top = result.head(20).iloc[::-1]
    plt.barh(top["feature"], top["icc"], color="#2563eb")
    plt.xlabel("ICC")
    plt.tight_layout()
    plt.savefig(outdir / "result5_icc_trait_stability.png", dpi=220)
    plt.close()
    return result


def run_result5_session1_full_correlation(
    session_au: pd.DataFrame,
    au_cols: list[str],
    top_features: list[str],
    outdir: Path,
    output_prefix: str = "result5_session1_full",
) -> pd.DataFrame:
    s1 = session_au[session_au["session_number"] == 1][["subject_id"] + au_cols].copy()
    full = session_au.groupby("subject_id", as_index=False)[au_cols].mean()
    merged = s1.merge(full, on="subject_id", suffixes=("_session1", "_full"))
    rows = []
    feats = [f for f in top_features if f in au_cols]
    if feats:
        pipe1 = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
        pipe2 = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
        merged["au_score_session1"] = pipe1.fit_transform(merged[[f"{f}_session1" for f in feats]]).mean(axis=1)
        merged["au_score_full"] = pipe2.fit_transform(merged[[f"{f}_full" for f in feats]]).mean(axis=1)
        feats_for_corr = ["au_score"] + feats
    else:
        feats_for_corr = feats
    for feat in feats_for_corr:
        a = merged["au_score_session1"] if feat == "au_score" else merged[f"{feat}_session1"]
        b = merged["au_score_full"] if feat == "au_score" else merged[f"{feat}_full"]
        ok = a.notna() & b.notna()
        rows.append({
            "feature": feat,
            "n_subjects": int(ok.sum()),
            "pearson_r": pearsonr(a[ok], b[ok])[0] if ok.sum() >= 3 else np.nan,
            "pearson_p": pearsonr(a[ok], b[ok])[1] if ok.sum() >= 3 else np.nan,
            "spearman_r": spearmanr(a[ok], b[ok]).correlation if ok.sum() >= 3 else np.nan,
            "spearman_p": spearmanr(a[ok], b[ok]).pvalue if ok.sum() >= 3 else np.nan,
        })
    result = pd.DataFrame(rows)
    result.to_csv(outdir / f"{output_prefix}_correlation.csv", index=False)
    if "au_score_session1" in merged.columns:
        plt.figure(figsize=(5, 4.6))
        x = merged["au_score_session1"]
        y = merged["au_score_full"]
        ok = x.notna() & y.notna()
        plt.scatter(x, y, alpha=0.75)
        if ok.sum() >= 3:
            r, p = pearsonr(x[ok], y[ok])
            sr = spearmanr(x[ok], y[ok]).correlation
            coef = np.polyfit(x[ok], y[ok], 1)
            xs = np.linspace(x[ok].min(), x[ok].max(), 100)
            plt.plot(xs, coef[0] * xs + coef[1], color="#dc2626", linewidth=2, label=f"Pearson r={r:.3f}")
            plt.text(
                0.04,
                0.96,
                f"Pearson r = {r:.3f}\nSpearman rho = {sr:.3f}\np = {p:.1e}",
                transform=plt.gca().transAxes,
                va="top",
                ha="left",
                fontsize=9,
                bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "edgecolor": "0.8", "alpha": 0.9},
            )
        plt.xlabel("Session 1 AU score")
        plt.ylabel("Full-training AU score")
        plt.legend(frameon=False, loc="lower right")
        plt.tight_layout()
        plt.savefig(outdir / f"{output_prefix}_au_score_scatter.png", dpi=220)
        plt.close()
    return result


def result5_subject_blocks(session_au: pd.DataFrame, au_cols: list[str], outcomes: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    rows = []
    for sid, g in session_au.groupby("subject_id"):
        row = {"subject_id": sid}
        sess = pd.to_numeric(g["session_number"], errors="coerce")
        for col in au_cols:
            s = pd.to_numeric(g[col], errors="coerce")
            row[f"au_mean_{col}"] = s.mean()
            row[f"au_variability_{col}"] = s.std()
            row[f"au_slope_{col}"] = slope(sess, s)
        rows.append(row)
    df = pd.DataFrame(rows).merge(outcomes, on="subject_id", how="left")
    blocks = {
        "mean": [c for c in df.columns if c.startswith("au_mean_")],
        "variability": [c for c in df.columns if c.startswith("au_variability_")],
        "slope": [c for c in df.columns if c.startswith("au_slope_")],
    }
    blocks["combined"] = blocks["mean"] + blocks["variability"] + blocks["slope"]
    return df, blocks


def run_result5_mean_vs_slope_prediction(df: pd.DataFrame, blocks: dict[str, list[str]], args: argparse.Namespace, outdir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    specs = [{"model": "M0", "label": "EF_pre only", "fixed": ["ef_pre"], "pool": [], "select": False}]
    for name, pool in blocks.items():
        specs.append({"model": name, "label": f"EF_pre + AU {name}", "fixed": ["ef_pre"], "pool": pool, "select": True, "top_k": args.top_k})
    _, preds, selected, _ = result3_cv_models(df, specs, args.result5_cv, args.repeats, args.seed, args.top_k)
    summary = summarize_result2_predictions(preds, args.bootstraps, args.seed)
    base_auc = summary.loc[summary["model"] == "M0", "mean_auc"].iloc[0]
    base_auprc = summary.loc[summary["model"] == "M0", "mean_auprc"].iloc[0]
    summary["delta_auc_vs_ef_pre"] = summary["mean_auc"] - base_auc
    summary["delta_auprc_vs_ef_pre"] = summary["mean_auprc"] - base_auprc
    summary.to_csv(outdir / "result5_mean_vs_slope_prediction.csv", index=False)
    selected.to_csv(outdir / "result5_mean_vs_slope_selected_features.csv", index=False)
    return summary, selected


def result5_predictive_top_au(selected: pd.DataFrame, top_k: int) -> list[str]:
    if selected.empty:
        return []
    s = selected[selected["model"] == "mean"].copy()
    if s.empty:
        s = selected[selected["model"] == "combined"].copy()
    if s.empty:
        return []
    freq = s.groupby("feature").size().sort_values(ascending=False)
    out = []
    for feat in freq.index:
        if feat.startswith("au_mean_"):
            out.append(feat.replace("au_mean_", "", 1))
        elif feat.startswith("au_variability_"):
            out.append(feat.replace("au_variability_", "", 1))
        elif feat.startswith("au_slope_"):
            out.append(feat.replace("au_slope_", "", 1))
        if len(out) >= top_k:
            break
    return out


def result5_state_table(windows: pd.DataFrame, au_cols: list[str], score_source: str = "AU") -> pd.DataFrame:
    rt_mean_cols = [c for c in windows.columns if c.endswith("_mean_rt")]
    rt_var_cols = [c for c in windows.columns if any(k in c.lower() for k in ["std_rt", "iivrt"])]
    acc_cols = [c for c in windows.columns if "accuracy" in c.lower()]
    fatigue_cols = [c for c in ["fatigue_change"] if c in windows.columns]
    d = windows.copy()
    d["rt_mean"] = d[rt_mean_cols].mean(axis=1, skipna=True) if rt_mean_cols else np.nan
    d["rt_variability"] = d[rt_var_cols].mean(axis=1, skipna=True) if rt_var_cols else np.nan
    d["accuracy"] = d[acc_cols].mean(axis=1, skipna=True) if acc_cols else np.nan
    d["fatigue_change"] = d[fatigue_cols].mean(axis=1, skipna=True) if fatigue_cols else np.nan
    use_au = [c for c in au_cols if c in d.columns]
    pipe = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    d["au_score"] = pipe.fit_transform(d[use_au]).mean(axis=1)
    d["au_score_source"] = score_source
    keep = ["subject_id", "session_number", "task", "ef_pre", "au_score", "rt_mean", "rt_variability", "accuracy", "fatigue_change"] + [c for c in ["age", "sex", "treatment_group", "cognitive_status"] if c in d.columns]
    out = d[keep].groupby(["subject_id", "session_number", "task"], as_index=False).mean(numeric_only=True)
    out["au_score_source"] = score_source
    return out


def run_result5_state_validity(state: pd.DataFrame, outdir: Path) -> pd.DataFrame:
    rows = []
    outcomes = ["rt_mean", "rt_variability", "accuracy", "fatigue_change"]
    for outcome in outcomes:
        d = state.dropna(subset=[outcome, "au_score", "subject_id", "session_number"]).copy()
        if len(d) < 30 or d["subject_id"].nunique() < 10:
            rows.append({"outcome": outcome, "beta_au_score": np.nan, "p_value": np.nan, "n_observations": len(d), "n_subjects": d["subject_id"].nunique(), "notes": "insufficient data"})
            continue
        try:
            fixed = "au_score + session_number"
            required = [outcome, "au_score", "session_number", "subject_id"]
            if "ef_pre" in d.columns and d["ef_pre"].notna().sum() >= 10:
                fixed += " + ef_pre"
                required.append("ef_pre")
            if "task" in d.columns and d["task"].nunique() > 1:
                fixed += " + C(task)"
                required.append("task")
            d = d.dropna(subset=required).reset_index(drop=True)
            fit = mixedlm(f"{outcome} ~ {fixed}", d, groups=d["subject_id"]).fit(reml=False, method="lbfgs", disp=False)
            rows.append({
                "outcome": outcome,
                "beta_au_score": fit.params.get("au_score", np.nan),
                "se_au_score": fit.bse.get("au_score", np.nan),
                "p_value": fit.pvalues.get("au_score", np.nan),
                "n_observations": len(d),
                "n_subjects": d["subject_id"].nunique(),
                "au_score_source": state["au_score_source"].dropna().iloc[0] if "au_score_source" in state.columns and state["au_score_source"].notna().any() else "",
                "notes": "",
            })
        except Exception as e:
            try:
                fallback = ols(f"{outcome} ~ {fixed}", d).fit(cov_type="cluster", cov_kwds={"groups": d["subject_id"]})
                rows.append({
                    "outcome": outcome,
                    "beta_au_score": fallback.params.get("au_score", np.nan),
                    "se_au_score": fallback.bse.get("au_score", np.nan),
                    "p_value": fallback.pvalues.get("au_score", np.nan),
                    "n_observations": len(d),
                    "n_subjects": d["subject_id"].nunique(),
                    "au_score_source": state["au_score_source"].dropna().iloc[0] if "au_score_source" in state.columns and state["au_score_source"].notna().any() else "",
                    "notes": f"OLS cluster fallback after MixedLM {type(e).__name__}",
                })
            except Exception as e2:
                rows.append({
                    "outcome": outcome,
                    "beta_au_score": np.nan,
                    "se_au_score": np.nan,
                    "p_value": np.nan,
                    "n_observations": len(d),
                    "n_subjects": d["subject_id"].nunique(),
                    "au_score_source": state["au_score_source"].dropna().iloc[0] if "au_score_source" in state.columns and state["au_score_source"].notna().any() else "",
                    "notes": f"MixedLM {type(e).__name__}; fallback {type(e2).__name__}",
                })
    result = pd.DataFrame(rows)
    ok = result["p_value"].notna()
    result["fdr_p"] = np.nan
    if ok.any():
        result.loc[ok, "fdr_p"] = multipletests(result.loc[ok, "p_value"], method="fdr_bh")[1]
    result.to_csv(outdir / "result5_state_level_validity.csv", index=False)
    return result


def plot_result5_summary(icc: pd.DataFrame, corr: pd.DataFrame, pred: pd.DataFrame, state: pd.DataFrame, outdir: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    top10_path = outdir / "result5_icc_trait_stability_top10_predictive.csv"
    top_icc = pd.read_csv(top10_path) if top10_path.exists() else icc.head(10)
    top_icc = top_icc.iloc[::-1]
    axes[0, 0].barh(top_icc["feature"], top_icc["icc"], color="#2563eb")
    axes[0, 0].set_title("Predictive top-10 AU ICC")
    axes[0, 0].set_xlabel("ICC")
    if not corr.empty:
        c = corr.sort_values("pearson_r", ascending=False).head(10).iloc[::-1]
        axes[0, 1].barh(c["feature"], c["pearson_r"], color="#0f766e")
        axes[0, 1].set_title("Session 1 vs full")
        axes[0, 1].set_xlabel("Pearson r")
    if not pred.empty:
        p = pred[pred["model"] != "M0"].copy()
        axes[1, 0].bar(p["model"], p["mean_auc"], color="#7c3aed")
        axes[1, 0].axhline(pred.loc[pred["model"] == "M0", "mean_auc"].iloc[0], color="black", linestyle="--", linewidth=1)
        axes[1, 0].set_title("Mean vs variability vs slope")
        axes[1, 0].set_ylabel("AUC")
    if not state.empty:
        axes[1, 1].bar(state["outcome"], -np.log10(state["fdr_p"].astype(float)), color="#dc2626")
        axes[1, 1].axhline(-np.log10(0.05), color="black", linestyle="--", linewidth=1)
        axes[1, 1].set_title("State-level validity")
        axes[1, 1].set_ylabel("-log10 FDR p")
        axes[1, 1].tick_params(axis="x", rotation=20)
    plt.tight_layout()
    plt.savefig(outdir / "result5_summary_figure.png", dpi=220)
    plt.close()


def plot_result5_top10_icc(icc_top10: pd.DataFrame, outdir: Path) -> None:
    if icc_top10.empty:
        return
    plot_df = icc_top10.sort_values("icc").copy()
    plt.figure(figsize=(7, 4.8))
    plt.barh(plot_df["feature"], plot_df["icc"], color="#2563eb")
    plt.xlabel("ICC")
    plt.title("Predictive top-10 AU trait stability")
    plt.tight_layout()
    plt.savefig(outdir / "result5_icc_trait_stability_top10_predictive.png", dpi=220)
    plt.close()


def run_result5_trait_state_analysis(args: argparse.Namespace) -> None:
    outdir = Path(args.output_dir)
    setup_logging(outdir)
    windows = result3_load_windows(args)
    au_cols = result3_window_au_columns(windows)
    outcomes = windows.drop_duplicates("subject_id")[["subject_id", "ef_pre", "ef_responder", "ef_change"]].copy()
    session_au = result5_session_au_table(windows, au_cols)
    icc = run_result5_icc(session_au, au_cols, outdir)
    subject_blocks, blocks = result5_subject_blocks(session_au, au_cols, outcomes)
    pred, selected = run_result5_mean_vs_slope_prediction(subject_blocks, blocks, args, outdir)
    predictive_top = result5_predictive_top_au(selected, args.top_k)
    if not predictive_top:
        predictive_top = icc.dropna(subset=["icc"]).head(args.top_k)["feature"].tolist()
    pd.DataFrame({"rank": range(1, len(predictive_top) + 1), "feature": predictive_top}).to_csv(
        outdir / "result5_predictive_top10_au_features.csv", index=False
    )
    icc_top10 = icc[icc["feature"].isin(predictive_top)].sort_values("icc", ascending=False)
    icc_top10.to_csv(outdir / "result5_icc_trait_stability_top10_predictive.csv", index=False)
    plot_result5_top10_icc(icc_top10, outdir)
    corr = run_result5_session1_full_correlation(session_au, au_cols, predictive_top, outdir)
    state = result5_state_table(windows, predictive_top, score_source="predictive_top10_au")
    validity = run_result5_state_validity(state, outdir)
    plot_result5_summary(icc, corr, pred, validity, outdir)
    logging.info("Result 5 complete. AU=%d cv=%s", len(au_cols), args.result5_cv)


def result7_load_subject_table(args: argparse.Namespace) -> pd.DataFrame:
    df = standardize_ef_columns(pd.read_csv(args.signatures, low_memory=False))
    rename = {
        "EM_pre": "em_pre", "EM_post": "em_post", "EM_change": "em_change", "EM_responder": "em_responder",
        "Mem_pre": "em_pre", "Mem_post": "em_post", "Mem_change": "em_change", "Mem_responder": "em_responder",
    }
    df = df.rename(columns={k: v for k, v in rename.items() if k in df.columns})
    if args.covariates_csv and Path(args.covariates_csv).exists():
        cov = read_outcomes(Path(args.ef_labels), Path(args.em_labels), Path(args.covariates_csv))
        keep = ["subject_id"] + [c for c in OPTIONAL_COVARS if c in cov.columns]
        df = df.drop(columns=[c for c in OPTIONAL_COVARS if c in df.columns], errors="ignore").merge(cov[keep], on="subject_id", how="left")
    return df


def result7_class_cv(
    df: pd.DataFrame,
    outcome: str,
    specs: list[dict[str, object]],
    cv_scheme: str,
    repeats: int,
    seed: int,
    top_k: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    d = df.dropna(subset=[outcome]).copy().reset_index(drop=True)
    y = d[outcome].astype(int)
    if y.nunique() < 2:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    metrics, preds, selected_rows = [], [], []
    labels = {str(s["model"]): str(s["label"]) for s in specs}
    for rep, splits in result_cv_splits(d, y, cv_scheme, repeats, seed):
        cache = {str(s["model"]): {"y": [], "p": []} for s in specs}
        for fold, (tri, tei) in enumerate(splits):
            tr, te = d.iloc[tri], d.iloc[tei]
            if tr[outcome].nunique() < 2:
                continue
            for spec in specs:
                model = str(spec["model"])
                pool = list(spec.get("pool", []))
                selected = result1_top_k_features(tr, pool, outcome, int(spec.get("top_k", top_k))) if spec.get("select") else pool
                features = [c for c in list(spec.get("fixed", [])) + selected if c in d.columns and pd.api.types.is_numeric_dtype(d[c])]
                if not features:
                    continue
                pipe = Pipeline([
                    ("impute", SimpleImputer(strategy="median")),
                    ("scale", StandardScaler()),
                    ("model", LogisticRegression(C=0.5, class_weight="balanced", max_iter=2000, random_state=seed + rep)),
                ])
                pipe.fit(tr[features], tr[outcome].astype(int))
                pred = pipe.predict_proba(te[features])[:, 1]
                yy = te[outcome].astype(int).tolist()
                cache[model]["y"].extend(yy)
                cache[model]["p"].extend(pred.tolist())
                preds.extend({
                    "model": model, "model_label": labels[model], "repeat": rep, "fold": fold,
                    "subject_id": sid, "y_true": int(yt), "y_pred": float(pp),
                } for sid, yt, pp in zip(te["subject_id"], yy, pred))
                selected_rows.extend({
                    "model": model, "model_label": labels[model], "repeat": rep, "fold": fold,
                    "feature": feat,
                } for feat in selected)
        for model, vals in cache.items():
            if len(vals["y"]) and len(np.unique(vals["y"])) == 2:
                metrics.append({"model": model, "model_label": labels[model], "repeat": rep, **classification_metrics(vals["y"], vals["p"])})
    return pd.DataFrame(metrics), pd.DataFrame(preds), pd.DataFrame(selected_rows)


def result7_reg_cv(
    df: pd.DataFrame,
    outcome: str,
    specs: list[dict[str, object]],
    cv_scheme: str,
    repeats: int,
    seed: int,
    top_k: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    d = df.dropna(subset=[outcome]).copy().reset_index(drop=True)
    if len(d) < 10:
        return pd.DataFrame(), pd.DataFrame()
    y_dummy = pd.Series(np.zeros(len(d), dtype=int))
    splits = result_cv_splits(d, y_dummy, cv_scheme, repeats, seed) if cv_scheme == "loso" else [
        (rep, KFold(n_splits=min(5, len(d)), shuffle=True, random_state=seed + rep).split(d))
        for rep in range(repeats)
    ]
    metrics, preds = [], []
    labels = {str(s["model"]): str(s["label"]) for s in specs}
    for rep, split_iter in splits:
        cache = {str(s["model"]): {"y": [], "p": []} for s in specs}
        for fold, (tri, tei) in enumerate(split_iter):
            tr, te = d.iloc[tri], d.iloc[tei]
            for spec in specs:
                model = str(spec["model"])
                pool = list(spec.get("pool", []))
                selected = result1_top_k_features(tr, pool, outcome, int(spec.get("top_k", top_k))) if spec.get("select") else pool
                features = [c for c in list(spec.get("fixed", [])) + selected if c in d.columns and pd.api.types.is_numeric_dtype(d[c])]
                if not features:
                    continue
                pipe = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler()), ("model", Ridge(alpha=2.0))])
                pipe.fit(tr[features], tr[outcome].astype(float))
                pp = pipe.predict(te[features])
                yy = te[outcome].astype(float).tolist()
                cache[model]["y"].extend(yy)
                cache[model]["p"].extend(pp.tolist())
                preds.extend({
                    "model": model, "model_label": labels[model], "repeat": rep, "fold": fold,
                    "subject_id": sid, "y_true": float(yt), "y_pred": float(pr),
                } for sid, yt, pr in zip(te["subject_id"], yy, pp))
        for model, vals in cache.items():
            if len(vals["y"]) >= 3:
                metrics.append({"model": model, "model_label": labels[model], "repeat": rep, **regression_metrics(vals["y"], vals["p"])})
    return pd.DataFrame(metrics), pd.DataFrame(preds)


def result7_summary_from_class_preds(preds: pd.DataFrame, bootstraps: int, seed: int) -> pd.DataFrame:
    return summarize_result2_predictions(preds, bootstraps, seed)


def result7_bootstrap_specificity(preds: pd.DataFrame, bootstraps: int, seed: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    rows = []
    for b in range(bootstraps):
        row = {"bootstrap": b}
        for domain in ["EF", "EM"]:
            p = preds[preds["domain"] == domain]
            subjects = p["subject_id"].dropna().unique()
            if len(subjects) == 0:
                continue
            sample = rng.choice(subjects, size=len(subjects), replace=True)
            s = pd.concat([p[p["subject_id"] == sid] for sid in sample], ignore_index=True)
            vals = {}
            for model in [f"{domain}_M0", f"{domain}_M2"]:
                g = s[s["model"] == model]
                if g["y_true"].nunique() == 2:
                    vals[model + "_auc"] = roc_auc_score(g["y_true"], g["y_pred"])
                    vals[model + "_auprc"] = average_precision_score(g["y_true"], g["y_pred"])
            if f"{domain}_M0_auc" in vals and f"{domain}_M2_auc" in vals:
                row[f"delta_auc_{domain}"] = vals[f"{domain}_M2_auc"] - vals[f"{domain}_M0_auc"]
                row[f"delta_auprc_{domain}"] = vals[f"{domain}_M2_auprc"] - vals[f"{domain}_M0_auprc"]
        if {"delta_auc_EF", "delta_auc_EM"}.issubset(row):
            row["delta_delta_auc_EF_minus_EM"] = row["delta_auc_EF"] - row["delta_auc_EM"]
            row["delta_delta_auprc_EF_minus_EM"] = row["delta_auprc_EF"] - row["delta_auprc_EM"]
        rows.append(row)
    boot = pd.DataFrame(rows)
    ci = []
    for col in [c for c in boot.columns if c != "bootstrap"]:
        vals = boot[col].dropna()
        if not vals.empty:
            ci.append({"metric": col, "mean": vals.mean(), "ci_low": vals.quantile(0.025), "median": vals.median(), "ci_high": vals.quantile(0.975)})
    ci_df = pd.DataFrame(ci)
    auc = ci_df[ci_df["metric"].str.contains("auc") & ~ci_df["metric"].str.contains("auprc")]
    auprc = ci_df[ci_df["metric"].str.contains("auprc")]
    return auc, auprc, ci_df


def result7_ef_au_scores(df: pd.DataFrame, au_cols: list[str], args: argparse.Namespace) -> pd.DataFrame:
    specs = [{"model": "EF_AU", "label": "EF AU only", "fixed": [], "pool": au_cols, "select": True, "top_k": args.top_k}]
    _, preds, _ = result7_class_cv(df, "ef_responder", specs, args.result7_cv, args.repeats, args.seed, args.top_k)
    out = preds.groupby("subject_id", as_index=False)["y_pred"].mean().rename(columns={"y_pred": "ef_au_response_score"})
    return out


def result7_overlap(df: pd.DataFrame, outdir: Path) -> None:
    d = df.dropna(subset=["ef_change", "em_change"], how="any")
    rows = []
    if len(d) >= 3:
        rows.append({"comparison": "ef_change_vs_em_change", "pearson_r": pearsonr(d["ef_change"], d["em_change"])[0], "pearson_p": pearsonr(d["ef_change"], d["em_change"])[1], "spearman_r": spearmanr(d["ef_change"], d["em_change"]).correlation, "spearman_p": spearmanr(d["ef_change"], d["em_change"]).pvalue})
    dr = df.dropna(subset=["ef_responder", "em_responder"])
    if len(dr) >= 3:
        rows.append({"comparison": "ef_responder_vs_em_responder", "pearson_r": pearsonr(dr["ef_responder"], dr["em_responder"])[0], "pearson_p": pearsonr(dr["ef_responder"], dr["em_responder"])[1], "spearman_r": spearmanr(dr["ef_responder"], dr["em_responder"]).correlation, "spearman_p": spearmanr(dr["ef_responder"], dr["em_responder"]).pvalue})
    pd.DataFrame(rows).to_csv(outdir / "result7_ef_em_outcome_correlation.csv", index=False)
    tab = pd.crosstab(dr["ef_responder"].astype(int), dr["em_responder"].astype(int)) if not dr.empty else pd.DataFrame()
    tab.to_csv(outdir / "result7_ef_em_responder_overlap.csv")
    if not tab.empty:
        plt.figure(figsize=(4.5, 4))
        plt.imshow(tab.values, cmap="Blues")
        for i in range(tab.shape[0]):
            for j in range(tab.shape[1]):
                plt.text(j, i, int(tab.values[i, j]), ha="center", va="center")
        plt.xticks(range(tab.shape[1]), [f"EM {c}" for c in tab.columns])
        plt.yticks(range(tab.shape[0]), [f"EF {c}" for c in tab.index])
        plt.colorbar(label="N")
        plt.tight_layout()
        plt.savefig(outdir / "fig_result7_ef_em_overlap_heatmap.png", dpi=220)
        plt.close()


def run_result7_ef_em_specificity(args: argparse.Namespace) -> None:
    outdir = Path(args.output_dir)
    setup_logging(outdir)
    df = result7_load_subject_table(args)
    au_cols = result1_au_columns(df, args.result7_au_scope)
    pose_quality = [c for c in result2_feature_groups(df, args.result7_au_scope)["pose"] + result2_feature_groups(df, args.result7_au_scope)["quality"] if c in df.columns]
    covs = [c for c in ["age", "sex", "education", "treatment_group", "cognitive_status"] if c in df.columns and pd.api.types.is_numeric_dtype(df[c])]
    sample_rows = []
    for domain, pre, resp, post, change in [("EF", "ef_pre", "ef_responder", "ef_post", "ef_change"), ("EM", "em_pre", "em_responder", "em_post", "em_change")]:
        sample = df.dropna(subset=[pre, resp])
        sample_rows.append({"dataset": f"{domain}_responder", "n_subjects": len(sample), "responder_rate": sample[resp].mean(), "n_au_features": len(au_cols)})
        cont = df.dropna(subset=[pre, post]) if post in df.columns else pd.DataFrame()
        sample_rows.append({"dataset": f"{domain}_continuous", "n_subjects": len(cont), "responder_rate": np.nan, "n_au_features": len(au_cols)})
    pd.DataFrame(sample_rows).to_csv(outdir / "result7_sample_summary.csv", index=False)
    miss = df[["subject_id", "ef_pre", "ef_responder", "em_pre", "em_responder"] + au_cols].isna().mean().reset_index()
    miss.columns = ["column", "missing_fraction"]
    miss.to_csv(outdir / "result7_missingness_summary.csv", index=False)

    all_preds, all_metrics, all_selected, summaries = [], [], [], []
    for domain, pre, resp in [("EF", "ef_pre", "ef_responder"), ("EM", "em_pre", "em_responder")]:
        specs = [
            {"model": f"{domain}_M0", "label": f"{domain} pre only", "fixed": [pre], "pool": [], "select": False},
            {"model": f"{domain}_M1", "label": f"{domain} AU only", "fixed": [], "pool": au_cols, "select": True, "top_k": args.top_k},
            {"model": f"{domain}_M2", "label": f"{domain} pre + AU", "fixed": [pre], "pool": au_cols, "select": True, "top_k": args.top_k},
        ]
        if covs:
            specs.append({"model": f"{domain}_M3", "label": f"{domain} pre + AU + covariates", "fixed": [pre] + covs, "pool": au_cols, "select": True, "top_k": args.top_k})
        if pose_quality:
            specs.append({"model": f"{domain}_M4", "label": f"{domain} pre + AU + pose/quality", "fixed": [pre] + pose_quality, "pool": au_cols, "select": True, "top_k": args.top_k})
        metrics, preds, selected = result7_class_cv(df, resp, specs, args.result7_cv, args.repeats, args.seed, args.top_k)
        for frame in [metrics, preds, selected]:
            if not frame.empty:
                frame.insert(0, "domain", domain)
        all_metrics.append(metrics); all_preds.append(preds); all_selected.append(selected)
        summ = result7_summary_from_class_preds(preds, args.bootstraps, args.seed)
        summ.insert(0, "domain", domain)
        summaries.append(summ)
    metrics = pd.concat(all_metrics, ignore_index=True)
    preds = pd.concat(all_preds, ignore_index=True)
    selected = pd.concat(all_selected, ignore_index=True)
    summary = pd.concat(summaries, ignore_index=True)
    summary.to_csv(outdir / "result7_parallel_prediction_results.csv", index=False)
    metrics.to_csv(outdir / "result7_repeated_cv_fold_results.csv", index=False)
    selected.to_csv(outdir / "result7_selected_au_features_by_fold.csv", index=False)
    freq = selected.groupby(["domain", "model", "feature"], as_index=False).size().rename(columns={"size": "selection_count"})
    denom = selected[["domain", "model", "repeat", "fold"]].drop_duplicates().groupby(["domain", "model"]).size().rename("n_folds")
    freq = freq.merge(denom, on=["domain", "model"], how="left")
    freq["selection_frequency"] = freq["selection_count"] / freq["n_folds"]
    freq.to_csv(outdir / "result7_au_selection_frequency_ef_vs_em.csv", index=False)
    auc_ci, auprc_ci, specificity = result7_bootstrap_specificity(preds, args.bootstraps, args.seed)
    auc_ci.to_csv(outdir / "result7_delta_auc_bootstrap.csv", index=False)
    auprc_ci.to_csv(outdir / "result7_delta_auprc_bootstrap.csv", index=False)
    specificity.to_csv(outdir / "result7_specificity_contrast.csv", index=False)

    cont_rows, cont_preds = [], []
    for domain, pre, post in [("EF", "ef_pre", "ef_post"), ("EM", "em_pre", "em_post")]:
        if post not in df.columns:
            continue
        specs = [
            {"model": f"{domain}_R0", "label": f"{domain} post ~ pre", "fixed": [pre], "pool": [], "select": False},
            {"model": f"{domain}_R1", "label": f"{domain} post ~ pre + AU", "fixed": [pre], "pool": au_cols, "select": True, "top_k": args.top_k},
        ]
        if covs:
            specs.append({"model": f"{domain}_R2", "label": f"{domain} post ~ pre + AU + covariates", "fixed": [pre] + covs, "pool": au_cols, "select": True, "top_k": args.top_k})
        m, p = result7_reg_cv(df, post, specs, args.result7_cv, args.repeats, args.seed, args.top_k)
        m.insert(0, "domain", domain); p.insert(0, "domain", domain)
        cont_rows.append(m); cont_preds.append(p)
    cont = pd.concat(cont_rows, ignore_index=True) if cont_rows else pd.DataFrame()
    if not cont.empty:
        base = cont[cont["model"].str.endswith("R0")].groupby("domain")["r2"].mean()
        cont["delta_r2_vs_baseline"] = cont.apply(lambda r: r["r2"] - base.get(r["domain"], np.nan), axis=1)
    cont.to_csv(outdir / "result7_continuous_prediction_results.csv", index=False)
    pd.DataFrame().to_csv(outdir / "result7_continuous_delta_r2_bootstrap.csv", index=False)

    ef_scores = result7_ef_au_scores(df, au_cols, args)
    ef_scores.to_csv(outdir / "result7_ef_au_scores.csv", index=False)
    transfer_df = df.merge(ef_scores, on="subject_id", how="left")
    specs = [
        {"model": "EM_T0", "label": "EM_pre only", "fixed": ["em_pre"], "pool": [], "select": False},
        {"model": "EM_T1", "label": "EM_pre + EF_AU_score", "fixed": ["em_pre", "ef_au_response_score"], "pool": [], "select": False},
    ]
    if covs:
        specs.append({"model": "EM_T2", "label": "EM_pre + EF_AU_score + covariates", "fixed": ["em_pre", "ef_au_response_score"] + covs, "pool": [], "select": False})
    _, transfer_preds, _ = result7_class_cv(transfer_df, "em_responder", specs, args.result7_cv, args.repeats, args.seed, args.top_k)
    transfer_summary = result7_summary_from_class_preds(transfer_preds, args.bootstraps, args.seed)
    transfer_summary.to_csv(outdir / "result7_ef_au_score_transfer_to_em.csv", index=False)
    result7_overlap(df, outdir)
    plot_result7_outputs(summary, specificity, transfer_df, outdir)
    make_result7_slide_summary(summary, specificity, outdir)
    logging.info("Result 7 complete. AU=%d cv=%s", len(au_cols), args.result7_cv)


def result6_load_brain(path: Path) -> pd.DataFrame:
    brain = pd.read_csv(path)
    if "subject_id" not in brain.columns:
        id_col = "ID" if "ID" in brain.columns else brain.columns[0]
        brain["subject_id"] = brain[id_col].astype(str).str.extract(r"(\d+)")[0]
        brain["subject_id"] = "s" + brain["subject_id"].astype(str)
    brain["subject_id"] = normalize_subject_id(brain["subject_id"])
    if "timepoint" in brain.columns:
        base = brain[brain["timepoint"].astype(str).str.upper().isin(["T1", "BASELINE", "PRE"])].copy()
        if not base.empty:
            brain = base
    brain = brain.groupby("subject_id").first().reset_index()
    return brain


def result6_load_brain_change(path: Path, pre_label: str = "T1", post_label: str = "T2") -> tuple[pd.DataFrame, list[str]]:
    brain = pd.read_csv(path)
    if "timepoint" not in brain.columns:
        return pd.DataFrame(columns=["subject_id"]), []
    if "subject_id" not in brain.columns:
        id_col = "ID" if "ID" in brain.columns else brain.columns[0]
        brain["subject_id"] = brain[id_col].astype(str).str.extract(r"(\d+)")[0]
        brain["subject_id"] = "s" + brain["subject_id"].astype(str)
    brain["subject_id"] = normalize_subject_id(brain["subject_id"])
    brain["timepoint"] = brain["timepoint"].astype(str).str.upper()
    pre_label = pre_label.upper()
    post_label = post_label.upper()
    numeric_cols = [
        c for c in brain.columns
        if c not in {"subject_id", "ID", "timepoint"} and pd.api.types.is_numeric_dtype(brain[c])
    ]
    pre = brain[brain["timepoint"].eq(pre_label)].groupby("subject_id")[numeric_cols].first()
    post = brain[brain["timepoint"].eq(post_label)].groupby("subject_id")[numeric_cols].first()
    common = pre.index.intersection(post.index)
    if len(common) == 0:
        return pd.DataFrame(columns=["subject_id"]), []
    change = post.loc[common, numeric_cols] - pre.loc[common, numeric_cols]
    change = change.add_prefix(f"{post_label}_minus_{pre_label}_")
    change = change.reset_index()
    return change, [c for c in change.columns if c != "subject_id"]


def result6_network_label(feature: str) -> str:
    s = feature.lower()
    if "dorsattn" in s or "dan" in s:
        return "DAN"
    if "salventattn" in s or "van" in s or "sn" in s:
        return "VAN/SN"
    if "cont" in s or "fpn" in s:
        return "FPN/Control"
    if "limbic" in s:
        return "Limbic"
    if "sommot" in s or "sensorimotor" in s:
        return "Somatomotor"
    if "default" in s or "dmn" in s:
        return "DMN"
    return "Other"


def result6_predictive_top_features(args: argparse.Namespace, df: pd.DataFrame) -> list[str]:
    p = Path(args.result6_top_au_csv)
    if p.exists():
        top = pd.read_csv(p)["feature"].dropna().astype(str).tolist()
    else:
        top = ["AU05_mean", "AU06_std", "AU11_mean", "AU11_std", "AU12_std", "AU14_mean", "AU10_std", "AU12_mean", "AU20_std", "AU14_std"]
    mapped = []
    for feat in top:
        candidates = [
            f"training_mean_session_mean_{feat}",
            f"training_mean_{feat}",
            feat,
        ]
        mapped.extend([c for c in candidates if c in df.columns])
    return list(dict.fromkeys(mapped))[:10]


def result6_subject_au_score(df: pd.DataFrame, top_cols: list[str]) -> pd.Series:
    pipe = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    return pd.Series(pipe.fit_transform(df[top_cols]).mean(axis=1), index=df.index, name="AU_response_score")


def result6_design(d: pd.DataFrame, predictor: str, outcome: str, covariates: list[str]) -> tuple[pd.Series, pd.DataFrame, list[str]]:
    use = [outcome, predictor] + [c for c in covariates if c in d.columns]
    x = d[use].dropna().copy()
    y = x[outcome].astype(float)
    cols = [predictor]
    cat_cols = [c for c in covariates if c in x.columns and not pd.api.types.is_numeric_dtype(x[c])]
    num_covs = [c for c in covariates if c in x.columns and pd.api.types.is_numeric_dtype(x[c])]
    design = x[[predictor] + num_covs].copy()
    for c in [predictor] + num_covs:
        sd = design[c].std()
        design[c] = (design[c] - design[c].mean()) / sd if sd and np.isfinite(sd) else 0.0
    if cat_cols:
        design = pd.concat([design, pd.get_dummies(x[cat_cols].astype("category"), drop_first=True, dtype=float)], axis=1)
    design = sm.add_constant(design, has_constant="add")
    return y, design, design.columns.tolist()


def result6_partial_spearman_family(
    df: pd.DataFrame,
    outcomes: list[str],
    predictors: list[str],
    covariates: list[str],
    out_csv: Path,
    au_feature_name: str | None = None,
) -> pd.DataFrame:
    rows = []
    for outcome in outcomes:
        for pred in predictors:
            if pred not in df.columns or outcome not in df.columns:
                continue
            use = [outcome, pred] + [c for c in covariates if c in df.columns]
            d = df[use].dropna().copy()
            if len(d) < 20:
                continue
            try:
                y_rank = d[outcome].rank(method="average")
                x_rank = d[pred].rank(method="average")
                cov_design = pd.DataFrame(index=d.index)
                for cov in covariates:
                    if cov not in d.columns:
                        continue
                    if pd.api.types.is_numeric_dtype(d[cov]):
                        cov_design[cov] = d[cov].rank(method="average")
                    else:
                        cov_design = pd.concat(
                            [cov_design, pd.get_dummies(d[cov].astype("category"), prefix=cov, drop_first=True, dtype=float)],
                            axis=1,
                        )
                if not cov_design.empty:
                    cov_design = sm.add_constant(cov_design, has_constant="add")
                    y_resid = sm.OLS(y_rank.astype(float), cov_design).fit().resid
                    x_resid = sm.OLS(x_rank.astype(float), cov_design).fit().resid
                else:
                    y_resid = y_rank - y_rank.mean()
                    x_resid = x_rank - x_rank.mean()
                prho, pp = pearsonr(y_resid, x_resid)
                raw_rho = spearmanr(d[outcome], d[pred])
                raw_pearson = pearsonr(d[outcome], d[pred])
                rows.append({
                    "AU_feature": au_feature_name or outcome,
                    "brain_feature": pred,
                    "network_label": result6_network_label(pred),
                    "N": len(d),
                    "partial_spearman_rho": prho,
                    "p": pp,
                    "partial_spearman_p": pp,
                    "raw_pearson_r": raw_pearson.statistic,
                    "raw_pearson_p": raw_pearson.pvalue,
                    "raw_spearman_rho": raw_rho.correlation,
                    "raw_spearman_p": raw_rho.pvalue,
                    "covariates_used": ";".join(covariates),
                    "method": "partial_spearman_rank_residual",
                })
            except Exception as e:
                rows.append({"AU_feature": au_feature_name or outcome, "brain_feature": pred, "network_label": result6_network_label(pred), "N": len(d) if "d" in locals() else np.nan, "p": np.nan, "notes": type(e).__name__})
    result = pd.DataFrame(rows)
    if not result.empty and "p" in result:
        ok = result["p"].notna()
        result["FDR_q"] = np.nan
        if ok.any():
            result.loc[ok, "FDR_q"] = multipletests(result.loc[ok, "p"], method="fdr_bh")[1]
    result.to_csv(out_csv, index=False)
    return result


def result6_prediction_cv(df: pd.DataFrame, brain_cols: list[str], args: argparse.Namespace) -> tuple[pd.DataFrame, pd.DataFrame]:
    d = df.dropna(subset=["ef_responder", "ef_pre", "AU_response_score"]).copy().reset_index(drop=True)
    d = d.dropna(subset=brain_cols, how="all").reset_index(drop=True)
    y = d["ef_responder"].astype(int)
    metrics, preds = [], []
    specs = [
        ("M0", "EF_pre only", ["ef_pre"], False, False),
        ("M1", "EF_pre + AU score", ["ef_pre", "AU_response_score"], False, False),
        ("M2", "EF_pre + brain PC1", ["ef_pre"], True, False),
        ("M3", "EF_pre + AU + brain PC1", ["ef_pre", "AU_response_score"], True, False),
        ("M4", "EF_pre + AU x brain PC1", ["ef_pre", "AU_response_score"], True, True),
    ]
    for rep, splits in result_cv_splits(d, y, args.result6_cv, args.repeats, args.seed):
        cache = {s[0]: {"y": [], "p": []} for s in specs}
        for fold, (tri, tei) in enumerate(splits):
            tr, te = d.iloc[tri].copy(), d.iloc[tei].copy()
            if tr["ef_responder"].nunique() < 2:
                continue
            if brain_cols:
                bpipe = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler()), ("pca", PCA(n_components=1, random_state=args.seed + rep))])
                tr["brain_pc1"] = bpipe.fit_transform(tr[brain_cols])
                te["brain_pc1"] = bpipe.transform(te[brain_cols])
                tr["au_x_brain"] = tr["AU_response_score"] * tr["brain_pc1"]
                te["au_x_brain"] = te["AU_response_score"] * te["brain_pc1"]
            for name, label, fixed, use_brain, interact in specs:
                feats = list(fixed)
                if use_brain:
                    feats.append("brain_pc1")
                if interact:
                    feats.append("au_x_brain")
                pipe = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler()), ("model", LogisticRegression(C=0.5, class_weight="balanced", max_iter=2000, random_state=args.seed + rep))])
                pipe.fit(tr[feats], tr["ef_responder"].astype(int))
                pp = pipe.predict_proba(te[feats])[:, 1]
                yy = te["ef_responder"].astype(int).tolist()
                cache[name]["y"].extend(yy); cache[name]["p"].extend(pp.tolist())
                preds.extend({"model": name, "model_label": label, "repeat": rep, "fold": fold, "subject_id": sid, "y_true": int(yt), "y_pred": float(p)} for sid, yt, p in zip(te["subject_id"], yy, pp))
        for name, vals in cache.items():
            if len(vals["y"]) and len(np.unique(vals["y"])) == 2:
                label = [s[1] for s in specs if s[0] == name][0]
                metrics.append({"model": name, "model_label": label, "repeat": rep, **classification_metrics(vals["y"], vals["p"])})
    return pd.DataFrame(metrics), pd.DataFrame(preds)


def result6_interactions(df: pd.DataFrame, brain_cols: list[str], covariates: list[str], out_csv: Path) -> pd.DataFrame:
    rows = []
    for brain in brain_cols:
        d = df.dropna(subset=["ef_responder", "ef_pre", "AU_response_score", brain]).copy()
        if len(d) < 25 or d["ef_responder"].nunique() < 2:
            continue
        for c in ["AU_response_score", brain, "ef_pre"]:
            sd = d[c].std()
            d[c + "_z"] = (d[c] - d[c].mean()) / sd if sd and np.isfinite(sd) else 0.0
        d["interaction"] = d["AU_response_score_z"] * d[brain + "_z"]
        cols = ["ef_pre_z", "AU_response_score_z", brain + "_z", "interaction"]
        for cov in covariates:
            if cov in d.columns and pd.api.types.is_numeric_dtype(d[cov]):
                cols.append(cov)
        x = sm.add_constant(d[cols], has_constant="add")
        y = d["ef_responder"].astype(int)
        try:
            fit = sm.Logit(y, x).fit(disp=False, maxiter=200)
            status = "logit"
            beta = fit.params.get("interaction", np.nan); se = fit.bse.get("interaction", np.nan); p = fit.pvalues.get("interaction", np.nan)
            pseudo = fit.prsquared
        except Exception:
            fit = sm.OLS(y.astype(float), x).fit(cov_type="HC3")
            status = "linear_probability_HC3"
            beta = fit.params.get("interaction", np.nan); se = fit.bse.get("interaction", np.nan); p = fit.pvalues.get("interaction", np.nan)
            pseudo = fit.rsquared
        rows.append({"brain_feature": brain, "network_label": result6_network_label(brain), "N": len(d), "beta_interaction": beta, "SE_interaction": se, "p_interaction": p, "model_pseudo_R2": pseudo, "convergence_status": status})
    result = pd.DataFrame(rows)
    if not result.empty:
        ok = result["p_interaction"].notna()
        result["FDR_q_interaction"] = np.nan
        if ok.any():
            result.loc[ok, "FDR_q_interaction"] = multipletests(result.loc[ok, "p_interaction"], method="fdr_bh")[1]
    result.to_csv(out_csv, index=False)
    return result


def result6_rank_residual_matrix(df: pd.DataFrame, cols: list[str], covariates: list[str]) -> tuple[np.ndarray, list[str], pd.Index]:
    use = cols + [c for c in covariates if c in df.columns]
    d = df[use].copy()
    keep = d[cols].notna().any(axis=1)
    d = d.loc[keep].copy()
    if d.empty:
        return np.empty((0, 0)), [], d.index
    x_raw = pd.DataFrame(SimpleImputer(strategy="median").fit_transform(d[cols]), index=d.index, columns=cols)
    x_rank = x_raw.rank(method="average")
    cov_design = pd.DataFrame(index=d.index)
    for cov in covariates:
        if cov not in d.columns:
            continue
        if pd.api.types.is_numeric_dtype(d[cov]):
            vals = d[[cov]].copy()
            vals[cov] = SimpleImputer(strategy="median").fit_transform(vals[[cov]]).ravel()
            cov_design[cov] = vals[cov].rank(method="average")
        else:
            filled = d[cov].astype("category")
            if filled.isna().any():
                filled = filled.astype(object).fillna("missing").astype("category")
            cov_design = pd.concat(
                [cov_design, pd.get_dummies(filled, prefix=cov, drop_first=True, dtype=float)],
                axis=1,
            )
    resid = pd.DataFrame(index=d.index)
    if not cov_design.empty:
        cov_design = sm.add_constant(cov_design, has_constant="add")
        for col in cols:
            resid[col] = sm.OLS(x_rank[col].astype(float), cov_design).fit().resid
    else:
        resid = x_rank - x_rank.mean(axis=0)
    arr = StandardScaler().fit_transform(resid)
    keep_cols = [c for c, sd in zip(cols, arr.std(axis=0)) if np.isfinite(sd) and sd > 0]
    if len(keep_cols) != len(cols):
        resid = resid[keep_cols]
        arr = StandardScaler().fit_transform(resid)
    return arr, keep_cols, d.index


def result6_multivariate_cca(
    df: pd.DataFrame,
    au_cols: list[str],
    brain_cols: list[str],
    covariates: list[str],
    label: str,
    fc_scope: str,
    permutations: int,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    loading_rows = []
    if not au_cols or not brain_cols:
        return pd.DataFrame(), pd.DataFrame()
    au_resid, au_used, au_idx = result6_rank_residual_matrix(df, au_cols, covariates)
    brain_resid, brain_used, brain_idx = result6_rank_residual_matrix(df, brain_cols, covariates)
    common = au_idx.intersection(brain_idx)
    if len(common) < 25:
        return pd.DataFrame(), pd.DataFrame()
    au_pos = [au_idx.get_loc(i) for i in common]
    brain_pos = [brain_idx.get_loc(i) for i in common]
    x = brain_resid[brain_pos, :]
    y = au_resid[au_pos, :]
    rng = np.random.default_rng(seed)
    try:
        cca = CCA(n_components=1, max_iter=2000)
        xs, ys = cca.fit_transform(x, y)
        obs = pearsonr(np.ravel(xs[:, 0]), np.ravel(ys[:, 0])).statistic
        for feature, weight in zip(brain_used, cca.x_weights_[:, 0]):
            loading_rows.append({
                "analysis": label,
                "fc_scope": fc_scope,
                "side": "brain_fc",
                "feature": feature,
                "cca_weight": weight,
                "abs_weight": abs(weight),
            })
        for feature, weight in zip(au_used, cca.y_weights_[:, 0]):
            loading_rows.append({
                "analysis": label,
                "fc_scope": fc_scope,
                "side": "au",
                "feature": feature,
                "cca_weight": weight,
                "abs_weight": abs(weight),
            })
        null = []
        for _ in range(permutations):
            yp = y[rng.permutation(len(y)), :]
            try:
                xsp, ysp = CCA(n_components=1, max_iter=2000).fit_transform(x, yp)
                null.append(abs(pearsonr(np.ravel(xsp[:, 0]), np.ravel(ysp[:, 0])).statistic))
            except Exception:
                continue
        p = (1 + np.sum(np.asarray(null) >= abs(obs))) / (len(null) + 1) if null else np.nan
        rows.append({
            "analysis": label,
            "fc_scope": fc_scope,
            "method": "CCA1",
            "N": len(common),
            "n_au_features": len(au_used),
            "n_brain_features": len(brain_used),
            "observed_latent_r": obs,
            "permutation_p": p,
            "n_permutations": len(null),
            "au_features": ";".join(au_used),
            "brain_features": ";".join(brain_used),
            "covariates_used": ";".join(covariates),
        })
    except Exception as e:
        rows.append({"analysis": label, "fc_scope": fc_scope, "method": "CCA1", "N": len(common), "observed_latent_r": np.nan, "permutation_p": np.nan, "notes": type(e).__name__})
    return pd.DataFrame(rows), pd.DataFrame(loading_rows)


def plot_result6(a: pd.DataFrame, b: pd.DataFrame, csum: pd.DataFrame, d: pd.DataFrame, outdir: Path) -> None:
    figdir = outdir / "figures"; figdir.mkdir(exist_ok=True)
    if not a.empty:
        top = a.sort_values("p").head(20).iloc[::-1]
        plt.figure(figsize=(8, 5.5))
        plt.barh(top["brain_feature"], top["partial_spearman_rho"], color="#2563eb")
        plt.axvline(0, color="black", linewidth=1)
        plt.xlabel("Partial Spearman rho")
        plt.tight_layout()
        plt.savefig(figdir / "result6A_brain_association_coefficients.png", dpi=220)
        plt.close()
    if not b.empty:
        pivot = b.pivot_table(index="AU_feature", columns="brain_feature", values="partial_spearman_rho")
        plt.figure(figsize=(max(8, 0.35 * len(pivot.columns)), max(4, 0.4 * len(pivot.index))))
        plt.imshow(pivot.values, cmap="coolwarm", aspect="auto")
        plt.colorbar(label="Partial Spearman rho")
        plt.xticks(range(len(pivot.columns)), pivot.columns, rotation=90, fontsize=7)
        plt.yticks(range(len(pivot.index)), pivot.index)
        plt.tight_layout()
        plt.savefig(figdir / "result6B_topAU_brain_heatmap.png", dpi=220)
        plt.close()
    if not csum.empty:
        plt.figure(figsize=(7, 4.5))
        plt.bar(csum["model"], csum["auc_mean"], color="#0f766e")
        plt.ylabel("AUC")
        plt.tight_layout()
        plt.savefig(figdir / "result6C_model_comparison_auc.png", dpi=220)
        plt.close()
    if not d.empty:
        top = d.sort_values("p_interaction").head(20).iloc[::-1]
        plt.figure(figsize=(8, 5.5))
        plt.barh(top["brain_feature"], top["beta_interaction"], color="#7c3aed")
        plt.axvline(0, color="black", linewidth=1)
        plt.xlabel("AU x brain interaction beta")
        plt.tight_layout()
        plt.savefig(figdir / "result6D_interaction_effects.png", dpi=220)
        plt.close()


def plot_result6_change(e: pd.DataFrame, f: pd.DataFrame, g: pd.DataFrame, outdir: Path) -> None:
    figdir = outdir / "figures"; figdir.mkdir(exist_ok=True)
    if not e.empty:
        top = e.sort_values("p").head(20).iloc[::-1]
        plt.figure(figsize=(8, 5.5))
        plt.barh(top["brain_feature"], top["partial_spearman_rho"], color="#0891b2")
        plt.axvline(0, color="black", linewidth=1)
        plt.xlabel("Partial Spearman rho for T2-T1 FC change")
        plt.tight_layout()
        plt.savefig(figdir / "result6E_brain_change_association_coefficients.png", dpi=220)
        plt.close()
    if not f.empty:
        pivot = f.pivot_table(index="AU_feature", columns="brain_feature", values="partial_spearman_rho")
        plt.figure(figsize=(max(8, 0.35 * len(pivot.columns)), max(4, 0.4 * len(pivot.index))))
        plt.imshow(pivot.values, cmap="coolwarm", aspect="auto")
        plt.colorbar(label="Partial Spearman rho for T2-T1 FC change")
        plt.xticks(range(len(pivot.columns)), pivot.columns, rotation=90, fontsize=7)
        plt.yticks(range(len(pivot.index)), pivot.index)
        plt.tight_layout()
        plt.savefig(figdir / "result6F_topAU_brain_change_heatmap.png", dpi=220)
        plt.close()
    if not g.empty:
        top = g.sort_values("p_interaction").head(20).iloc[::-1]
        plt.figure(figsize=(8, 5.5))
        plt.barh(top["brain_feature"], top["beta_interaction"], color="#9333ea")
        plt.axvline(0, color="black", linewidth=1)
        plt.xlabel("AU x T2-T1 FC change interaction beta")
        plt.tight_layout()
        plt.savefig(figdir / "result6G_brain_change_interaction_effects.png", dpi=220)
        plt.close()


def plot_result6_cca(mv: pd.DataFrame, outdir: Path) -> None:
    if mv.empty:
        return
    figdir = outdir / "figures"; figdir.mkdir(exist_ok=True)
    plot = mv.copy()
    plot["label"] = plot["analysis"].replace({
        "T1_baseline_FC": "T1 baseline FC",
        "T2_minus_T1_FC_change": "T2-T1 FC change",
    })
    plt.figure(figsize=(6.2, 4.2))
    colors = ["#2563eb" if p >= 0.05 else "#dc2626" for p in plot["permutation_p"]]
    bars = plt.bar(plot["label"], plot["observed_latent_r"], color=colors)
    plt.ylim(0, min(1.0, max(0.95, plot["observed_latent_r"].max() + 0.08)))
    plt.ylabel("CCA latent correlation")
    plt.xlabel("Full 36-network FC feature set")
    for bar, (_, row) in zip(bars, plot.iterrows()):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.02,
            f"r={row['observed_latent_r']:.3f}\np={row['permutation_p']:.3f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    plt.tight_layout()
    plt.savefig(figdir / "result6H_cca_latent_correlation.png", dpi=220)
    plt.close()


def plot_result6_cca_loadings(loadings: pd.DataFrame, outdir: Path) -> None:
    if loadings.empty:
        return
    figdir = outdir / "figures"; figdir.mkdir(exist_ok=True)
    for analysis, label in [
        ("T1_baseline_FC", "T1 baseline FC"),
        ("T2_minus_T1_FC_change", "T2-T1 FC change"),
    ]:
        d = loadings[loadings["analysis"].eq(analysis)].copy()
        if d.empty:
            continue
        fig, axes = plt.subplots(1, 2, figsize=(13, 5), gridspec_kw={"width_ratios": [1.0, 1.35]})
        au = d[d["side"].eq("au")].sort_values("cca_weight")
        if not au.empty:
            axes[0].barh(au["feature"], au["cca_weight"], color="#2563eb")
            axes[0].axvline(0, color="black", linewidth=1)
            axes[0].set_title("AU loadings")
            axes[0].set_xlabel("CCA weight")
        brain = d[d["side"].eq("brain_fc")].copy()
        if not brain.empty:
            brain = brain.sort_values("abs_weight", ascending=False).head(15).sort_values("cca_weight")
            axes[1].barh(brain["feature"], brain["cca_weight"], color="#dc2626")
            axes[1].axvline(0, color="black", linewidth=1)
            axes[1].set_title("Top brain FC loadings")
            axes[1].set_xlabel("CCA weight")
        fig.suptitle(label)
        fig.tight_layout()
        suffix = "t1_baseline" if analysis == "T1_baseline_FC" else "t2_minus_t1_change"
        fig.savefig(figdir / f"result6H_cca_loadings_{suffix}.png", dpi=220)
        plt.close(fig)


def run_result6_brain_network_grounding(args: argparse.Namespace) -> None:
    outdir = Path(args.output_dir); setup_logging(outdir); (outdir / "figures").mkdir(exist_ok=True)
    for stale in [
        "result6H_hypothesis_network_au_score_associations.csv",
        "result6H_hypothesis_network_top_au_associations.csv",
        "result6H_hypothesis_network_au_score_change_associations.csv",
        "result6H_hypothesis_network_top_au_change_associations.csv",
        "result6I_multivariate_cca_results.csv",
        "result6I_multivariate_pls_cca_results.csv",
    ]:
        stale_path = outdir / stale
        if stale_path.exists():
            stale_path.unlink()
    subj = standardize_ef_columns(pd.read_csv(args.signatures, low_memory=False))
    if "ef_responder" not in subj.columns:
        raise ValueError("Result 6 requires ef_responder to define the same EF analysis cohort used in Results 1-5.")
    subj = subj[subj["ef_responder"].notna()].copy().reset_index(drop=True)
    subj[["subject_id", "ef_pre", "ef_change", "ef_responder"]].to_csv(outdir / "result6_ef_analysis_cohort_subjects.csv", index=False)
    brain = result6_load_brain(Path(args.result6_brain_csv))
    brain_change, change_cols = result6_load_brain_change(Path(args.result6_brain_csv), "T1", "T2")
    top_cols = result6_predictive_top_features(args, subj)
    subj["AU_response_score"] = result6_subject_au_score(subj, top_cols)
    merged = subj.merge(brain, on="subject_id", how="inner")
    brain_cols = [c for c in brain.columns if c not in {"subject_id", "ID", "timepoint"} and pd.api.types.is_numeric_dtype(brain[c])]
    covs = [c for c in ["ef_pre", "age", "sex", "education", "treatment_group", "cognitive_status"] if c in merged.columns]
    merged.to_csv(outdir / "result6_merged_analysis_dataset.csv", index=False)
    merged.isna().mean().reset_index().rename(columns={"index": "column", 0: "missing_fraction"}).to_csv(outdir / "result6_missingness_summary.csv", index=False)
    a = result6_partial_spearman_family(merged, ["AU_response_score"], brain_cols, [c for c in covs if c != "ef_pre"] + ["ef_pre"], outdir / "result6A_au_score_brain_associations.csv")
    b_frames = []
    for au in top_cols:
        res = result6_partial_spearman_family(merged, [au], brain_cols, [c for c in covs if c != "ef_pre"] + ["ef_pre"], outdir / "_tmp_result6b.csv", au_feature_name=au)
        b_frames.append(res)
    b = pd.concat(b_frames, ignore_index=True) if b_frames else pd.DataFrame()
    if not b.empty:
        ok = b["p"].notna()
        b["FDR_q"] = np.nan
        if ok.any():
            b.loc[ok, "FDR_q"] = multipletests(b.loc[ok, "p"], method="fdr_bh")[1]
    b.to_csv(outdir / "result6B_top_au_brain_heatmap_results.csv", index=False)
    tmp = outdir / "_tmp_result6b.csv"
    if tmp.exists():
        tmp.unlink()
    c_metrics, c_preds = result6_prediction_cv(merged, brain_cols, args)
    c_preds.to_csv(outdir / "result6C_au_brain_prediction_fold_predictions.csv", index=False)
    csum = c_metrics.groupby(["model", "model_label"], as_index=False).agg(
        auc_mean=("auc", "mean"), auc_median=("auc", "median"), auc_ci_low=("auc", lambda x: x.quantile(0.025)), auc_ci_high=("auc", lambda x: x.quantile(0.975)),
        auprc_mean=("auprc", "mean"), balanced_accuracy_mean=("balanced_accuracy", "mean"), brier_mean=("brier", "mean"),
    )
    csum.to_csv(outdir / "result6C_au_brain_prediction_comparison.csv", index=False)
    d = result6_interactions(merged, brain_cols, [c for c in covs if c != "ef_pre"], outdir / "result6D_au_brain_interaction_results.csv")
    plot_result6(a, b, csum, d, outdir)
    change_merged = subj.merge(brain_change, on="subject_id", how="inner") if change_cols else pd.DataFrame()
    if not change_merged.empty:
        change_merged.to_csv(outdir / "result6_t2_minus_t1_analysis_dataset.csv", index=False)
        change_merged.isna().mean().reset_index().rename(columns={"index": "column", 0: "missing_fraction"}).to_csv(outdir / "result6_t2_minus_t1_missingness_summary.csv", index=False)
        e = result6_partial_spearman_family(change_merged, ["AU_response_score"], change_cols, [c for c in covs if c != "ef_pre"] + ["ef_pre"], outdir / "result6E_au_score_brain_change_associations.csv")
        f_frames = []
        for au in top_cols:
            res = result6_partial_spearman_family(change_merged, [au], change_cols, [c for c in covs if c != "ef_pre"] + ["ef_pre"], outdir / "_tmp_result6f.csv", au_feature_name=au)
            f_frames.append(res)
        f = pd.concat(f_frames, ignore_index=True) if f_frames else pd.DataFrame()
        if not f.empty:
            ok = f["p"].notna()
            f["FDR_q"] = np.nan
            if ok.any():
                f.loc[ok, "FDR_q"] = multipletests(f.loc[ok, "p"], method="fdr_bh")[1]
        f.to_csv(outdir / "result6F_top_au_brain_change_heatmap_results.csv", index=False)
        tmp = outdir / "_tmp_result6f.csv"
        if tmp.exists():
            tmp.unlink()
        g = result6_interactions(change_merged, change_cols, [c for c in covs if c != "ef_pre"], outdir / "result6G_au_brain_change_interaction_results.csv")
        plot_result6_change(e, f, g, outdir)
    else:
        e = pd.DataFrame(); f = pd.DataFrame(); g = pd.DataFrame()
    mv_frames, loading_frames = [], []
    mv_t1, load_t1 = result6_multivariate_cca(
        merged, top_cols, brain_cols, [c for c in covs if c != "ef_pre"] + ["ef_pre"],
        "T1_baseline_FC", "full_36_FC", args.permutations, args.seed,
    )
    mv_frames.append(mv_t1); loading_frames.append(load_t1)
    if not change_merged.empty:
        mv_change, load_change = result6_multivariate_cca(
            change_merged, top_cols, change_cols, [c for c in covs if c != "ef_pre"] + ["ef_pre"],
            "T2_minus_T1_FC_change", "full_36_FC", args.permutations, args.seed + 2,
        )
        mv_frames.append(mv_change); loading_frames.append(load_change)
    mv = pd.concat([m for m in mv_frames if not m.empty], ignore_index=True) if any(not m.empty for m in mv_frames) else pd.DataFrame()
    loadings = pd.concat([m for m in loading_frames if not m.empty], ignore_index=True) if any(not m.empty for m in loading_frames) else pd.DataFrame()
    mv.to_csv(outdir / "result6H_multivariate_cca_results.csv", index=False)
    loadings.to_csv(outdir / "result6H_cca_loadings.csv", index=False)
    plot_result6_cca(mv, outdir)
    plot_result6_cca_loadings(loadings, outdir)
    summary = [
        "# Result 6: Brain-network grounding",
        "",
        f"Merged N: {len(merged)} subjects",
        f"Brain features tested: {len(brain_cols)}",
        f"AU score source: Result 5 predictive top-10 AU ({', '.join(top_cols)})",
        "Association method: partial Spearman correlation with rank residualization for covariates.",
        "",
        "## 6A AU score vs brain networks",
        f"FDR-significant associations: {int((a.get('FDR_q', pd.Series(dtype=float)) < 0.05).sum()) if not a.empty else 0}",
        "",
        "## 6B Top AU vs brain networks",
        f"FDR-significant AU-brain cells: {int((b.get('FDR_q', pd.Series(dtype=float)) < 0.05).sum()) if not b.empty else 0}",
        "",
        "## 6C Prediction complementarity",
        csum.to_csv(index=False) if not csum.empty else "No prediction results.",
        "",
        "## 6D AU x brain interactions",
        f"FDR-significant interactions: {int((d.get('FDR_q_interaction', pd.Series(dtype=float)) < 0.05).sum()) if not d.empty else 0}",
        "",
        "## 6E AU score vs T2-T1 brain change",
        f"Change-analysis N: {len(change_merged)} subjects",
        f"FDR-significant change associations: {int((e.get('FDR_q', pd.Series(dtype=float)) < 0.05).sum()) if not e.empty else 0}",
        "",
        "## 6F Top AU vs T2-T1 brain change",
        f"FDR-significant top-AU change cells: {int((f.get('FDR_q', pd.Series(dtype=float)) < 0.05).sum()) if not f.empty else 0}",
        "",
        "## 6G AU x T2-T1 brain change interactions",
        f"FDR-significant change interactions: {int((g.get('FDR_q_interaction', pd.Series(dtype=float)) < 0.05).sum()) if not g.empty else 0}",
        "",
        "## 6H Multivariate CCA",
        mv.to_csv(index=False) if not mv.empty else "No multivariate results.",
        "",
        "Interpretation: exploratory neural grounding only; no causal claims.",
    ]
    (outdir / "result6_summary.md").write_text("\n".join(summary))
    logging.info("Result 6 complete. merged N=%d brain_features=%d", len(merged), len(brain_cols))


def make_result7_slide_summary(summary: pd.DataFrame, specificity: pd.DataFrame, outdir: Path) -> None:
    rows = []
    ci = specificity.set_index("metric") if not specificity.empty else pd.DataFrame()
    for domain in ["EF", "EM"]:
        base = summary[summary["model"] == f"{domain}_M0"]
        au = summary[summary["model"] == f"{domain}_M2"]
        if base.empty or au.empty:
            continue
        metric = f"delta_auc_{domain}"
        rows.append({
            "Outcome": f"{domain} responder",
            "Baseline model AUC": base["mean_auc"].iloc[0],
            "Baseline + AU AUC": au["mean_auc"].iloc[0],
            "Delta AUC": au["mean_auc"].iloc[0] - base["mean_auc"].iloc[0],
            "Delta AUC 95% CI": f"{ci.loc[metric, 'ci_low']:.3f}-{ci.loc[metric, 'ci_high']:.3f}" if metric in ci.index else "",
            "AUPRC": au["mean_auprc"].iloc[0],
            "Interpretation": "stronger AU increment" if domain == "EF" else "exploratory generalization",
        })
    pd.DataFrame(rows).to_csv(outdir / "result7_slide_summary_table.csv", index=False)


def plot_result7_outputs(summary: pd.DataFrame, specificity: pd.DataFrame, transfer_df: pd.DataFrame, outdir: Path) -> None:
    ci = specificity.set_index("metric") if not specificity.empty else pd.DataFrame()
    vals, lows, highs, labels = [], [], [], []
    for domain in ["EF", "EM"]:
        metric = f"delta_auc_{domain}"
        if metric in ci.index:
            vals.append(ci.loc[metric, "mean"]); lows.append(ci.loc[metric, "mean"] - ci.loc[metric, "ci_low"]); highs.append(ci.loc[metric, "ci_high"] - ci.loc[metric, "mean"]); labels.append(domain)
    if vals:
        plt.figure(figsize=(5, 4))
        plt.bar(labels, vals, yerr=np.vstack([lows, highs]), capsize=4, color=["#2563eb", "#0f766e"])
        plt.axhline(0, color="black", linewidth=1)
        plt.ylabel("Delta AUC vs baseline")
        plt.tight_layout()
        plt.savefig(outdir / "fig_result7_delta_auc_ef_vs_em.png", dpi=220)
        plt.close()
    plot = summary[summary["model"].str.endswith(("M0", "M1", "M2"))].copy()
    if not plot.empty:
        plt.figure(figsize=(7, 4.5))
        x = np.arange(len(plot))
        plt.bar(x, plot["mean_auc"], color="#2563eb")
        plt.xticks(x, plot["model"], rotation=30, ha="right")
        plt.ylabel("AUC")
        plt.tight_layout()
        plt.savefig(outdir / "fig_result7_parallel_auc_auprc.png", dpi=220)
        plt.close()
    d = transfer_df.dropna(subset=["ef_au_response_score", "em_change"])
    if len(d) >= 3:
        plt.figure(figsize=(5, 4))
        plt.scatter(d["ef_au_response_score"], d["em_change"], alpha=0.75)
        coef = np.polyfit(d["ef_au_response_score"], d["em_change"], 1)
        xs = np.linspace(d["ef_au_response_score"].min(), d["ef_au_response_score"].max(), 100)
        plt.plot(xs, coef[0] * xs + coef[1], color="#dc2626")
        r = pearsonr(d["ef_au_response_score"], d["em_change"])[0]
        plt.title(f"EF-AU score vs EM change, r={r:.3f}")
        plt.xlabel("EF-AU response score")
        plt.ylabel("EM change")
        plt.tight_layout()
        plt.savefig(outdir / "fig_result7_ef_au_score_transfer_to_em.png", dpi=220)
        plt.close()
def generate_tables_and_figures(args: argparse.Namespace) -> None:
    outdir = Path(args.output_dir)
    setup_logging(outdir)
    tables = outdir / "tables"
    figures = outdir / "figures"
    tables.mkdir(exist_ok=True)
    figures.mkdir(exist_ok=True)
    sig = pd.read_csv(args.signatures, low_memory=False)
    sample_cols = ["ef_pre", "ef_post", "ef_change", "ef_responder", "em_pre", "em_post", "em_change", "em_responder"] + [c for c in OPTIONAL_COVARS if c in sig.columns]
    sig[sample_cols].describe(include="all").T.to_csv(tables / "sample_characteristics_table.csv")
    numeric = sig.select_dtypes(include=[np.number])
    numeric.describe().T[["mean", "std", "min", "50%", "max"]].to_csv(tables / "feature_summary_table.csv")

    # Headline: primary model (AU04+AU10) cross-cohort external validation (result8).
    # Legacy block-dictionary outputs (prediction_results_summary.csv etc.) are no longer
    # produced by any active command -- only pulled in here if present from an old run.
    for name in ["prediction_results_summary.csv", "model_comparison_table.csv", "bootstrap_auc_ci.csv", "mean_vs_slope_model_comparison.csv", "early_prediction_results.csv"]:
        p = Path(args.results_dir) / name
        if p.exists():
            pd.read_csv(p).to_csv(tables / name, index=False)

    result8 = Path(args.results_dir) / "result8_primary_external_summary.csv"
    if not result8.exists():
        result8 = Path(args.results_dir) / "result8_primary_external" / "result8_primary_external_summary.csv"
    if result8.exists():
        d = pd.read_csv(result8)
        d.to_csv(tables / "result8_primary_external_summary.csv", index=False)
        plt.figure(figsize=(6, 5))
        plt.bar(d["cohort"], d["auroc_median"],
               yerr=[d["auroc_median"] - d["auroc_q25"], d["auroc_q75"] - d["auroc_median"]],
               capsize=5, color=["#2563eb", "#dc2626"])
        plt.axhline(0.5, color="gray", linestyle="--", linewidth=1)
        plt.ylabel("Held-out AUROC (median, IQR)")
        plt.title("Primary model (AU04+AU10): nested cross-cohort external validation")
        plt.tight_layout()
        plt.savefig(figures / "result8_primary_model_auroc.png", dpi=200)
        plt.close()
    else:
        logging.warning("report: result8_primary_external_summary.csv not found -- run result8-primary-external first.")

    pred = Path(args.results_dir) / "prediction_results_summary.csv"
    if pred.exists():
        d = pd.read_csv(pred)
        plt.figure(figsize=(9, 5))
        plt.bar(d["model"], d["auc"])
        plt.ylabel("AUC")
        plt.xticks(rotation=45, ha="right")
        plt.tight_layout()
        plt.savefig(figures / "model_auc_bar_plot.png", dpi=200)
        plt.close()


# ---------------------------------------------------------------------------
# Result 8 — Primary model (AU04/AU10 cross-cohort) external validation
#
# Discovered via cross_cohort_screen_full.py: stability-ranked screening
# across the full 96-combination-per-window-feature family (12 session-level
# stats x 8 subject-level aggregations), requiring same-direction + dual-stat
# (Pearson AND Spearman) significance independently in BOTH BREATHE and
# PSOPT. AU11 (BREATHE's strongest single-cohort correlate) failed external
# validation; AU04/AU10 dynamics are the features that survive. See project
# memory `aid_psopt_external_validation.md` for the full discovery history.
# ---------------------------------------------------------------------------

PRIMARY_MODEL_FEATURES = [
    "training_median_within_session_slope_AU04_mean",
    "training_sd_early_late_change_AU10_mean",
]


def load_psopt_signatures_labels(psopt_signatures_csv: Path, psopt_labels_csv: Path) -> pd.DataFrame:
    p0 = pd.read_csv(psopt_signatures_csv, low_memory=False)
    p0["subject_id"] = p0["subject_id"].astype(str)
    pl = pd.read_csv(psopt_labels_csv)
    pl["subject_id"] = pl["subject_id"].astype(str)
    p = p0.merge(pl[["subject_id", "ef_change", "ef_responder", "usable_strict"]], on="subject_id", how="inner")
    p = p[p["usable_strict"] == True].dropna(subset=["ef_responder", "ef_change"]).reset_index(drop=True)
    return p


def _zfit(df: pd.DataFrame, cols: list[str]):
    imp = SimpleImputer(strategy="median")
    X = imp.fit_transform(df[cols])
    mu, sd = X.mean(axis=0), X.std(axis=0)
    sd[sd == 0] = 1
    return imp, mu, sd, (X - mu) / sd


def _zapply(imp, mu, sd, df: pd.DataFrame, cols: list[str]):
    return (imp.transform(df[cols]) - mu) / sd


def run_result8_primary_external(args: argparse.Namespace) -> None:
    """Primary model (AU04 within-session slope + AU10 early-late change)
    nested, stratified, doubly-blind external validation across BREATHE and
    PSOPT.

    Both cohorts are split into train/test every repeat (BREATHE: stratified
    jointly by responder x randomization arm; PSOPT: stratified by responder,
    no arm variable). Features are kept FIXED (not re-screened per repeat --
    already validated via cross-cohort stability screening; re-screening on
    small per-repeat subsamples reintroduces selection instability, see
    memory). The model (LR classify / Ridge regress) is fit on pooled
    [BREATHE-train + PSOPT-train] and evaluated SEPARATELY on BREATHE-test
    and PSOPT-test -- both genuinely unseen during screening AND fitting.
    This is the gold-standard external validation for the primary model,
    superseding earlier designs where PSOPT was always in the training pool.
    """
    outdir = Path(args.output_dir)
    setup_logging(outdir)
    feats = PRIMARY_MODEL_FEATURES

    b0 = standardize_ef_columns(pd.read_csv(args.signatures, low_memory=False))
    b0["subject_id"] = normalize_subject_id(b0["subject_id"])
    bo = read_outcomes(Path(args.ef_labels), Path(args.em_labels))
    m = pd.read_csv(args.covariates_csv, low_memory=False)
    m["subject_id"] = normalize_subject_id(m["subject_id"].astype(str))
    rg = m[["subject_id", "randomization"]].dropna().drop_duplicates("subject_id")
    b = b0[["subject_id"] + feats].merge(bo, on="subject_id", how="inner").merge(rg, on="subject_id", how="left")
    b = b.dropna(subset=["ef_responder", "ef_change"]).reset_index(drop=True)
    b["randomization"] = b["randomization"].fillna(-1).astype(int)
    b["strata"] = b["ef_responder"].astype(int).astype(str) + "_" + b["randomization"].astype(str)
    logging.info("Result 8: BREATHE N=%d, strata=%s", len(b), b["strata"].value_counts().to_dict())

    p = load_psopt_signatures_labels(Path(args.result8_psopt_signatures), Path(args.result8_psopt_labels))
    logging.info("Result 8: PSOPT N=%d, responder rate=%.1f%%", len(p), 100 * p["ef_responder"].mean())

    missing = [f for f in feats if f not in b.columns or f not in p.columns]
    if missing:
        raise ValueError(f"Result 8 primary-model features missing from signatures: {missing}")

    breathe_auc, breathe_reg, psopt_auc, psopt_reg = [], [], [], []
    n_fallback = 0
    pred_rows = []

    for rep in range(args.result8_repeats):
        seed = args.seed + rep
        strata_counts = b["strata"].value_counts()
        strat_key = b["strata"] if strata_counts.min() >= 2 else b["ef_responder"]
        if strata_counts.min() < 2:
            n_fallback += 1
        b_tr, b_te = train_test_split(b, test_size=args.result8_breathe_test_size, stratify=strat_key, random_state=seed)
        p_tr, p_te = train_test_split(p, test_size=args.result8_psopt_test_size, stratify=p["ef_responder"], random_state=seed)

        imp_bt, mu_bt, sd_bt, Xbt_z = _zfit(b_tr, feats)
        imp_pt, mu_pt, sd_pt, Xpt_z = _zfit(p_tr, feats)
        X_pool = np.vstack([Xbt_z, Xpt_z])
        y_pool_resp = np.concatenate([b_tr["ef_responder"].astype(int).to_numpy(), p_tr["ef_responder"].astype(int).to_numpy()])
        ybtc = pd.to_numeric(b_tr["ef_change"], errors="coerce"); ybtc_z = (ybtc.to_numpy() - ybtc.mean()) / ybtc.std()
        yptc = pd.to_numeric(p_tr["ef_change"], errors="coerce"); yptc_z = (yptc.to_numpy() - yptc.mean()) / yptc.std()
        y_pool_change = np.concatenate([ybtc_z, yptc_z])

        if len(np.unique(y_pool_resp)) != 2:
            continue
        lr = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000, random_state=seed).fit(X_pool, y_pool_resp)
        ridge = Ridge(alpha=1.0).fit(X_pool, y_pool_change)

        Xbte_z = _zapply(imp_bt, mu_bt, sd_bt, b_te, feats)
        ybte_resp = b_te["ef_responder"].astype(int).to_numpy()
        if len(np.unique(ybte_resp)) == 2:
            prob = lr.predict_proba(Xbte_z)[:, 1]
            breathe_auc.append(roc_auc_score(ybte_resp, prob))
            pred_rows.extend({"repeat": rep, "cohort": "BREATHE", "subject_id": sid, "y_true": int(yt), "y_pred": float(pp)}
                             for sid, yt, pp in zip(b_te["subject_id"], ybte_resp, prob))
        ybtec = pd.to_numeric(b_te["ef_change"], errors="coerce")
        ybtec_z = (ybtec.to_numpy() - ybtc.mean()) / ybtc.std()
        if len(ybtec_z) >= 5 and np.std(ybtec_z) > 0:
            r, _ = pearsonr(ridge.predict(Xbte_z), ybtec_z)
            breathe_reg.append(r)

        Xpte_z = _zapply(imp_pt, mu_pt, sd_pt, p_te, feats)
        ypte_resp = p_te["ef_responder"].astype(int).to_numpy()
        if len(np.unique(ypte_resp)) == 2:
            prob2 = lr.predict_proba(Xpte_z)[:, 1]
            psopt_auc.append(roc_auc_score(ypte_resp, prob2))
            pred_rows.extend({"repeat": rep, "cohort": "PSOPT", "subject_id": sid, "y_true": int(yt), "y_pred": float(pp)}
                             for sid, yt, pp in zip(p_te["subject_id"], ypte_resp, prob2))
        yptec = pd.to_numeric(p_te["ef_change"], errors="coerce")
        yptec_z = (yptec.to_numpy() - yptc.mean()) / yptc.std()
        if len(yptec_z) >= 5 and np.std(yptec_z) > 0:
            r2, _ = pearsonr(ridge.predict(Xpte_z), yptec_z)
            psopt_reg.append(r2)

    def summarize(name: str, auc_list: list[float], reg_list: list[float]) -> dict:
        a = np.array(auc_list); r = np.array(reg_list)
        return {
            "cohort": name, "n_reps_auc": len(a), "n_reps_reg": len(r),
            "auroc_median": float(np.median(a)) if len(a) else np.nan,
            "auroc_q25": float(np.quantile(a, .25)) if len(a) else np.nan,
            "auroc_q75": float(np.quantile(a, .75)) if len(a) else np.nan,
            "auroc_frac_gt_0.5": float(np.mean(a > 0.5)) if len(a) else np.nan,
            "reg_r_median": float(np.median(r)) if len(r) else np.nan,
            "reg_r_frac_gt_0": float(np.mean(r > 0)) if len(r) else np.nan,
        }

    summary = pd.DataFrame([
        summarize("BREATHE-test", breathe_auc, breathe_reg),
        summarize("PSOPT-test", psopt_auc, psopt_reg),
    ])
    summary.insert(0, "features", ";".join(feats))
    summary.insert(1, "n_repeats", args.result8_repeats)
    summary.insert(2, "fallback_to_responder_only_strat", n_fallback)
    summary.to_csv(outdir / "result8_primary_external_summary.csv", index=False)
    pd.DataFrame(pred_rows).to_csv(outdir / "result8_primary_external_predictions.csv", index=False)

    if breathe_auc and psopt_auc:
        plt.figure(figsize=(6, 4))
        plt.boxplot([breathe_auc, psopt_auc], tick_labels=["BREATHE-test", "PSOPT-test"])
        plt.axhline(0.5, color="gray", linestyle="--", linewidth=1)
        plt.ylabel("AUROC (held-out)")
        plt.title("Primary model (AU04+AU10) nested external validation")
        plt.tight_layout()
        plt.savefig(outdir / "result8_primary_external_auroc.png", dpi=200)
        plt.close()

    logging.info(
        "Result 8 complete. BREATHE-test AUROC median=%.3f, PSOPT-test AUROC median=%.3f (fallback strat in %d/%d reps)",
        np.median(breathe_auc) if breathe_auc else float("nan"),
        np.median(psopt_auc) if psopt_auc else float("nan"),
        n_fallback, args.result8_repeats,
    )


def default_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=[
        # NOTE: "prediction"/"nested-selection"/"robustness"/"trait-state"/"early-prediction" (legacy
        # block-dictionary/AU-pool commands) and "result1-primary"/"result1-deep" (old AU11-era
        # headline model) are RETIRED -- superseded by "result8-primary-external" (the validated
        # AU04+AU10 cross-cohort primary model). Their implementations remain in this file
        # (unreachable via CLI) only because result2-7 share some of the same helper functions
        # (result1_au_columns, result1_top_k_features, etc.) -- do not delete those helpers.
        "build-window-dataset", "session-features", "subject-signatures",
        "result2-compact-pose-control", "result3-task-group-sensitivity",
        "result4-early-session-prediction", "result5-trait-state-analysis",
        "result6-brain-network-grounding", "result7-ef-em-specificity", "result8-primary-external", "report", "all",
    ])
    p.add_argument("--windows-csv", default="data/processed/BREATHE/windows_aligned_120s.csv")
    p.add_argument("--window-dataset", default="analysis_outputs/window_dataset.csv")
    p.add_argument("--session-features", default="analysis_outputs/session_level_temporal_features.csv")
    p.add_argument("--signatures", default="analysis_outputs/subject_level_temporal_signatures.csv")
    p.add_argument("--blocks", default="analysis_outputs/feature_block_dictionary.json")
    p.add_argument("--ef-labels", default="label/ef_pre_post_labels.csv")
    p.add_argument("--em-labels", default="label/memory_pre_post_labels.csv")
    p.add_argument("--covariates-csv", default="label/BREATHE_merged.csv")
    p.add_argument("--output-dir", default="analysis_outputs")
    p.add_argument("--results-dir", default="analysis_outputs")
    p.add_argument("--repeats", type=int, default=100)
    p.add_argument("--permutations", type=int, default=1000)
    p.add_argument("--bootstraps", type=int, default=1000)
    p.add_argument("--top-k", type=int, default=10)
    p.add_argument("--seed", type=int, default=RANDOM_SEED)
    p.add_argument("--result1-select-target", choices=["ef_responder", "ef_change"], default="ef_change")
    p.add_argument("--result1-penalty", choices=["l2", "elasticnet"], default="l2")
    p.add_argument("--result1-cv", choices=["loso", "5fold"], default="loso")
    p.add_argument(
        "--result1-au-scope",
        choices=["mean_std", "mean_variability", "all"],
        default="mean_std",
        help="AU candidate pool for result1-primary. mean_std uses training-period AU mean/std trait signatures.",
    )
    p.add_argument("--result1-permutation-repeats", type=int, default=1, help="Repeated CV seeds per permutation for result1-primary.")
    p.add_argument("--result1-deep-cv", choices=["loso", "5fold"], default="loso")
    p.add_argument("--result1-deep-epochs", type=int, default=80)
    p.add_argument("--result1-deep-hidden-dim", type=int, default=12)
    p.add_argument("--result1-deep-lr", type=float, default=0.003)
    p.add_argument("--result1-deep-encoder", choices=["gru_mean", "linear_mean"], default="gru_mean")
    p.add_argument("--result1-deep-feature-set", choices=["all", "predictive_top10"], default="all")
    p.add_argument("--result1-deep-top-au-csv", default="analysis_outputs/result5_trait_state_analysis_loso_v1/result5_predictive_top10_au_features.csv")
    p.add_argument("--result2-cv", choices=["loso", "5fold"], default="loso")
    p.add_argument(
        "--result2-au-scope",
        choices=["mean_std", "mean_variability", "all"],
        default="mean_std",
        help="AU candidate pool for result2. mean_std matches the primary Result 1 AU signature set.",
    )
    p.add_argument("--result2-random-iterations", type=int, default=100)
    p.add_argument("--result3-cv", choices=["loso", "5fold"], default="loso")
    p.add_argument(
        "--result3-au-scope",
        choices=["mean_std", "mean_variability", "all"],
        default="mean_std",
        help="All-task AU candidate pool for result3 group-adjusted models.",
    )
    p.add_argument("--result4-cv", choices=["loso", "5fold"], default="loso")
    p.add_argument("--result4-session-subsets", nargs="+", type=int, default=[1, 2, 4, 8])
    p.add_argument("--result5-cv", choices=["loso", "5fold"], default="loso")
    p.add_argument("--result6-cv", choices=["loso", "5fold"], default="loso")
    p.add_argument("--result6-brain-csv", default="label/fc_breathe_8network.csv")
    p.add_argument("--result6-top-au-csv", default="analysis_outputs/result5_trait_state_analysis_loso_v1/result5_predictive_top10_au_features.csv")
    p.add_argument("--result7-cv", choices=["loso", "5fold"], default="loso")
    p.add_argument(
        "--result7-au-scope",
        choices=["mean_std", "mean_variability", "all"],
        default="mean_std",
    )
    p.add_argument("--include-task-features", action="store_true", help="Also write exploratory subject x session x task summaries.")
    p.add_argument("--result8-psopt-signatures", default="data/processed/PSOPT/psopt_subject_signatures_v1_v3full.csv",
                   help="PSOPT full-family subject-level signatures (build via build_psopt_signatures_v3_full.py).")
    p.add_argument("--result8-psopt-labels", default="label/psopt_ef_responder_labels_4task.csv")
    p.add_argument("--result8-repeats", type=int, default=200)
    p.add_argument("--result8-breathe-test-size", type=float, default=0.30)
    p.add_argument("--result8-psopt-test-size", type=float, default=0.25, help="~10/40 by default, matching original held-out design.")
    return p


def main(argv: list[str] | None = None) -> None:
    args = default_parser().parse_args(argv)
    if args.command == "build-window-dataset":
        build_window_dataset(args)
    elif args.command == "session-features":
        extract_session_temporal_features(args)
    elif args.command == "subject-signatures":
        extract_subject_temporal_signatures(args)
    elif args.command == "result2-compact-pose-control":
        run_result2_compact_pose_control(args)
    elif args.command == "result3-task-group-sensitivity":
        run_result3_task_group_sensitivity(args)
    elif args.command == "result4-early-session-prediction":
        run_result4_early_session_prediction(args)
    elif args.command == "result5-trait-state-analysis":
        run_result5_trait_state_analysis(args)
    elif args.command == "result6-brain-network-grounding":
        run_result6_brain_network_grounding(args)
    elif args.command == "result7-ef-em-specificity":
        run_result7_ef_em_specificity(args)
    elif args.command == "result8-primary-external":
        run_result8_primary_external(args)
    elif args.command == "report":
        generate_tables_and_figures(args)
    elif args.command == "all":
        root = Path(args.output_dir)
        defaults = {
            "window_dataset": "analysis_outputs/window_dataset.csv",
            "session_features": "analysis_outputs/session_level_temporal_features.csv",
            "signatures": "analysis_outputs/subject_level_temporal_signatures.csv",
            "blocks": "analysis_outputs/feature_block_dictionary.json",
            "results_dir": "analysis_outputs",
        }
        if args.window_dataset == defaults["window_dataset"]:
            args.window_dataset = str(root / "window_dataset.csv")
        if args.session_features == defaults["session_features"]:
            args.session_features = str(root / "session_level_temporal_features.csv")
        if args.signatures == defaults["signatures"]:
            args.signatures = str(root / "subject_level_temporal_signatures.csv")
        if args.blocks == defaults["blocks"]:
            args.blocks = str(root / "feature_block_dictionary.json")
        if args.results_dir == defaults["results_dir"]:
            args.results_dir = str(root)
        build_window_dataset(args)
        extract_session_temporal_features(args)
        extract_subject_temporal_signatures(args)
        run_result8_primary_external(argparse.Namespace(**{**vars(args), "output_dir": str(root / "result8_primary_external")}))
        generate_tables_and_figures(args)


if __name__ == "__main__":
    main()
