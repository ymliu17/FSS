# Analysis workflow

Execution order, dependencies, and what each stage produces. Stages are numbered in intended order;
a `b`/`c` suffix marks a detail analysis that supports the same reported result as its parent.

---

## Dependency graph

```
                          RESTRICTED INPUTS
                                 |
  01_build_features  ------------+  (raw recordings -> 2,208 candidate features)
                                 |
  02_run_quality_control --------+  (participant flow, recording quality)
                                 |
  03_develop_fss ----------------+  fixed signature + LOCKED PROBABILITY LINK
        |                        |
        +--> 04_run_internal_validation   nested LOSO + permutation nulls
        |        +--> 04c responder definitions
        |                        |
        +--> 05_run_external_validation   PSOPT frozen + recalibrated
        |        +--> 05c signature composition, 05d decision curve
        |                        |
        +--> 06_run_early_course          first 25% / 50% / full course
        |        +--> 06c early-course composition, de novo early model, course-length matching
                                 |
  07_run_incremental_analyses ---+  incremental value over base models
  08_run_task_robustness --------+  leave-one-task-out, single task
  09_run_heterogeneity ----------+  intervention arm, cognitive status
      +--> 09c subgroups, CU vs MCI, Table 1 (needs 09b's PSOPT group map)
                                 |
                          +------+------+
                          |             |
              10/11 figures        12 tables
                          |             |
                          +------+------+
                                 |
                    13_build_supplementary_document
                                 |
                    14_collect_published_results  -> results/
```

Stages 03–09 are independent of one another **except** that 05 and 06 need the locked probability
link, which 03 produces. Each re-derives it from the development cohort rather than reading a file,
so they can be run in any order; the link is deterministic.

---

## Stages

### 01 — `01_build_features.py`

Builds the 2,208 candidate participant-level features from window-level action-unit estimates:

```
frame -> 120 s window -> session -> participant
```

4 across-session aggregations × 12 session-level statistics × 23 channels (20 action units +
3 head-pose) × 2 window-level statistics = **2,208**.

```bash
python scripts/01_build_features.py all --config config/paths.yaml
```

Subcommands: `windows`, `sessions`, `participants`, `report`, `all`. Requires the restricted raw
recordings and the optional extraction dependencies. **Most users reproducing the paper already have
the participant-level feature table and should start at stage 02.**

Replaces four single-line shim scripts that each hard-coded one subcommand.

### 02 — `02_run_quality_control.py`, `02b_run_quality_confound.py`

Participant flow and recording quality (Table S2, Figure S1); the quality-confound sensitivity
analysis checks that recording quality does not drive the association.

Channel-level quality control removes 4 channels × 96 features = **384**, leaving **1,824** eligible
features: the near-constant AU11 channel and the three head-pose channels (Pitch, Roll, Yaw).

### 03 — `03_develop_fss.py`

Evaluates the fixed three-feature signature on BREATHE and fits the locked two-parameter
probability link. **Reads no PSOPT data at all** — enforced by `tests/test_no_data_leakage.py`.

Produces the fixed-signature row of Table S5B and the link in Table S5A.

### 04 — `04_run_internal_validation.py`, `04b_run_internal_subgroups.py`

Nested leave-one-subject-out cross-validation. Every outcome-informed step — screening,
deduplication, ranking, top-K selection, direction alignment, standardisation — is repeated inside
each training fold, so the nested estimate is not contaminated by selection on the full sample.

Also runs both permutation tests:

- **internal, full-pipeline**: permute the outcome and re-run the *entire* pipeline including
  feature selection. The null mean is ≈0.714, well above chance — that gap *is* selection optimism,
  and it is why a naive null would be misleading.
- **external, conditional**: conditional on the locked signature; null mean ≈0.499.

1,000 iterations, one-sided. Takes about 4 minutes.

### 04c — `04c_run_responder_definitions.py`

Responder-definition sensitivity (Table S8). The signature is selected on continuous EF change, so
alternative binary thresholds change only the evaluation labels: EF change > 0 (primary), > 0.2 and
> 0.5 SD of baseline EF, and the Jacobson–Truax reliable change index > 1.0 and > 1.645
(SDdiff = √2 · SD(baseline EF) · √(1 − r), r the pre–post correlation). BREATHE: nested and fixed FSS;
PSOPT: frozen and recalibrated. AUROCs from fewer than 10 responders are flagged.

### 05 — `05_run_external_validation.py`, `05b_run_external_detail.py`

Applies the locked signature and locked link to PSOPT in two standardisation modes:

| Mode | Standardisation | Role |
|---|---|---|
| **frozen** | development parameters applied unchanged | **primary** |
| recalibrated | re-estimated from the external *predictor* distribution alone | sensitivity |

Recalibration is **outcome-independent** — only the predictor mean and SD change, so it remains a
genuine external validation. `tests/test_external_locking.py` verifies this by permuting the external
outcome and confirming the recalibrated parameters do not move.

### 05c — `05c_run_signature_composition.py`

Signature-composition sensitivity (Table S12). Under nested LOSO the positive slot alternates between
the AU05 feature and `training_slope_session_iqr_AU24_std`, and bootstrap reselection of each AU is
below 40% (`docs/reproducibility.md` §3.1). Scores three fixed compositions with the published
equal-weight formula — published (AU10−, AU17−, AU05+), AU24 substituted for AU05, and AU10−, AU17−
alone — in BREATHE and in PSOPT (frozen and recalibrated). The alternatives were defined after the
signature was locked: a sensitivity analysis, not competing models.

### 05d — `05d_run_decision_curve.py`

Decision-curve analysis (Table S13, Figure S4). Net benefit of the locked FSS through the locked link
at thresholds 0.05–0.95, against treat-all and treat-none, for predicting response and for flagging
non-response (p = 1 − p_response). BREATHE uses the **nested out-of-fold** FSS, so the curve carries no
selection optimism; PSOPT uses the frozen FSS. About 4 minutes (it runs the nested LOSO).

### 06 — `06_run_early_course.py`, `06b_run_early_course_detail.py`

First 25%, first 50%, and full course. Features are **rebuilt from window-level data** for each
interval, with a per-participant cutoff of `max(1, ceil(fraction × n_sessions))`.

> **This is a different feature construction from stages 03–05** and yields a different sample size
> (BREATHE full course n = 88 versus n = 87). Keep the two labelled separately when reporting.

### 06c — `06c_run_early_course_sensitivity.py`

Interval-reconstruction pipeline. Sessions actually used at each interval (Table S9A); participants
excluded at shorter intervals versus those retained (Table S9B); a **de novo early model** that rebuilds
every candidate feature from the first 25% / 50% of sessions, re-runs the complete nested selection on
early data and then applies the locked early signature to PSOPT (Table S9C); and PSOPT restricted to its
first 8, or 8 evenly spaced, sessions to match the BREATHE course length (Table S10).

### 07 — `07_run_incremental_analyses.py`, `07b_run_external_incremental.py`

Incremental value of the FSS over two base models: conventional behavioural predictors, and baseline
characteristics (with and without baseline EF).

Reports both ΔR² (in-sample, continuous outcome) and ΔAUROC (cross-validated, binary outcome).
**These are distinct estimands and are not expected to agree** — an in-sample variance increment can
be significant while a cross-validated discrimination increment has a CI spanning zero. Stage 07 reports the fixed-signature estimates and,
since 1.1.0, the **fully nested** estimates, in which the whole selection cascade is re-run inside every
LOSO training fold (`d1c_nested_incremental.csv`). Under full nesting the increment over behavioural
measures holds (ΔAUROC 0.31, 95% CI 0.15–0.45) but the increments over baseline characteristics do not
(0.04, −0.05 to 0.14; with baseline EF 0.00, −0.07 to 0.07).

### 08 — `08_run_task_robustness.py`

Leave-one-task-out and single-task analyses with bootstrap 95% CIs (Table S7A, Figure 3C). Tests
whether the signal depends on any single cognitive challenge.

### 09 — `09_run_heterogeneity.py`, `09b_run_external_heterogeneity.py`

Intervention-arm and cognitive-status (cognitively unimpaired vs mild cognitive impairment)
interactions (Table S7B, Figure S3), on the primary analysis samples. Both cohorts use the same
baseline-adjusted model (post-EF ~ baseline EF + FSS + group + FSS × group, HC3); the unadjusted
change-score form is written alongside as a sensitivity analysis.

### 09c — `09c_run_subgroups.py`

Subgroup performance with FSS × subgroup interaction tests (Table S11A), the FSS and its features in
cognitively unimpaired versus MCI participants (Table S11B), and participant characteristics by cohort
and cognitive status (Table 1). Reads the PSOPT group map written by stage 09b.

### 10–13 — figures, tables, document

| Script | Output | Owns |
|---|---|---|
| `10_make_main_figures.py` | Figure 2, standalone panels 2B–2E, Figure S2, Tables S5A–S5C | Figure 2 and Table S5 |
| `10b_make_figure3.py` | Figure 3 | Figure 3 |
| `11_make_supplementary_figures.py` | Figures S1, S3; Tables S2, S6, S7A | those outputs (not Figure S2) |
| `12_make_supplementary_tables.py` | Tables S3, S4A–C, S7B | those tables |
| `04c_run_responder_definitions.py` | Table S8 | that table |
| `05c_run_signature_composition.py` | Table S12 | that table |
| `05d_run_decision_curve.py` | Table S13, Figure S4 | those outputs |
| `06c_run_early_course_sensitivity.py` | Tables S9A–C, S10 | those tables |
| `09c_run_subgroups.py` | Tables 1, S11A, S11B | those tables |
| `12b_make_table_s1.py` | Tables S1A, S1B | those tables |
| `13_build_supplementary_document.py` | a draft Supplementary Information `.docx` (working dir only; not distributed, and not the submitted SI) | assembly |

**Exactly one script owns each output file.** The original code had three scripts writing the same
Figure 2 filenames and two writing Figure S2, so results depended on undocumented run order. That
is fixed: `11_make_supplementary_figures.py` no longer draws Figure S2, and
`12_make_supplementary_tables.py` no longer writes Tables S5A/S5B.

### 14 — `14_collect_published_results.py`

Assembles the per-stage outputs of 03–06 into `results/final_metrics/fss_primary_results.csv` and
copies the curated, non-identifiable subset of outputs into `results/` under publication filenames
(`figure2_new.pdf` → `figure_2_fss_validation.pdf`, and so on).

Nothing participant-level is copied. Missing files are **reported, not silently skipped**.

---

## Working directory vs published directory

Scripts write to the working directory (`outputs.working_dir`, default `analysis_outputs/`), which is
git-ignored because it accumulates participant-level derivatives. Stage 14 copies only the
publishable subset into `results/`, which is tracked. This keeps the analysis code untouched — no
output path in any analysis script was rewritten — while ensuring nothing participant-level can
reach git.

---

## Sensitivity analyses

In `scripts/sensitivity/`, each supporting a robustness claim rather than a headline number:

| Script | Question |
|---|---|
| `screen_normality_diagnostics.py` | why Spearman rather than Pearson (Shapiro p ≈ 3e-11, skew 3.35) |
| `selection_stability.py` | how often each AU is reselected across bootstrap resamples |
| `directional_coverage_sensitivity.py` | does symmetric selection change the signature |
| `calibration_operating_points.py` | sensitivity/specificity across thresholds |
| `permutation_lr_precursor.py` | the earlier fitted-LR permutation, retained as history |
| `cohort_comparison.py` | how BREATHE and PSOPT differ at baseline |
| `incremental_over_covariates.py` | incremental value over individual covariates |
| `incremental_early_intervals.py` | incremental value by training interval |
| `external_incremental_early.py` | external incremental value by interval |
| `arm_interaction_early.py` | arm interaction within early intervals |

Two of these read outputs that were generated before the final signature was adopted and have not
been re-run; see `docs/reproducibility.md`.
