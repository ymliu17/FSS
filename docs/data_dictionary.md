# Data dictionary

## Feature naming convention

Every candidate feature name follows:

```
training_<across_session_agg>_<session_statistic>_<CHANNEL>_<window_statistic>
```

For example `training_sd_session_sd_AU17_mean`:

| Part | Value | Meaning |
|---|---|---|
| `training` | — | computed over training-session recordings |
| `sd` | across-session aggregation | standard deviation across the participant's sessions |
| `session_sd` | session-level statistic | within-session SD |
| `AU17` | channel | action unit 17 (chin raiser) |
| `mean` | window-level statistic | window-mean intensity |

Read outward: window-mean AU17 intensity → its SD within each session → the SD of that across
sessions. So the feature measures *how variable the participant's within-session variability is
from session to session*.

### The combinatorics: 2,208 candidates

| Axis | Count | Values |
|---|---|---|
| across-session aggregation | 4 | `mean`, `sd`, `median`, `early_late_change` |
| session-level statistic | 12 | `session_mean`, `session_sd`, `session_median`, `session_range`, and 8 more |
| channel | 23 | 20 action units + 3 head-pose (Pitch, Roll, Yaw) |
| window-level statistic | 2 | `mean`, `std` |

4 × 12 × 23 × 2 = **2,208**.

Quality control removes 4 channels × 96 features per channel = **384**, leaving **1,824** eligible:
AU11 (near-constant in these recordings) and the three head-pose channels.

## Action-unit channels

The 20 retained action units: AU01, AU02, AU04, AU05, AU06, AU07, AU09, AU10, AU12, AU14, AU15,
AU17, AU20, AU23, AU24, AU25, AU26, AU28, AU43 — plus AU11, which is excluded by quality control.

Intensities are estimated with py-feat 2.0.2 using the v1 (XGBoost) action-unit detector. The v2
(ConvNeXt) detector was evaluated and underperformed v1 on this task, so v1 was retained.

## The three signature features

| Feature | AU | Plain-language definition | Sign | ρ | \|bicor\| | Reselection |
|---|---|---|---|---|---|---|
| `training_sd_early_late_change_AU10_mean` | AU10 | across-session SD of the within-session early-to-late change in window-mean intensity | − | −0.357 | 0.375 | 99% |
| `training_sd_session_sd_AU17_mean` | AU17 | across-session SD of the within-session SD of window-mean intensity | − | −0.399 | 0.355 | 100% |
| `training_median_session_median_AU05_mean` | AU05 | across-session median of the within-session median of window-mean intensity | + | 0.308 | 0.324 | 97% |

`ρ` is the Spearman correlation with continuous EF change; `|bicor|` the absolute biweight
midcorrelation; reselection is the proportion of nested-LOSO folds in which that AU was selected.

## Outcomes

| Variable | Definition |
|---|---|
| `ef_change` | change in the executive-function composite from pre- to post-intervention. **Primary continuous outcome.** Strongly right-skewed (Shapiro p ≈ 3e-11, skew 3.35) — hence rank-based statistics throughout. |
| `ef_responder` | binary: `ef_change` above the responder threshold. Primary binary outcome. |
| `mem_change` | change in the episodic-memory composite. Exploratory only; not reported. |

The EF composite aggregates **four** executive tasks in each cohort, drawn from the NIH EXAMINER
battery. PSOPT administered the tasks on tablet through the TabCAT platform, which is why its
exported files and variable names carry TabCAT labels; this is a difference in administration
format, not a different battery. The **same tests were used in both cohorts** for both executive function
(dot counting, flanker, set shifting and the Running Dots working-memory task, recorded as `wm` in
BREATHE) and episodic memory. Alternate
test versions were used at pre- and post-intervention. Composites are z-standardised within cohort,
so absolute composite values are not compared across cohorts.

## Key covariates

| Variable | Type | Notes |
|---|---|---|
| `age` | float | years |
| `sex` | categorical | |
| `education_years` | float | |
| `cognitive_status_0HC_1MCI` | binary | 0 = healthy control, 1 = mild cognitive impairment |
| `randomization_arm` | categorical | intervention arm |
| `ef_pre` | float | baseline EF composite; the strongest single competing predictor |
| `meanFD_T1`, `meanFD_T2` | float | mean framewise displacement (imaging quality) |

## Window-level variables

| Variable | Notes |
|---|---|
| `subject_id` | study identifier. **Never published.** |
| `session_id`, `session_number` | session identity and 1-based ordinal |
| `task_idx`, `window_idx_in_task` | task and within-task window ordinal |
| `n_frames_in_window`, `n_au_detected`, `mask_frame_rate` | per-window quality indicators |
| `has_face` | whether a face was detected in the window |
| `<AU>_mean`, `<AU>_std` | window-level action-unit summaries |
| `usable_strict` | PSOPT only; must be True to enter external validation |

Windows are 120 seconds. Per-interval cutoffs use `max(1, ceil(fraction × n_sessions))`, computed
**per participant**, because participants completed different numbers of sessions.

## Published results files

| File | Contents |
|---|---|
| `results/final_metrics/fss_primary_results.csv` | the nine primary rows (nested, fixed, external ×2, intervals ×5) |
| `results/final_metrics/fss_permutation.csv` | observed, null mean and p for both permutation tests |
| `results/final_metrics/locked_probability_link.json` | the two link parameters |
| `results/tables/table_s3_feature_dictionary.csv` | all 2,208 candidates with QC status |
| `results/tables/table_s4a_selection_cascade.csv` | 2,208 → 1,824 → 187 → 17 → 3 |
| `results/tables/table_s4b_au_level_ranking.csv` | the 17 per-AU representatives, ranked |
| `results/tables/table_s5b_primary_validation.csv` | the four primary validation rows |
| `results/tables/table_s6_incremental_value.csv` | ΔR² and ΔAUROC over each base model |
| `results/tables/table_s7a_task_robustness.csv` | leave-one-task-out and single-task, with CIs |

All are aggregate. None contains a participant identifier — verified on every test run.
