# Results

The aggregate results supporting every figure and table in the paper. **All files here are
aggregate — none contains a participant identifier or any participant-level row.** This is verified
on every test run by `tests/test_expected_outputs.py`.

| Subdirectory | Contents |
|---|---|
| `final_metrics/` | primary results, permutation nulls, the locked link, and the per-analysis aggregate metrics behind the supplementary tables |
| `figures/` | Figures 2, 3 and S1–S4, plus the standalone Figure 2 panels (PDF and 300-dpi PNG) |
| `tables/` | Table 1 and Tables S1A–S13 as CSV (Table S3 is also distributed as a spreadsheet with the Supplementary Information) |

## Headline files

| File | Contents |
|---|---|
| `final_metrics/fss_primary_results.csv` | the nine primary rows: nested LOSO, fixed signature, PSOPT frozen and recalibrated, and five interval analyses |
| `final_metrics/fss_permutation.csv` | observed AUROC, null mean and one-sided p for both permutation tests |
| `final_metrics/locked_probability_link.json` | the two link parameters (0.6126, 1.6002) |
| `final_metrics/permutation_nulls/fss_null_internal.csv` | the 1,000-iteration internal full-pipeline null |
| `final_metrics/permutation_nulls/fss_null_external.csv` | the 1,000-iteration external conditional null |
| `final_metrics/decision_curve/decision_curve_net_benefit.csv` | net benefit at every threshold, both cohorts and targets (Figure S4) |

## Figure naming

| File | Paper figure |
|---|---|
| `figure_2_fss_validation.pdf` | Figure 2 |
| `figure_2b_roc_curves.pdf` | Figure 2B, standalone |
| `figure_2c_fss_scatter.pdf` | Figure 2C, standalone |
| `figure_2de_interval_analysis.pdf` | Figures 2D and 2E, standalone |
| `figure_3_incremental_robustness.pdf` | Figure 3 |
| `figure_s1_flow_and_quality.pdf` | Figure S1 |
| `figure_s2_validation_diagnostics.pdf` | Figure S2 |
| `figure_s3_heterogeneity.pdf` | Figure S3 |
| `figure_s4_decision_curve.pdf` | Figure S4 |

**Figure 1 is not included.** It is an externally-authored pipeline schematic, not a plotted figure;
no script in this repository produces it.

## What was excluded

`_pruned_from_release.txt` lists every output withheld from this directory and why — superseded
fitted-logistic-regression results, exploratory analyses not reported in the paper, outputs that
predate the final signature, and one participant-level crosswalk. None is the source of a reported
number. All are preserved in the authors' internal archive.

One exclusion deserves emphasis: the **calibration/operating-characteristics output predates the
final signature and must not be cited.** The locked link reported in Table S5A is correct and comes
from `scripts/03_develop_fss.py`. Re-run `scripts/sensitivity/calibration_operating_points.py` before
citing any sensitivity, specificity or threshold-based operating characteristic.

See `../docs/reproducibility.md` §3 for the full list of known limitations.
