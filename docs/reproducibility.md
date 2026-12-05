# Reproducibility

What is reproducible from this repository, what is not, and the things that will look like bugs but
are not.

---

## 1. What the tests verify

```bash
pytest                  # everything (~6 minutes with data)
pytest -m "not slow"    # skip nested LOSO and the permutations (~1 minute)
```

| # | Check | Test |
|---|---|---|
| 1 | the three exact FSS feature names | `test_fss_formula.py` |
| 2 | direction vector is exactly (−1, −1, +1) | `test_fss_formula.py` |
| 3 | equal-weight averaging (verified by recomputing the arithmetic, and by order-invariance) | `test_fss_formula.py` |
| 4 | locked link is intercept 0.6126, slope 1.6002 | `test_fss_formula.py` |
| 5 | no fitted logistic coefficients enter the marker (source inspection of the scorer) | `test_fss_formula.py` |
| 6 | no PSOPT outcome information reaches development | `test_no_data_leakage.py` |
| 7 | nested LOSO repeats every outcome-informed step inside each training fold | `test_no_data_leakage.py` |
| 8 | frozen external validation uses development standardisation | `test_external_locking.py` |
| 9 | recalibration changes only the predictor standardisation (verified by permuting the external outcome) | `test_external_locking.py` |
| 10 | the published primary results are reproduced within rounding tolerance | `test_expected_outputs.py` |
| 11 | figure and table scripts complete | `test_expected_outputs.py` |
| 12 | no published file contains identifiers, credentials or absolute local paths | `test_expected_outputs.py` |

**No result is hard-coded to make a test pass.** Every numeric assertion recomputes the value by
calling the analysis code. Tests requiring restricted data are marked `requires_data` and **skip
visibly** when it is absent — a skip is reported, never silently counted as a pass. The fixture also
refuses to treat the synthetic examples as real data, so pointing `paths.yaml` at `data/example/`
skips the numeric tests rather than asserting against noise.

### Verified reproduction

Running stages 03–05 against the study data reproduces the published values exactly:

| Quantity | Published | Reproduced |
|---|---|---|
| BREATHE fixed-signature AUROC (95% CI) | 0.796 (0.70–0.89) | 0.796 (0.70–0.89) |
| BREATHE fixed-signature Spearman ρ | 0.488 | 0.488 |
| Locked link | 0.6126 + 1.6002 × FSS | +0.6126 +1.6002 × FSS |
| BREATHE nested LOSO AUROC (95% CI) | 0.768 (0.66–0.86) | 0.768 (0.66–0.86) |
| PSOPT frozen AUROC (95% CI) | 0.781 (0.60–0.93) | 0.781 (0.60–0.93) |
| PSOPT recalibrated AUROC (95% CI) | 0.790 (0.60–0.94) | 0.790 (0.60–0.94) |
| Internal permutation p | 0.030 | 0.030 |
| External permutation p | 0.002 | 0.002 |

This matters because the analysis was **relocated** during packaging: a single script that performed
development, internal validation, external validation and the interval analyses was split into
stages 03–06, with the computation factored into `facial_signature.pipeline`. The split moved code
without rewriting it, and the table above is the evidence.

---

## 2. Things that look like errors and are not

### 2.1 The primary and interval analyses have different sample sizes

Two different feature constructions are used, deliberately:

| Pipeline | Construction | BREATHE n | Fixed-signature AUROC | ρ |
|---|---|---|---|---|
| **primary** (stages 03–05) | precomputed participant-level feature table | **87** | 0.796 | 0.488 |
| **interval** (stage 06) | rebuilt from window-level data | **88** (full course) | 0.783 | 0.470 |

These are **distinct estimates of the same quantity**, not a discrepancy and not a failed
reproduction of one another. The interval pipeline must rebuild features from windows in order to
restrict to a fraction of the course, and that rebuild recovers one participant the precomputed
table drops. Any report that mixes the two without labelling them will look self-contradictory.

### 2.2 The screening cascade is computed on n = 90, not n = 87

Table S4A's stage-3 count (187 features surviving the Spearman screen) is computed on the **full**
development frame — every participant with an EF-change value, n = 90 — whereas the model is fitted
on the n = 87 complete cases for the three signature features.

Screening on n = 87 instead yields **193** surviving features, because Spearman p-values shift with
N. Both counts are correct for their frame. `test_screening_count_is_sensitive_to_the_analysis_frame`
pins both down so the distinction cannot silently drift.

### 2.3 The internal permutation null sits at 0.714, not 0.50

The internal test is a **full-pipeline** null: the outcome is permuted and the entire pipeline,
*including feature selection*, is re-run. Selecting three features from 1,824 candidates on permuted
data still finds apparently-predictive features, so the null centres well above chance. That gap is
selection optimism, quantified.

A null that fixed the signature and permuted only the outcome would centre on 0.50 and would report a
far smaller p-value — and would be wrong, because it would not price in the selection. The external
null *is* conditional (the signature is genuinely locked before PSOPT is touched) and does centre on
chance, at 0.499.

### 2.4 ΔR² is significant where ΔAUROC's CI includes zero

For the fully-adjusted base model: ΔR² = 0.05 with partial F p < 0.001, but ΔAUROC = 0.06 with
95% CI −0.01 to 0.14.

These are different estimands: ΔR² is in-sample on the continuous outcome, ΔAUROC is cross-validated
on the dichotomised outcome. They are not expected to agree, and the honest summary is the one with
the wider interval. Dichotomising is not the cause — the in-sample binary likelihood-ratio test is
also significant (p = 0.0005); the cause is the move from in-sample to cross-validated, plus AUROC's
insensitivity near the ceiling.

### 2.5 The nested AUROC is lower than the fixed-signature AUROC

0.768 versus 0.796, and that ordering is required. The nested estimate re-derives the signature
without the held-out participant; the fixed-signature estimate uses features chosen with that
participant in view. `test_nested_estimate_is_not_better_than_apparent` fails if the ordering ever
inverts, which would indicate leakage.

---

## 3. Known limitations of this release

### 3.1 Sensitivity outputs regenerated in 1.1.0

In 1.0.0 four sensitivity / quality-control outputs predated the final signature and their scripts
could not run inside the repository. In 1.1.0 every stage from 02 to 14 and every script in
`scripts/sensitivity/` runs end to end, so all of these outputs are regenerated under the final
signature. None is the source of a primary result.

One regenerated result should be read alongside the nested selection frequencies: under **bootstrap**
resampling (500 resamples, `sensitivity/selection_stability.py`) no action unit is selected in more
than about 40% of resamples (AU10 39%, AU17 32%, AU05 28%; AU20 30%), whereas nested leave-one-out
reselects the same three in 95% of folds. Leave-one-out training sets overlap by 86 of 87
participants, so high fold-to-fold agreement is expected and is not evidence of a stable signature.
The *identity* of the selected features is therefore not stable under resampling; the predictive
performance is (nested AUROC 0.77; the full-pipeline permutation null re-runs selection and so prices
this instability in). Stage 05c shows why: replacing the AU05 feature with its AU24 competitor, or
dropping the positive feature, leaves performance largely unchanged (Table S13).

### 3.2 Two values are hard-coded rather than computed

- **Table S4C's nested-LOSO selection frequencies** (AU17 100%, AU10 99%, AU05 97%) are literals in
  `12_make_supplementary_tables.py`. They were recomputed from the 87 nested folds in 1.1.0 and are
  correct. Note they are *nested-LOSO* frequencies, not the bootstrap frequencies produced by
  `sensitivity/selection_stability.py` (see 3.1).
- **Figure S1's participant-flow cascade** and **Table S2** are literal lists in
  `11_make_supplementary_figures.py`; the Table S2 rows affected by the 1.1.0 corrections were updated.

Both are accurate as reported; neither is currently derived from a generated file, so neither would
update automatically if the analysis changed. Retained at the authors' direction and recorded here.

### 3.3 Figure 1 is not generated by this repository

Figure 1 (the pipeline schematic, panels A–E) is an externally-authored illustration, not a plotted
figure. No script produces it and no source file is included. Figures 2, 3 and S1–S4 are fully
reproducible from this repository.

### 3.4 Font substitution

The published figures use Carlito, the metric-compatible open substitute for Calibri (which is
proprietary). If no Carlito font is found, matplotlib's default sans-serif is used: figures still
render and all values are identical, only the typeface differs. Place `.ttf` files in `config/fonts/`
or set `figures.font_dir` in `config/analysis_config.yaml`.

---

## 4. Determinism

Seed **42** everywhere (`config/analysis_config.yaml`, `facial_signature.runtime.DEFAULT_SEED`).

- Bootstrap CIs use a fresh `default_rng(42)` per call, so they do not depend on how many other
  bootstraps ran first — splitting the original script across stages could not perturb them.
- The permutation nulls use `default_rng(42)` (internal) and `default_rng(43)` (external).
- The selection cascade is fully deterministic.
- Nested LOSO iterates participants in fixed order.

Each run writes `<output_dir>/_runs/<script>.run.json` recording the script, config file, seed,
resolved inputs and outputs, package versions, platform, and duration.

Residual sources of variation across machines: BLAS/LAPACK differences may perturb the last one or
two decimal places of AUROC; `scipy.stats.rankdata` tie handling is stable but tie *structure*
depends on input precision. Neither affects any reported value at three decimal places.

---

## 5. Reproducing without the study data

```bash
cp config/paths.example.yaml config/paths.yaml   # data_root: data/example
pytest -m "not slow"
```

This exercises the FSS formula, the direction vector, the locked link, the selection-cascade
consistency checks, and every privacy check. The data-dependent numeric tests skip and say so. The
synthetic data **cannot** reproduce the published numbers — they are independent random draws, and
treating them otherwise would be a category error.
