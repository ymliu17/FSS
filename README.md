# Early-session facial dynamics predict executive-function response to digital cognitive interventions in older adults

Reference implementation and reproducibility materials for the **Facial Signature Score (FSS)** — a
three-feature facial action-unit marker that predicts who will improve in executive function after
a digital cognitive-training intervention, estimated from video recorded during the training
sessions themselves.

Developed on the **BREATHE** cohort (n = 87) and externally validated on the **PSOPT** cohort
(n = 39), with development and validation kept strictly separate.

---

## Citation

> Early-session facial dynamics predict executive-function response to digital cognitive
> interventions in older adults: development and external validation. *bioxiv*
> (2026). `10.1101/2025.07.29.667519v3`

---

## The Facial Signature Score

The marker of record is an **equal-weight** composite of three participant-level features:

| Feature | Action unit | What it captures | Sign |
|---|---|---|---|
| `training_sd_early_late_change_AU10_mean` | AU10 (upper-lip raiser) | across-session variability in the within-session early-to-late change | **−** |
| `training_sd_session_sd_AU17_mean` | AU17 (chin raiser) | across-session variability in within-session variability | **−** |
| `training_median_session_median_AU05_mean` | AU05 (upper-lid raiser) | typical expression level across sessions | **+** |

```
FSS = [ −z(AU10 feature) − z(AU17 feature) + z(AU05 feature) ] / 3
```

Two of the three features are *instability* measures that predict **worse** response; the third is
a *level* measure that predicts **better** response.

**There are no fitted feature weights.** The weights are fixed at 1/3 and the signs at (−1, −1, +1).
The only fitted parameters in the entire marker are the two coefficients of a locked univariable
link used for probability estimation and calibration:

```
logit(p) = 0.6126 + 1.6002 × FSS
```

Because that link is monotone, AUROC is identical on the FSS and probability scales, so
discrimination is computed directly from the FSS.

This design is deliberate. With 87 development participants, fitting three feature weights plus an
intercept invites overfitting; the equal-weight composite outperformed the fitted three-feature
logistic model on every internal and external metric, and it is what makes the external transfer
credible.

### Headline results

| Analysis | Cohort | n | AUROC (95% CI) | Spearman ρ |
|---|---|---|---|---|
| Nested LOSO (features reselected per fold) | BREATHE | 87 | 0.768 (0.66–0.86) | 0.419 |
| Fixed signature | BREATHE | 87 | 0.796 (0.70–0.89) | 0.488 |
| **Frozen external validation** | **PSOPT** | **39** | **0.781 (0.60–0.93)** | **0.303** |
| Recalibrated external (sensitivity) | PSOPT | 39 | 0.790 (0.60–0.94) | 0.323 |

Permutation inference (1,000 iterations, one-sided): internal full-pipeline **p = 0.030**
(the null re-runs feature selection under permutation, so it accounts for selection optimism);
external conditional **p = 0.002**.

The signature is detectable early: using only the **first 25%** of each participant's training
course still gives AUROC 0.672 internally and 0.741 externally.

---

## Repository structure

```
config/          path and analysis configuration (copy paths.example.yaml -> paths.yaml)
src/facial_signature/
                 the library: core implementation, feature construction, FSS, validation
scripts/         numbered, executable analysis stages (01 -> 14)
  sensitivity/   sensitivity and robustness analyses
  preprocessing/ video -> action units -> windows (needs restricted raw data)
data/
  schemas/       required structure of each restricted input
  example/       SYNTHETIC example data, clearly labelled; no study data
results/         published figures, tables and aggregate metrics
tests/           reproducibility, leakage and privacy checks
docs/            workflow, data dictionary, reproducibility, privacy, version history
```

---

## Installation

```bash
git clone <repository-url>
cd facial-signature

conda env create -f environment.yml
conda activate facial_signature
pip install -e .
```

Or with pip alone:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

Python ≥ 3.10. The heavy extraction dependencies (py-feat, torch, OpenCV) are **optional** and are
needed only for stage 01; see `[project.optional-dependencies]` in `pyproject.toml`.

### Configuration

```bash
cp config/paths.example.yaml config/paths.yaml
# then edit config/paths.yaml to point at your data
```

`config/paths.yaml` is git-ignored, because in a real deployment it points at restricted data.
`config/analysis_config.yaml` holds the analysis constants (seed, K, thresholds, the locked link)
and **is** tracked — changing it produces a different analysis from the published one, and the
tests will tell you so.

---

## Required restricted inputs

**No participant-level data are distributed with this repository.** All eight inputs below contain
restricted study data:

| Config key | Contents |
|---|---|
| `breathe_signatures` | participant-level table of the 2,208 candidate features (BREATHE) |
| `breathe_windows` | window-level (120 s) facial features (BREATHE) |
| `ef_labels` | executive-function pre/post outcomes (four-task EXAMINER composite) |
| `em_labels` | episodic-memory pre/post outcomes (exploratory analysis only) |
| `breathe_merged` | demographics, cognitive status, randomisation arm, baseline covariates |
| `psopt_signatures` | participant-level facial signatures (PSOPT) |
| `psopt_windows` | window-level (120 s) facial features (PSOPT) |
| `psopt_labels` | executive-function responder labels (four-task EF composite; EXAMINER tasks administered on tablet via TabCAT) |

Each is documented in [`data/schemas/`](data/schemas/) — column names, dtypes, expected row counts,
and which columns are strictly required. Scripts **fail with an explicit error** naming the missing
file and its schema rather than silently producing an empty result.

`data/example/` contains **synthetic** files matching those schemas, generated from independent
random draws with seed 42. Every row carries a `SYNTHETIC_EXAMPLE_DATA_NOT_STUDY_DATA` marker.
They exercise the code paths; they will **not** reproduce the published numbers and must never be
analysed as if they were study data.

---

## Running the analysis

Minimal end-to-end sequence:

```bash
conda env create -f environment.yml
conda activate facial_signature

python scripts/03_develop_fss.py              --config config/paths.yaml
python scripts/04_run_internal_validation.py  --config config/paths.yaml
python scripts/05_run_external_validation.py  --config config/paths.yaml
python scripts/10_make_main_figures.py        --config config/paths.yaml
```

Full sequence:

| Stage | Script | Produces |
|---|---|---|
| 01 | `01_build_features.py` | the 2,208 candidate features (needs raw recordings) |
| 02 | `02_run_quality_control.py` | participant flow, recording quality |
| 03 | `03_develop_fss.py` | fixed-signature development, the locked link |
| 04 | `04_run_internal_validation.py` | nested LOSO, permutation nulls |
| 04c | `04c_run_responder_definitions.py` | responder-definition sensitivity (Table S8) |
| 05 | `05_run_external_validation.py` | PSOPT frozen and recalibrated |
| 05c | `05c_run_signature_composition.py` | signature-composition sensitivity (Table S12) |
| 05d | `05d_run_decision_curve.py` | decision-curve analysis (Table S13, Figure S4) |
| 06 | `06_run_early_course.py` | first 25% / 50% / full course |
| 06c | `06c_run_early_course_sensitivity.py` | early-course composition, de novo early model, course-length matching (Tables S9, S10) |
| 07 | `07_run_incremental_analyses.py` | incremental value over base models |
| 08 | `08_run_task_robustness.py` | leave-one-task-out, single task |
| 09 | `09_run_heterogeneity.py` | intervention arm, cognitive status |
| 09c | `09c_run_subgroups.py` | subgroups, CU vs MCI, participant characteristics (Tables 1, S11) |
| 10 | `10_make_main_figures.py` | Figures 2 and S2, Tables S5A–S5C |
| 10b | `10b_make_figure3.py` | Figure 3 |
| 11 | `11_make_supplementary_figures.py` | Figures S1 and S3, Tables S2, S6, S7A |
| 12 | `12_make_supplementary_tables.py` | Tables S3, S4A–S4C, S7B |
| 13 | `13_build_supplementary_document.py` | a draft Supplementary Information document (working dir; not distributed, not the submitted SI) |
| 14 | `14_collect_published_results.py` | copies the curated subset into `results/` |

Stages carry `b` suffixes for detail analyses (e.g. `04b`) and live in `sensitivity/` when they
support a robustness claim rather than a headline number. Execution order and dependencies are in
[`docs/analysis_workflow.md`](docs/analysis_workflow.md).

Every script accepts `--config`, `--output-dir` and `--seed`, creates its output directories, and
writes a run record (inputs, outputs, software versions, seed, duration) to
`<output_dir>/_runs/<script>.run.json`.

### Expected outputs

- `results/final_metrics/fss_primary_results.csv` — the nine primary rows
- `results/final_metrics/fss_permutation.csv` — both permutation tests
- `results/figures/figure_2_fss_validation.pdf`, `figure_3_incremental_robustness.pdf`
- `results/figures/figure_s1..s3_*.pdf`
- `results/tables/table_s1a..s7b_*.csv`

---

## Reproducibility

```bash
pytest                    # everything
pytest -m "not slow"      # skip nested LOSO and the permutations (~1 minute)
```

The tests verify the FSS feature names, the direction vector, equal weighting, the locked link
constants, the absence of fitted feature weights in the marker, that no PSOPT outcome reaches
development, that nested LOSO reselects inside every fold, that frozen validation uses development
standardisation, that recalibration changes only the predictor standardisation, and that the
published AUROCs and permutation p-values are reproduced.

**Nothing is hard-coded to force a pass.** Each assertion recomputes the value from the analysis
code. Tests needing restricted data skip — visibly — when it is absent, rather than passing
vacuously.

Seed 42 throughout. Two notes that will otherwise look like errors:

- **The primary and interval analyses have different sample sizes.** The primary pipeline uses the
  precomputed participant-level feature table (BREATHE n = 87); the early-course and
  task-robustness analyses rebuild features from window-level data (BREATHE full course n = 88).
  These are distinct estimates of the same quantity, not a discrepancy.
- **The Table S4A screening cascade is computed on n = 90**, all participants with an EF-change
  value, whereas the model is fitted on the n = 87 complete cases. Screening on n = 87 yields 193
  surviving features instead of 187.

See [`docs/reproducibility.md`](docs/reproducibility.md).

---

## Data availability

The BREATHE and PSOPT participant-level data — including all facial video recordings, extracted
frames, and clinical, cognitive and neuroimaging measures — **are not publicly available.** They
are identifiable human-subjects data collected under institutional review board approval and
participant consent that does not permit public release.

De-identified derived data may be available to qualified researchers under a data-use agreement,
subject to IRB approval. Contact the corresponding author. The aggregate results supporting every
figure and table in the paper **are** included here, under `results/`.

Nothing in this repository contains facial images, video, participant identifiers, dates, or
protected health information. See
[`docs/privacy_and_data_access.md`](docs/privacy_and_data_access.md).

---

## Licence

Code, configuration and documentation: **MIT** ([`LICENSE`](LICENSE)).

The licence covers the software only. It does not grant any right to the study data, which are not
distributed. The figures and tables under `results/` may be subject to the publisher's copyright once
the article is published — confirm before reuse.

The manuscript text and Supplementary Information are **not** included in this repository. Cite the
published article instead.

---

## Contact

Corresponding author: `yl2025@stanford.edu` (Stanford University).

For reproducibility problems, please open an issue with the failing command, the full traceback,
and the output of `python -c "import facial_signature, sys; print(facial_signature.__version__, sys.version)"`.
Please do not attach study data to an issue.
