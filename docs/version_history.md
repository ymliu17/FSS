# Version history

## 1.1.1 — 2026-12-06 — every table in the revised Supplementary Information is reproducible

### Added
- **Stage 04c** (Table S8): responder-definition sensitivity — EF change > 0.2 and > 0.5 SD of
  baseline EF and the Jacobson–Truax reliable change index > 1.0 and > 1.645.
- **Stage 06c** (Tables S9A–C, S10): sessions used at each interval, participants excluded at shorter
  intervals versus those retained, a de novo early-session model with nested selection on early data,
  and PSOPT restricted to its first 8 or 8 evenly spaced sessions.
- **Stage 09c** (Tables 1, S11A, S11B): subgroup performance with FSS × subgroup interactions, cognitively
  unimpaired versus MCI participants, and participant characteristics by cohort and cognitive status.
- `facial_signature.participants`: the participant-level analysis tables these stages share (kept in
  memory; nothing participant-level is written to `results/`).

These analyses were first run in a separate revision workspace; every new table reproduces that
workspace's output exactly.

### Changed
- **Table numbering follows the revised manuscript.** The signature-composition table is now
  **Table S12** (was S13 in 1.1.0) and the decision-curve table **Table S13** (was S14); published
  files renamed accordingly. Figure S4 is unchanged.
- **Table S6** now has three sections: (A) primary analysis with in-sample ΔR², the fully nested
  cross-validated ΔR² and ΔAUROC, and the fixed-signature ΔAUROC; (B) interval reconstruction; (C) PSOPT.
- **Figure S1** labels its third panel (C). **Figure S3B** names the arms (CCT+RFB, CCT+IR, IR) and
  wraps the x-axis label, which was clipped.
- Stage 13's draft Supplementary Information corrects the recording summary to a median of 154 valid
  windows (IQR 118–175) across a median of 7 sessions (IQR 6–8), the values Figure S1 plots. Stage 13
  remains a working draft and is not the submitted Supplementary Information.
- Stage ownership tables in `README.md` and `docs/analysis_workflow.md` corrected (stage 11 also writes
  Tables S2, S6 and S7A; stage 10 writes Figure S2 and Tables S5A–S5C).

### Unchanged
All primary results, and every published file not listed above, are byte-identical to 1.1.0.

## 1.1.0 — 2026-12-04 — every stage runs end to end; corrections for the npj revision

### The whole pipeline now runs from a clean checkout
In 1.0.0 only stages 03–06 and 14 had been executed inside this repository; the remaining stages were
carried over from the original flat project and **29 of them could not run here**: they used
`ROOT = Path(__file__).parent` (which, after the move into `scripts/`, pointed at the wrong directory)
or imported sibling scripts by their original module names. `facial_signature.paths` now restores
both idioms without touching analysis logic, and **all 32 stages were executed in order into an empty
output directory**. Stage 01 (raw video) and the remaining preprocessing scripts were not executed.

### Corrections to claims made in 1.0.0
The 1.0.0 notes below state that three fixes had been made. **They had not been**; they are made in
this release:
- Stage 12 still wrote the superseded fitted-logistic-regression Tables S5A/S5B and, running after
  stage 10, overwrote the FSS versions. Running the pipeline in README order therefore produced the
  superseded tables. Removed; stage 10 is now the only writer.
- Stage 11 still drew the superseded Figure S2 and overwrote stage 10's FSS version. Removed.
- The dead read of `a1_c1_nested_vs_fixed.csv` in stage 13 was still present. Removed.
`tests/test_expected_outputs.py::test_each_output_file_has_exactly_one_writer` now fails if any output
file has more than one writer (it reports exactly these two collisions on the 1.0.0 code).

### Analysis corrections (do not change the primary results)
- **PSOPT education coded 999 (unknown)** was entered into the external incremental model as 999
  years. Treated as missing: N 36 → 35, ΔR² 0.027 → 0.020, P .31 → .39.
- **Heterogeneity analyses (Table S7B, Figure S3)** now use the primary analysis samples (BREATHE
  N=87, MCI-only N=59; PSOPT N=39; previously 88 / 60 / 40, which included one participant per cohort
  without a complete signature) and **the same baseline-adjusted model in both cohorts** (previously
  PSOPT used an unadjusted change-score model although the Methods describe them as analogous). The
  unadjusted form is retained as a sensitivity analysis.
- Stage 07 adds the **fully nested incremental analysis** (selection re-run in every LOSO fold), and
  Figure 3A now shows it beside the fixed-signature estimate. Figure 3B is labelled as interval
  reconstruction.
- Stage 09 vendors a helper from an archived script; it fits the superseded logistic model and is used
  only for an unreported recording-quality check (flagged in the code).
- Hard-coded sample sizes in Tables S2 and S6 corrected or replaced by values read from stage outputs.
- EF battery description corrected: both cohorts used the same NIH EXAMINER tasks (PSOPT administered
  them on tablet via TabCAT). 1.0.0 wrongly described a "cross-instrument" validation.

### New analyses (Table S13, Table S14, Figure S4)
- **Stage 05c, signature composition.** Rescores the fixed signature with AU24 in place of AU05
  (the two features that compete for the positive slot under nested LOSO) and with the two negative
  features alone. BREATHE AUROC 0.80 / 0.80 / 0.77; PSOPT frozen 0.78 / 0.74 / 0.75. The AU05 and AU24
  features are essentially uncorrelated (Spearman ρ = 0.02), so the signal is carried mainly by AU10−
  and AU17−.
- **Stage 05d, decision-curve analysis** of the locked FSS through the locked link (BREATHE nested
  out-of-fold FSS; PSOPT frozen FSS), for predicting response and for flagging non-response.
- Both stages read only the cohorts and depend on no other stage output. They were added after the
  32-stage end-to-end run and executed into the same output directory; stage 14 was then re-run, and
  every previously published file was unchanged.

### Unchanged
Every primary result reproduces exactly: `fss_primary_results.csv`, `fss_permutation.csv`, the locked
link, and Tables S4A, S5A–S5C and S7A are byte-identical to 1.0.0.

## 1.0.0 — 2026-07-28 — initial public release

Packaged for publication from the internal analysis project. The equal-weight Facial Signature Score
is the marker of record.

### Analysis lineage

The reported analysis is the last of several development lines. The earlier ones are preserved in the
internal archive, not here, but the sequence matters for anyone comparing this repository against
earlier drafts or preprints:

| Stage | What it was | Why superseded |
|---|---|---|
| Cross-cohort screening (AU04 + AU10) | features screened using both cohorts | not a strict external validation: selection saw the validation cohort |
| Dual-statistic screen (Pearson **and** Spearman concordance) | required both statistics to agree | non-standard; with a strongly skewed outcome the rank statistic alone is the defensible choice |
| Fitted three-feature logistic regression | feature weights estimated from data | overfitted at n = 87; the equal-weight composite beat it on every internal and external metric |
| {AU10, AU17, AU04} signature | third feature from the parametric screen | under the Spearman-only screen AU05 replaces AU04: more stable (97% vs 81% reselection) and better discrimination |
| **{AU10, AU17, AU05} equal-weight FSS** | **current** | — |

Two consequences worth stating plainly:

- Adopting the equal-weight FSS raised the internal full-pipeline permutation p from 0.064
  (not significant) to **0.030** (significant). The composite is not merely simpler; it is better.
- AU04 is retained as `PEARSON_3AU` in `facial_signature.core` for the sensitivity comparison and is
  documented as historical. Tests enforce that it cannot become the marker.

### Packaging changes

Made during publication packaging. None changes a reported number; the reproduction table in
`docs/reproducibility.md` is the evidence.

**Structure**
- Library split into `src/facial_signature/`. The two substantial modules — the shared core and the
  feature-construction engine — were moved **verbatim**; the remaining modules are documented
  namespaces that re-export from the core rather than reimplementing anything.
- The single script that performed development, internal validation, external validation and the
  interval analyses was split into stages 03–06, with the computation factored into
  `facial_signature.pipeline`. Verified by reproducing every published value exactly.
- Two byte-identical copies of the interval-cutting and signature-rebuilding helpers were
  consolidated into `facial_signature.intervals`.
- Four single-line shim scripts were merged into `01_build_features.py` as subcommands.

**Correctness of the build**
- **Exactly one script now owns each output file.** Previously three scripts wrote the same Figure 2
  filenames and two wrote Figure S2, so results depended on undocumented run order and a
  later-running superseded script would silently revert a figure. The Figure S2 block was removed
  from the supplementary-figures script, and the Table S5A/S5B writes from the tables script.
- The superseded fitted-logistic permutation nulls, task-robustness table, and Figure 2 variants were
  archived rather than released.
- A dead read of a superseded results file was removed from the supplementary-document builder. It
  was verified to be unused, so no superseded value ever reached the document.

**Paths and configuration**
- All absolute paths removed. Restricted input locations resolve through `config/paths.yaml`; the
  font directory through `config/analysis_config.yaml`. No released file contains a local username.
- Missing restricted inputs now fail with an error naming the file and its schema, instead of
  producing an empty result.

**Naming**
- Version history removed from filenames: `figure2_new` → `figure_2_fss_validation`,
  `make_task_ci_fss.py` → `08_run_task_robustness.py`, `C_batch3_audit.py` →
  `09_run_heterogeneity.py`, `MANUSCRIPT_METHODS_CLEAN.md` → `methods.md`, and others. The full
  mapping is in the internal audit's rename map.
- `dual_stat_screen` renamed to `spearman_screen`, since the Pearson gate had been removed while the
  name still implied it. A deprecated alias is retained so archived scripts still run.

**Documentation and tests**
- Added the test suite, five documentation files, input schemas, synthetic example data, environment
  and packaging specifications, and git-safety configuration.
- The stale docstring on the core module — which still described the AU04 signature and the
  dual-statistic screen — was rewritten. This was the most misleading artefact in the codebase: the
  code was current and the documentation was two revisions behind.

### Known limitations at release

Recorded in full in `docs/reproducibility.md` §3:

- Figure 1 is an externally-authored schematic and is not reproducible from this repository.
- Four sensitivity/quality-control outputs predate the final signature and were not re-run. None is
  the source of a reported number; the calibration/operating-point file in particular must not be
  cited.
- Two values (Table S4C selection frequencies, Figure S1 flow counts) are hard-coded rather than read
  from generated files. Both are accurate as reported.
- Four implemented analyses (episodic-memory specificity, neural functional connectivity, secondary
  outcomes, an alternative composite) are not reported in the paper and are archived as exploratory
  rather than released.
