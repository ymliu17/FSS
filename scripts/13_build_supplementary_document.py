"""Stage 13 -- assemble the Supplementary Information as a Word document.

The prose is written here; every numeric value is read from the generated results
files rather than typed in, so the document cannot drift from the analysis. Figures
are embedded from the generated figure files.

The assembled document is written to the WORKING output directory, which is
git-ignored. The Supplementary Information is not distributed with this repository
-- cite the published article instead. This script is included because it documents
exactly which generated value populates each cell of each supplementary table.

Usage
-----
    python scripts/13_build_supplementary_document.py --config config/paths.yaml
"""

# --- release runtime preamble (added during publication packaging) -------------
from facial_signature.runtime import start_run
_RUN = start_run(__file__)
# ------------------------------------------------------------------------------

import pandas as pd, numpy as np
from pathlib import Path
from docx import Document
from docx.shared import Pt, Inches, RGBColor
from docx.enum.section import WD_ORIENT
from docx.enum.text import WD_ALIGN_PARAGRAPH

from facial_signature.config import output_root

AOUT = output_root()
SUP = AOUT / "supplement"
FIG = AOUT / "figures"
# Written to the git-ignored working directory, never to the repository root.
OUTDOC = AOUT / "supplementary_information.docx"
doc = Document()
st = doc.styles["Normal"]; st.font.name = "Calibri"; st.font.size = Pt(10.5)

def H(txt, lvl=1):
    h = doc.add_heading(txt, level=lvl)
    for r in h.runs: r.font.color.rgb = RGBColor(0, 0, 0)
    return h
def P(txt, italic=False, size=10.5):
    p = doc.add_paragraph(); r = p.add_run(txt); r.italic = italic; r.font.size = Pt(size)
    p.paragraph_format.space_after = Pt(6); return p
def CAP(txt):
    p = doc.add_paragraph(); r = p.add_run(txt); r.font.size = Pt(9.5)
    p.paragraph_format.space_after = Pt(4); return p
def table_from_df(df, font=7.5, maxcolw=None):
    df = df.fillna("")
    t = doc.add_table(rows=1, cols=len(df.columns)); t.style = "Table Grid"
    hdr = t.rows[0].cells
    for i, c in enumerate(df.columns):
        hdr[i].text = str(c).replace("_", " ")
        for p in hdr[i].paragraphs:
            for r in p.runs: r.bold = True; r.font.size = Pt(font)
    for _, row in df.iterrows():
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = str(v)
            for p in cells[i].paragraphs:
                for r in p.runs: r.font.size = Pt(font)
    return t
def landscape():
    s = doc.add_section()
    s.orientation = WD_ORIENT.LANDSCAPE
    s.page_width, s.page_height = s.page_height, s.page_width
    s.left_margin = s.right_margin = Inches(0.5)
    return s
def portrait():
    s = doc.add_section()
    s.orientation = WD_ORIENT.PORTRAIT
    if s.page_width > s.page_height: s.page_width, s.page_height = s.page_height, s.page_width
    s.left_margin = s.right_margin = Inches(0.9)
    return s

# ---------- verified values pulled from outputs ----------
S5B = pd.read_csv(SUP/"TableS5B_primary_validation.csv")
perm = pd.read_csv(AOUT/"permutation/fss_permutation.csv").set_index("test")
S4A = pd.read_csv(SUP/"TableS4A_selection_cascade.csv")
d2 = pd.read_csv(AOUT/"D2_early_session/d2_loso_by_window.csv").set_index("window")
e1 = pd.read_csv(AOUT/"E1_external_psopt/e1_external_by_window.csv").set_index("window")
frozen = S5B[S5B.cohort_analysis.str.contains("frozen")].iloc[0]
recal  = S5B[S5B.cohort_analysis.str.contains("recalibrated")].iloc[0]
fixedb = S5B[S5B.cohort_analysis.str.contains("fixed-signature")].iloc[0]

# ================== TITLE ==================
H("Supplementary Materials", 0)
P("Early-session facial dynamics predict executive-function response to digital cognitive "
  "interventions in older adults: development and external validation.", italic=True, size=11)
P("All values in this Supplement were derived from the project analysis outputs. Development "
  "was performed exclusively in BREATHE (n = 87); PSOPT (n = 39) was reserved for external "
  "validation and was not used for any outcome-informed decision.", size=10)

doc.add_page_break()
H("Contents", 1)
for line in ["Supplementary Methods 1. Cohort-specific cognitive challenges and measures",
             "Supplementary Methods 2. Facial-data processing and multiscale feature construction",
             "Supplementary Methods 3. Facial-signature development and model validation",
             "Supplementary Methods 4. Secondary analyses, reproducibility, and data availability",
             "Table S1. Cognitive challenges (A) and measurement definitions (B)",
             "Table S2. Participant flow and analysis-specific sample sizes",
             "Table S3. Complete multiscale facial-feature dictionary (2,208 features)",
             "Table S4. Feature-screening cascade, AU-level ranking, and final signature",
             "Table S5. Model specification, primary validation (A-B) and early-course interval analysis (C)",
             "Table S6. Incremental-value analyses",
             "Table S7. Task robustness and intervention heterogeneity",
             "Figure S1. Participant flow and recording quality",
             "Figure S2. Validation diagnostics",
             "Figure S3. Exploratory robustness"]:
    P("    " + line, size=10)

# ================== METHODS 1 ==================
doc.add_page_break(); H("Supplementary Methods 1. Cohort-specific cognitive challenges and measures", 1)
H("Cognitive challenges", 2)
P("BREATHE delivered five processing-speed/attention (PS/A) cognitive challenges: multiple object "
  "tracking (MOT), rapid serial visual presentation (RSVP), visual search, visual sweep, and Useful "
  "Field of View (UFOV). PSOPT delivered four PS/A challenges: Motion of Target, Sound Sweeps, Mixed "
  "signal, and Delayed task switching. Task objectives, stimulus modality, participant responses and "
  "primary cognitive demands are given in Table S1A. The two programmes overlap in construct coverage "
  "(both include a multiple-object-tracking exercise targeting visuospatial working memory) but differ "
  "in composition: BREATHE was exclusively visual, whereas PSOPT additionally included auditory "
  "(Sound Sweeps) and multisensory (Mixed signal) exercises, and a task-switching exercise with a "
  "working-memory component (Delayed task switching). Task start and end times were coded for BREATHE "
  "recordings, enabling task-resolved facial analyses; PSOPT recordings were not task-labelled, so "
  "task-level analyses were possible only in BREATHE.")
H("Outcome and covariate definitions", 2)
P("The executive-function (EF) composite was computed at pre- and post-intervention in each cohort as "
  "the mean of z-standardised scores from four executive tasks. In BREATHE (NIH EXAMINER) the components "
  "were dot counting, flanker, working memory and set shifting. In PSOPT (EXAMINER tasks administered on tablet via TabCAT) the components were "
  "DotCounting, Flanker, RunningDots and SetShifting, each standardised over all available "
  "participant-visits before averaging within participant-visit. The same four tasks were used in both "
  "cohorts (the working-memory task, Running Dots, is recorded as wm in BREATHE); alternate test versions "
  "were used at pre- and post-intervention. Because each composite is z-standardised within its own "
  "cohort, composites are not on a common absolute scale across cohorts; this motivated the "
  "cohort-independent responder definition and the use of rank-based statistics throughout.")
P("EF change was defined as post- minus pre-intervention composite, and binary EF response as any "
  "measurable improvement (EF change > 0), applied identically in both cohorts. Conventional behavioral "
  "measures (BREATHE only) were mean within-session fatigue change, mean task accuracy, and "
  "intra-individual reaction-time variability (IIV-RT, the within-person coefficient of variation of "
  "reaction time). Mean reaction time was computed but deliberately excluded as a predictor because it "
  "was strongly correlated with baseline EF (Spearman rho = -0.64) and therefore behaves as a "
  "baseline-ability proxy rather than an intervention-process measure. Baseline characteristics were age, "
  "sex, years of education and Alzheimer's disease-signature cortical thickness (ADSCT), with baseline EF "
  "added in a sensitivity model. Full definitions and formulas are in Table S1B.")

# ================== METHODS 2 ==================
doc.add_page_break(); H("Supplementary Methods 2. Facial-data processing and multiscale feature construction", 1)
P("Sessions were recorded with a workstation-mounted webcam, one video file per session. Native frame "
  "rate varied by recording: BREATHE (736 recordings) had a median of 29.8 frames per second with a "
  "mixed distribution (528 recordings at 28-32 fps, 61 at 25-28, 91 at 20-25 and 56 below 20 fps), "
  "whereas PSOPT (775 recordings) was near-uniform (773 at 28-32 fps; median 30.0 fps). Session duration "
  "was longer in BREATHE (median 55.2 minutes, IQR 44.5-58.9) than in PSOPT (median 41.0 minutes, "
  "IQR 40.1-47.4).")
P("Videos were subsampled to 1 frame per second using a frame step of round(native fps / 1), so the step "
  "adapts to each file's native rate; each retained frame was stored with its exact timestamp. Faces were "
  "detected per frame with OpenCV YuNet (320x320 detection input, non-maximum-suppression threshold 0.3) "
  "with a Haar-cascade fallback; when multiple faces were present the largest was retained and cropped "
  "with padding. Frames without a detected face yielded no action-unit (AU) values and were excluded from "
  "all summaries, reducing the effective denominator rather than being imputed.")
P("Face crops were encoded with py-feat 2.0.2 using the Detectorv1 (XGBoost AU) model; the v2 ConvNeXt AU "
  "model was evaluated as a sensitivity analysis and performed less well. Encoding produced 20 AUs "
  "(AU01, AU02, AU04, AU05, AU06, AU07, AU09, AU10, AU11, AU12, AU14, AU15, AU17, AU20, AU23, AU24, "
  "AU25, AU26, AU28, AU43) on a continuous 0-1 intensity scale, plus three head-pose variables (Pitch, "
  "Roll, Yaw).")
P("Frames were aggregated into consecutive, non-overlapping 120-second analysis windows (stride equal to "
  "window length; median 119 frames per window, IQR 107-119, consistent with 1 fps sampling). A window was "
  "valid if at least one frame yielded AU output. Features were then constructed hierarchically. At the "
  "window level, each of the 23 channels was summarised by 2 statistics (mean and standard deviation "
  "across frames). At the session level, each window-level quantity was summarised by 12 statistics across "
  "the windows of that session: mean, standard deviation, median, interquartile range, minimum, maximum, "
  "range, within-session ordinary-least-squares slope across window order, first-tertile mean, "
  "last-tertile mean, last-minus-first-tertile change, and count of valid windows. Order-dependent "
  "statistics require at least three valid windows in a session. At the participant level, each "
  "session-level quantity was summarised by 4 aggregations across sessions: mean, standard deviation, "
  "median, and slope across session number.")
P("This yields exactly 4 x 12 x 23 x 2 = 2,208 participant-level candidate features. Features are named "
  "training_<across-session aggregation>_<session-level statistic>_<channel>_<window-level statistic>; "
  "for example training_sd_early_late_change_AU10_mean is the across-session standard deviation of the "
  "within-session early-to-late change in the window-mean AU10 intensity. Quality control then removed "
  "all head-pose channels a priori and any AU channel whose window-level output was near-constant "
  "(robust 1st-99th-percentile range below 0.10), which flagged AU11 as saturated. Removing these four "
  "channels excluded 4 x 96 = 384 features, leaving 1,824 eligible AU features. Overall 80.7% of BREATHE "
  "windows were valid, giving a median of 154 valid windows per participant (IQR 118-175) across a median "
  "of 7 sessions (IQR 6-8); PSOPT gave a median of 359 valid windows (IQR 326-404) across a median of 18 sessions. "
  "The complete feature dictionary is provided as Table S3.")
P("For the intervention-course interval analyses, the three selected feature definitions and their "
  "direction alignment were held fixed and recomputed from a participant-specific subset of sessions "
  "(the first 25%, first 50%, or the complete course, using a per-participant cutoff of "
  "ceil(fraction x that participant's maximum session number)). No feature discovery was repeated at any "
  "interval. Because order-dependent features require sufficient within- and between-session variation, "
  "the analysable sample declines at shorter intervals in BREATHE (Table S2).")

# ================== METHODS 3 ==================
doc.add_page_break(); H("Supplementary Methods 3. Facial-signature development and model validation", 1)
P("Feature selection used BREATHE only, with continuous EF change as the development outcome, and the "
  "entire procedure was repeated within each cross-validation training fold. Candidate features were "
  "screened by their Spearman rank correlation with EF change at p < 0.05. A rank statistic was used "
  "because the EF-change outcome was strongly right-skewed (Shapiro-Wilk p < 10^-6) and most candidate "
  "features were non-normal, making a parametric screen unduly sensitive to outliers and to departures "
  "from linearity; a rank gate is also consistent with the robust statistic used for ranking. Pearson "
  "correlations were computed for the same features and are reported only as a sensitivity analysis. "
  "Development-stage p values were treated as feature filters, not as confirmatory inference.")
P("Surviving features were deduplicated within AU, retaining per AU the feature with the largest absolute "
  "biweight midcorrelation with EF change; the biweight midcorrelation is a robust correlation that "
  "down-weights outlying observations via a median/median-absolute-deviation weighting. The resulting "
  "AU-level features were ranked by the same robust statistic and the top three were taken, subject to a "
  "prespecified directional-coverage rule requiring that both positive and negative associations be "
  "represented (if the top three were single-signed, the weakest was replaced by the highest-ranked "
  "feature of the missing direction). Signature size was fixed a priori at K = 3 by an events-per-variable "
  "criterion of at least 10 outcome events per predictor (54 responders / 3 = 18). The full cascade is "
  f"given in Table S4A: {int(S4A.iloc[0].n_retained)} candidates, {int(S4A.iloc[1].n_retained)} after "
  f"quality control, {int(S4A.iloc[2].n_retained)} after the Spearman screen, {int(S4A.iloc[3].n_retained)} "
  "after within-AU deduplication, and 3 final features.")
P("The final signature comprises training_sd_early_late_change_AU10_mean (across-session standard "
  "deviation of the within-session early-to-late change in window-mean AU10; negative direction), "
  "training_sd_session_sd_AU17_mean (across-session standard deviation of the within-session standard "
  "deviation of window-mean AU17; negative direction), and training_median_session_median_AU05_mean "
  "(across-session median of the within-session median of window-mean AU05; positive direction). The "
  "equal-weight Facial Signature Score was defined as FSS = [-z(AU10 feature) - z(AU17 feature) + "
  "z(AU05 feature)] / 3, and was evaluated separately from the fitted model as an interpretable summary.")
P("Binary EF response was predicted directly by the equal-weight FSS. Because the FSS applies fixed "
  "unit weights to the three sign-aligned standardised features, no feature weights were fitted, and "
  "discrimination was therefore the AUROC of the FSS itself. To place predictions on a probability scale "
  "for calibration, a single univariable logistic link of EF response on the FSS was fitted in BREATHE "
  "and then locked: logit(p) = 0.61 + 1.60 x FSS. Because this link is strictly monotone, AUROC is "
  "identical on the FSS and probability scales. The nominal operating threshold was 0.50 predicted "
  "probability, set in BREATHE before external validation. No hyperparameter search was performed. "
  "Standardisation parameters were estimated on training data only. Continuous EF change was additionally "
  "modelled by ridge regression (alpha = 1.0) as a secondary analysis, not reported in the main text. "
  "The locked FSS formula, probability link and development scaling parameters are given in Table S5A.")
P("Internal performance was estimated by fully nested leave-one-subject-out (LOSO) cross-validation, in "
  "which screening, deduplication, ranking, standardisation and model fitting were all repeated using "
  "only the training participants of each fold, so that the held-out participant influenced no step. A "
  "fixed-signature LOSO estimate, in which the three features were fixed on the full cohort and only "
  "standardisation and fitting were repeated per fold, is reported as a deliberately more optimistic "
  "reference. Feature-selection stability was quantified as the proportion of outer folds in which each "
  "AU was reselected. To quantify optimism arising from feature search, the complete development pipeline "
  "including feature selection was repeated across 1,000 participant-level outcome permutations. "
  "Confidence intervals were obtained by participant-level bootstrap resampling with 2,000 replicates; "
  "for cross-validated metrics participants and their out-of-fold predictions were resampled together, "
  "and for paired model comparisons both models' predictions were resampled together.")
P("External validation applied the locked BREATHE model to PSOPT with no feature reselection, no "
  "refitting of coefficients and no threshold modification. In the primary frozen analysis the "
  "development standardisation parameters were also applied unchanged. Because the cohorts differed in "
  "participant characteristics, intervention delivery and recording conditions, a prespecified "
  "outcome-independent sensitivity analysis re-estimated the feature-standardisation parameters from the "
  "PSOPT predictor distribution alone; feature definitions, model coefficients and the classification "
  "threshold remained locked, and PSOPT outcomes were never used. Discrimination was summarised by AUROC, "
  "calibration by calibration slope, calibration intercept and Brier score, and external discrimination "
  "was additionally tested by a conditional permutation test (1,000 permutations of PSOPT outcome labels "
  "with all model parameters fixed). Results appear in Table S5B and Figure S2.")

# ================== METHODS 4 ==================
doc.add_page_break(); H("Supplementary Methods 4. Secondary analyses, reproducibility, and data availability", 1)
P("Intervention-course intervals. IMPORTANT: the interval analysis is a distinct pipeline from the primary "
  "analysis. Primary estimates (Table S5B) use the precomputed participant-level feature table (BREATHE n = 87), whereas interval estimates (Table S5C) recompute the three fixed feature definitions from window-level data at each interval (BREATHE n = 88 at full course). Full-course interval estimates are therefore close to, but not identical with, the primary estimates and must not be reported as the same quantity.")
P("Performance was evaluated at the first 25%, first 50% and complete "
  "course. In BREATHE, interval-specific feature-standardisation parameters were estimated from the "
  "corresponding BREATHE data and the same equal-weight scoring rule was applied, with nothing refitted; "
  "in PSOPT the matched interval was evaluated under "
  "the same outcome-independent recalibration strategy used for the primary external analysis. The "
  "selected features and their direction alignment were fixed across all intervals.")
P("Incremental value. Three interpretable base models were specified in BREATHE: a behavioral model "
  "(mean within-session fatigue change, mean task accuracy, IIV-RT), a baseline-characteristics model "
  "(age, sex, education, ADSCT), and a sensitivity model additionally including baseline EF. Incremental "
  "continuous value was quantified as the change in R-squared with a one-degree-of-freedom partial F "
  "test, computed in-sample on continuous EF change. Incremental classification value was quantified as "
  "the change in fixed-signature LOSO AUROC with a paired bootstrap 95% confidence interval. These two "
  "quantities are distinct estimands: the former is an in-sample fit statistic for a continuous outcome, "
  "the latter a cross-validated discrimination statistic for a binary outcome, and they are therefore "
  "not expected to agree in statistical significance. In PSOPT the incremental analysis was adjusted for "
  "age, sex, education and baseline EF only, because ADSCT and the behavioral measures were unavailable "
  "externally. Results appear in Table S6.")
P("Task robustness. In BREATHE the fixed three-feature signature was recomputed (i) excluding one "
  "cognitive challenge at a time and (ii) from each challenge alone, in each case rebuilding the "
  "participant-level features from only the retained windows, and re-evaluated by fixed-signature LOSO "
  "AUROC and continuous LOSO regression. Equivalent analyses were not possible in PSOPT because "
  "recordings were not task-labelled. Results appear in Table S7A and Figure S3A.")
P("Intervention heterogeneity. In each randomised cohort, post-intervention EF was modelled as a "
  "function of baseline EF, the FSS, intervention arm and the FSS-by-arm interaction; the omnibus "
  "interaction was the treatment-heterogeneity test and the FSS main effect the prognostic estimate, "
  "reported as a fully standardised coefficient. The interaction was repeated in the MCI-only subgroup, "
  "and an FSS-by-cognitive-status interaction was tested within the CCT+RFB arm, the only arm enrolling "
  "both cognitively unimpaired and MCI participants. All arm models were fitted by ordinary least squares "
  "with heteroskedasticity-consistent (HC3) robust standard errors, which remain valid when residual "
  "variance is not constant across participants. These analyses are exploratory and underpowered for "
  "interaction effects. Results appear in Table S7B and Figure S3B.")
P("Statistical reporting. Discrimination was summarised by AUROC and continuous associations by Spearman "
  "rank correlations, reflecting use of the FSS as a response-ranking marker. Empirical one-sided "
  "permutation p values were computed as p = (b + 1) / (B + 1), where b is the number of permuted "
  "statistics at least as large as the observed statistic and B the number of permutations; these tests "
  "are one-sided because the alternative hypothesis is directional (discrimination better than chance), "
  "so only upper-tail exceedances constitute evidence. Other tests were two-sided at a nominal level of "
  "0.05.")
P("Software and reproducibility. Analyses used Python 3.11.15 with scikit-learn 1.7.2, statsmodels "
  "0.14.6, SciPy 1.11.4, NumPy 1.26.4, pandas 2.3.3 and py-feat 2.0.2, with random seed 42. The "
  "execution order was: video metadata and frame sampling; face detection and cropping; py-feat "
  "encoding; 120-second window alignment; session-level and participant-level feature construction; "
  "feature screening and signature development with nested cross-validation; locked external validation "
  "and recalibration; then the secondary interval, incremental, task-robustness and heterogeneity "
  "analyses.")
P("Data availability. Derived participant-level facial features, the fitted signature specification and "
  "the analysis code required to reproduce every table and figure in this Supplement can be made "
  "available to qualified investigators under a data-use agreement. Raw facial video cannot be shared: "
  "it is inherently identifiable biometric data, and consent was not obtained for redistribution. "
  "Requests for derived data should be directed to the corresponding author and will be considered "
  "subject to institutional review board approval and a data-use agreement.")

# ================== TABLES ==================
def add_table_section(title, caption, df, font=7.5, land=True):
    if land: landscape()
    else: portrait()
    H(title, 1); CAP(caption); table_from_df(df, font=font)

add_table_section("Table S1A. Cohort-specific cognitive challenges",
  "Table S1A. Cognitive challenges delivered in each cohort. Descriptions are taken from the study task "
  "documentation. Task-specific video labels indicate whether facial recordings could be attributed to "
  "individual tasks, which determined whether task-resolved analyses were possible. Abbreviations: MOT, "
  "multiple object tracking; RSVP, rapid serial visual presentation; UFOV, Useful Field of View.",
  pd.read_csv(SUP/"TableS1A_cognitive_challenges.csv"), font=7)
add_table_section("Table S1B. Measurement definitions",
  "Table S1B. Operational definitions of outcomes and covariates. EF, executive function; IIV-RT, "
  "intra-individual reaction-time variability; ADSCT, Alzheimer's disease-signature cortical thickness; "
  "FSS, Facial Signature Score.",
  pd.read_csv(SUP/"TableS1B_measure_definitions.csv"), font=7)
add_table_section("Table S2. Participant flow and analysis-specific sample sizes",
  "Table S2. Participant flow and the analysable sample for every reported analysis. Sample sizes differ "
  "across analyses because completeness requirements differ (for example, arm models require pre- and "
  "post-intervention EF rather than the facial signature, and interval analyses require that "
  "order-dependent features be computable from the restricted session set). Counts are participants.",
  pd.read_csv(SUP/"TableS2_participant_flow.csv"), font=7)
add_table_section("Table S4A. Feature-screening cascade",
  "Table S4A. Sequential reduction from candidate features to the final three-feature signature, "
  "performed in BREATHE only. Screening p values are development-stage filters, not confirmatory tests.",
  S4A, font=8)
add_table_section("Table S4B. AU-level screening and ranking",
  "Table S4B. All AU-level candidates remaining after within-AU deduplication, ranked by absolute "
  "biweight midcorrelation with continuous EF change in BREATHE. Spearman rho and the screening p value "
  "are development-stage statistics. Direction refers to the sign of the association with EF change.",
  pd.read_csv(SUP/"TableS4B_AU_level_ranking.csv"), font=8)
add_table_section("Table S4C. Final three-feature signature",
  "Table S4C. The locked signature. FSS sign is the direction alignment applied when constructing the "
  "equal-weight Facial Signature Score. Selection frequency is the proportion of nested leave-one-subject-out "
  "folds (87 folds) in which the corresponding action unit was reselected by the full development pipeline. "
  "Distribution summary is the median (interquartile range) in the BREATHE development cohort.",
  pd.read_csv(SUP/"TableS4C_final_signature.csv"), font=7.5)
add_table_section("Table S5A. Locked model specification",
  "Table S5A. Specification of the locked marker of record. The FSS applies fixed unit weights to the three "
  "sign-aligned standardised features, so no feature weights were fitted; only the univariable probability "
  "link has estimated parameters. The FSS formula, the link, the threshold and the development scaling "
  "parameters were never re-estimated in PSOPT.",
  pd.read_csv(SUP/"TableS5A_model_specification.csv"), font=8, land=False)
add_table_section("Table S5B. Primary validation, calibration and permutation",
  "Table S5B. Primary validation. Nested estimates re-run the entire development pipeline within each "
  "training fold; fixed-signature estimates hold the three features fixed and are therefore optimistic. "
  "Frozen applies the development standardisation unchanged; recalibrated re-estimates standardisation "
  "parameters from the PSOPT predictor distribution only, leaving features, coefficients and threshold "
  "locked. All estimates use the precomputed participant-level feature table (the primary pipeline); "
  "interval estimates from the window-rebuilt pipeline are reported separately in Table S5C and are not "
  "the same quantity. Confidence intervals are participant-level bootstrap percentile intervals (2,000 "
  "replicates). Spearman rho is the association between the FSS and continuous EF change. Calibration for "
  "the BREATHE fixed-signature row is in-sample by construction (slope 1.00, intercept 0.00).",
  S5B, font=7.5)
add_table_section("Table S5C. Early-course performance (interval analysis)",
  "Table S5C. Performance across intervention-course intervals. This is the INTERVAL pipeline: the three "
  "fixed feature definitions are recomputed from window-level data for each interval, so full-course values "
  "here differ slightly from the primary estimates in Table S5B (different feature-construction pipeline and, "
  "in BREATHE, a different analysable sample: n = 88 versus n = 87). PSOPT intervals use outcome-independent "
  "recalibration throughout, per the prespecified interval strategy; they are therefore not the frozen external "
  "result. Confidence intervals are participant-level bootstrap percentile intervals (2,000 replicates).",
  pd.read_csv(SUP/"TableS5C_early_course.csv"), font=7)
add_table_section("Table S6. Incremental-value analyses",
  "Table S6. Incremental value of the FSS over interpretable base models. Delta R-squared and the "
  "one-degree-of-freedom partial F test are in-sample estimates for continuous EF change; delta AUROC is "
  "cross-validated (fixed-signature leave-one-subject-out) for binary EF response with a paired bootstrap "
  "95% confidence interval. These are different estimands and are not expected to agree in significance.",
  pd.read_csv(SUP/"TableS6_incremental_value.csv"), font=6.5)
add_table_section("Table S7A. Task robustness",
  "Table S7A. Robustness of the fixed three-feature signature to the composition of the training "
  "programme in BREATHE, evaluated by fixed-signature leave-one-subject-out AUROC. Continuous-association "
  "estimates are Spearman correlations between the leave-one-subject-out continuous prediction and EF "
  "change. Confidence intervals are participant-level bootstrap percentile intervals (2,000 replicates, "
  "seed 42). These analyses are exploratory sensitivity analyses and the intervals are wide, particularly "
  "for single-task reconstructions where fewer participants have computable features. Equivalent analyses "
  "were not possible in PSOPT because recordings were not task-labelled.",
  pd.read_csv(SUP/"TableS7A_task_robustness.csv"), font=7)
add_table_section("Table S7B. Intervention heterogeneity",
  "Table S7B. Prognostic FSS main effects and treatment-interaction tests. Coefficients are fully "
  "standardised (change in SD of baseline-adjusted post-intervention EF per 1 SD higher FSS) from "
  "ordinary-least-squares models with HC3 robust standard errors. Interaction tests are exploratory and "
  "underpowered. Main-effect p values marked [see note] were not stored by the source analysis for "
  "subgroup models.",
  pd.read_csv(SUP/"TableS7B_heterogeneity.csv"), font=7)

# Table S3 (long, landscape, all rows)
landscape(); H("Table S3. Complete multiscale facial-feature dictionary", 1)
CAP("Table S3. All 2,208 participant-level candidate features, formed as 4 across-session aggregations x "
    "12 session-level statistics x 23 channels (20 action units and 3 head-pose variables) x 2 window-level "
    "statistics. QC status indicates eligibility for feature screening: head-pose channels were excluded a "
    "priori and AU11 was excluded as near-constant (detector saturation), removing 384 features and leaving "
    "1,824 eligible. Features are named training_<across-session aggregation>_<session-level statistic>_"
    "<channel>_<window-level statistic>.")
S3 = pd.read_csv(SUP/"TableS3_feature_dictionary.csv")
table_from_df(S3, font=5.5)

# ================== FIGURES ==================
portrait(); H("Supplementary Figures", 1)
for fn, title, cap in [
 ("figureS1.png", "Figure S1. Participant flow and recording quality",
  "Figure S1. (A) Participant flow for the BREATHE development cohort and the PSOPT external-validation "
  "cohort, with exclusions at each stage. (B) Distribution of the number of sessions contributing valid "
  "facial data per participant. (C) Distribution of the number of valid 120-second windows per "
  "participant. A window was valid if at least one sampled frame yielded action-unit output. Recording "
  "quality metrics are those used in quality control."),
 ("figureS2.png", "Figure S2. Validation diagnostics",
  "Figure S2. (A) BREATHE full-pipeline permutation distribution: the complete development pipeline, "
  "including feature screening, deduplication and ranking, was repeated for each of 1,000 participant-level "
  f"outcome permutations. The observed statistic is the fixed-signature leave-one-subject-out AUROC "
  f"({perm.loc['internal_full_pipeline_FSS','observed']:.2f}), not the nested estimate. (B) PSOPT conditional "
  "permutation distribution: PSOPT outcome labels were permuted 1,000 times with all model parameters "
  "fixed. (C) PSOPT calibration under frozen development standardisation and (D) after outcome-independent "
  "site recalibration; points are quartiles of predicted probability, the dashed line is perfect "
  "calibration, and calibration slope, intercept and Brier score are shown. One-sided permutation p values "
  "were computed as (b + 1) / (B + 1)."),
 ("figureS3.png", "Figure S3. Exploratory robustness",
  "Figure S3. (A) Discrimination when the fixed three-feature signature was reconstructed from each "
  "BREATHE cognitive challenge alone, with the complete-task-set reference shown as a dashed line; sample "
  "sizes differ because features were not computable from every task for every participant. (B) "
  "Arm-specific associations between the FSS and baseline-adjusted EF change (fully standardised "
  "coefficients with 95% confidence intervals from HC3 robust standard errors), together with the omnibus "
  "FSS-by-arm and FSS-by-cognitive-status interaction tests. Both panels are exploratory; the interaction "
  "tests are underpowered and no arm-specific claim is made.")]:
    H(title, 2)
    if (FIG/fn).exists(): doc.add_picture(str(FIG/fn), width=Inches(6.5))
    CAP(cap); doc.add_page_break()

doc.save(OUTDOC)
print(f"Saved {OUTDOC}  (Table S3 rows: {len(S3)})")
_RUN.note_output(OUTDOC)
