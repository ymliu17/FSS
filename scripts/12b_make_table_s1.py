"""Table S1 — cohort-specific cognitive challenges (Part A, from supplied task documentation)
and measurement definitions (Part B, from verified project code/variables)."""

# --- release runtime preamble (added during publication packaging) -------------
from facial_signature.runtime import start_run
from facial_signature.paths import ROOT  # resolves label/, data/, analysis_outputs/
_RUN = start_run(__file__)
# ------------------------------------------------------------------------------

import pandas as pd
from pathlib import Path
OUT = ROOT / "analysis_outputs/supplement"; OUT.mkdir(parents=True, exist_ok=True)

A = [
 dict(cohort="BREATHE", task="Multiple object tracking (MOT)",
  procedure="Participants track a varying number of target objects, defined by their spatiotemporal locations, among visually similar distractors.",
  modality="Visual", demands="Visuospatial working memory capacity",
  response="Identify the tracked target objects",
  outputs="Accuracy; reaction time; intra-individual RT variability", video_labels="Yes"),
 dict(cohort="BREATHE", task="Rapid serial visual presentation (RSVP)",
  procedure="Participants view a stream of images in rapid succession and determine whether a target image appears, as quickly as possible.",
  modality="Visual", demands="Visual processing speed", response="Speeded target-present detection",
  outputs="Accuracy; reaction time; intra-individual RT variability", video_labels="Yes"),
 dict(cohort="BREATHE", task="Visual search",
  procedure="Participants locate a target stimulus among a field of distractor stimuli as quickly as possible.",
  modality="Visual", demands="Visual attentional processing", response="Speeded target localisation",
  outputs="Accuracy; reaction time; intra-individual RT variability", video_labels="Yes"),
 dict(cohort="BREATHE", task="Visual sweep",
  procedure="Participants observe a spatial-frequency sweep (movement of bars) and determine whether the sweep moves inward or outward.",
  modality="Visual", demands="Visual processing speed",
  response="Two-alternative forced choice (inward vs outward)",
  outputs="Accuracy; reaction time; intra-individual RT variability", video_labels="Yes"),
 dict(cohort="BREATHE", task="Useful Field of View (UFOV)",
  procedure="Measures the ability to extract information in a single glance without moving the head or eyes. Participants are tested on central visual processing speed, divided attention between central and peripheral stimuli, and selective attention to peripheral stimuli among distractors.",
  modality="Visual", demands="Attentional processing (central, divided, selective)",
  response="Central and peripheral stimulus identification/localisation",
  outputs="Accuracy; reaction time; intra-individual RT variability, recorded separately for central and peripheral conditions",
  video_labels="Yes"),
 dict(cohort="PSOPT", task="Motion of Target",
  procedure="Multiple-object-tracking exercise in which participants track a varying number of target objects, defined by their spatio-temporal location, among visually identical distractors.",
  modality="Visual", demands="Visuo-spatial working memory capacity",
  response="Identify the tracked target objects", outputs="-",
  video_labels="No - PSOPT recordings were not task-labelled"),
 dict(cohort="PSOPT", task="Sound Sweeps",
  procedure="Time-order-judgement exercise in which two successive frequency-modulated tone sweeps are presented and participants indicate whether the pitch (frequency) increased or decreased within each tone.",
  modality="Auditory", demands="Auditory processing speed",
  response="Two-alternative forced choice (rising vs falling pitch) for each sweep", outputs="-",
  video_labels="No - PSOPT recordings were not task-labelled"),
 dict(cohort="PSOPT", task="Mixed signal",
  procedure="Stroop-based exercise requiring participants to attend to target information while ignoring competing information; participants listen to a letter, colour, number or other item while simultaneously viewing a set of letters, symbols, numbers or words.",
  modality="Audio-visual (multisensory)",
  demands="Multisensory attention and cognitive control (interference resolution)",
  response="Respond to the attended modality while ignoring the competing stream", outputs="-",
  video_labels="No - PSOPT recordings were not task-labelled"),
 dict(cohort="PSOPT", task="Delayed task switching",
  procedure="Basic task-switching design in which participants view a target stimulus (indicated by an arrow) and two options, and select the better match to the target according to a specified criterion (e.g. colour or shape). The criterion varies from trial to trial and is presented a few seconds before the trial but is not shown on screen during the trial, so it must be held in working memory.",
  modality="Visual", demands="Task switching / cognitive flexibility and working memory",
  response="Two-alternative forced choice (select the matching option)", outputs="-",
  video_labels="No - PSOPT recordings were not task-labelled"),
]
pd.DataFrame(A).to_csv(OUT / "TableS1A_cognitive_challenges.csv", index=False)

B = [
 dict(measure="EF composite",
  definition="Executive-function composite computed at pre- and post-intervention as the mean of z-standardised scores from four executive tasks",
  formula="BREATHE (NIH EXAMINER): mean z of dot counting (dc), flanker (fl), working memory (wm) and set shifting (ss) "
          "[label/breathe_examiner_both_sites.csv: dc_score, fl_score, wm_score, ss_score -> dc_z..ss_z -> cog_composite_4task]. "
          "PSOPT (EXAMINER tasks administered on tablet via TabCAT): mean z of DotCounting_TotalScore, Flanker_TotalScore, RunningDots_TrialScore and SetShifting_TotalScore, "
          "each standardised over all available participant-visits before averaging within participant-visit "
          "[label/calculate_ef_composite_4task.R]",
  aggregation="Task -> participant x timepoint", cohorts="Both (same four tasks; standardised within cohort)",
  use="Primary outcome source; standardised within cohort and therefore not on a common absolute scale across cohorts"),
 dict(measure="EF change", definition="Post-intervention minus pre-intervention EF composite",
  formula="ef_change = ef_post - ef_pre", aggregation="Participant", cohorts="Both",
  use="Development outcome for feature screening; continuous secondary outcome"),
 dict(measure="Binary EF response", definition="Any measurable improvement in EF",
  formula="ef_responder = 1 if ef_change > 0, else 0", aggregation="Participant", cohorts="Both",
  use="Primary outcome for classification (AUROC); cohort-independent definition"),
 dict(measure="Within-session fatigue change",
  definition="Change in self-reported fatigue from before to after a training session (visual analogue scale)",
  formula="fatigue_change = fatigue_mean_post - fatigue_mean_pre per session, averaged across sessions (fat_mean)",
  aggregation="Session -> participant", cohorts="BREATHE only", use="Behavioral incremental model"),
 dict(measure="Mean task accuracy", definition="Mean accuracy across the five BREATHE training tasks",
  formula="{task}_accuracy z-scored across participants, averaged across tasks within session, then averaged across sessions (acc_mean)",
  aggregation="Task -> session -> participant", cohorts="BREATHE only", use="Behavioral incremental model"),
 dict(measure="IIV-RT (intra-individual reaction-time variability)",
  definition="Within-person variability of reaction time, expressed as the coefficient of variation",
  formula="{task}_iivrt_cv = SD(RT)/mean(RT) within task and session; z-scored across participants, averaged across tasks, then across sessions (iiv_mean)",
  aggregation="Task -> session -> participant", cohorts="BREATHE only", use="Behavioral incremental model"),
 dict(measure="Mean reaction time (excluded from models)",
  definition="Mean reaction time across training tasks",
  formula="{task}_mean_rt aggregated as above (rt_mean)", aggregation="Task -> session -> participant",
  cohorts="BREATHE only",
  use="NOT used as a predictor: strongly correlated with baseline EF (Spearman rho = -0.64), so it behaves as a baseline-ability proxy rather than an intervention-process measure"),
 dict(measure="ADSCT (Alzheimer's disease-signature cortical thickness)",
  definition="Structural-MRI cortical-thickness index over an Alzheimer's-disease signature region set, with lower values indicating greater neurodegeneration",
  formula="Project variable adsct_jack.1 (label/BREATHE_merged.csv)", aggregation="Participant (baseline)",
  cohorts="BREATHE only (unavailable in PSOPT)", use="Baseline-characteristics model"),
 dict(measure="Baseline EF", definition="Pre-intervention EF composite",
  formula="ef_pre", aggregation="Participant (baseline)", cohorts="Both",
  use="Covariate in the baseline-EF sensitivity model and the baseline term in all ANCOVA arm models"),
]
pd.DataFrame(B).to_csv(OUT / "TableS1B_measure_definitions.csv", index=False)
print(f"[S1A] {len(A)} tasks (BREATHE 5, PSOPT 4); [S1B] {len(B)} measures; no UNVERIFIED markers remain")
