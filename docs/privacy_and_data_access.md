# Privacy and data access

## Summary

**No participant-level data are distributed with this repository.** The BREATHE and PSOPT data are
identifiable human-subjects data collected under IRB approval and participant consent that does not
permit public release.

This repository contains code, configuration, documentation, and **aggregate** results only.

## What is excluded, and why

| Excluded | Volume | Why |
|---|---|---|
| Raw session videos (BREATHE, PSOPT, FACE) | ~7.0 TB | directly identifiable biometric media |
| Extracted frames, face crops, per-frame action units | ~1.7 TB | facial images are identifiable |
| Raw ECG | ~61 GB | participant-level physiological data |
| Outcome, cognitive, demographic and neuroimaging label files | — | participant-level clinical data |
| Participant-level derived tables | — | keyed by study ID; see below |

The following *look* aggregate but carry one row per participant or per window, and are therefore
withheld even though the code that produces them is released:

- the participant-level master table (demographics, cognitive status, arm, baseline/follow-up EF)
- the study-ID-to-treatment-group crosswalk
- the window-level dataset, the session-level feature table, and the 2,208-feature participant matrix

## What is included

- All analysis code, including the code that builds the excluded tables
- Aggregate metrics, figures and tables supporting every reported result (`results/`)
- Schemas for every required restricted input (`data/schemas/`)
- Clearly-labelled synthetic example data (`data/example/`)

Verified absent from this repository: facial images or video; participant identifiers; names, dates
of birth, medical record numbers, addresses; email addresses other than the corresponding author's;
credentials, API keys or `.env` files; IP addresses or institutional server paths; absolute local
paths; local usernames.

`tests/test_expected_outputs.py` re-checks all of the above on every test run, so a future commit
cannot quietly reintroduce them.

## Synthetic example data

`data/example/` contains synthetic files matching each schema, generated from independent random
draws with seed 42. Every row carries a `SYNTHETIC_EXAMPLE_DATA_NOT_STUDY_DATA` marker column.

They exercise the code paths. They bear **no statistical relationship** to the study data and
**cannot** reproduce the published results. Do not analyse them as if they were study data, and do
not cite any number obtained from them.

## Requesting access

De-identified derived data may be available to qualified researchers under a data-use agreement,
subject to IRB approval and the constraints of the original consent. Facial recordings will not be
shared under any circumstances.

1. Contact the corresponding author (`yl2025@stanford.edu`) with a research question and analysis plan.
2. Obtain IRB approval or a determination of exemption at your institution.
3. Execute a data-use agreement with Stanford University.

## For authorised users

```bash
cp config/paths.example.yaml config/paths.yaml
# edit config/paths.yaml: set data_root and the eight input paths
```

`config/paths.yaml` is git-ignored precisely because it records the location of restricted data.
`tests/test_expected_outputs.py::test_local_config_is_git_ignored` enforces this.

Place data outside the repository working tree where possible. `.gitignore` blocks the media and
label patterns as a second line of defence, but the reliable protection is not putting restricted
data inside a git repository at all.

## Reporting a privacy concern

If you believe any file here contains identifiable information, email the corresponding author
directly rather than opening a public issue.
