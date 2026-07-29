# Data

**No participant-level study data are in this directory or anywhere in this repository.**

| Subdirectory | Contents |
|---|---|
| `schemas/` | required structure of each restricted input: columns, dtypes, expected row counts, which columns are required |
| `example/` | **synthetic** files matching those schemas — see the warning below |
| `derived/` | empty in the distribution; git-ignored working space for derived tables |

## The eight required restricted inputs

All are documented in `schemas/` and configured in `config/paths.yaml`:

`breathe_signatures`, `breathe_windows`, `ef_labels`, `em_labels`, `breathe_merged`,
`psopt_signatures`, `psopt_windows`, `psopt_labels`

Scripts fail with an explicit error naming the missing file and its schema rather than silently
producing an empty result.

## Warning about `example/`

These files are **synthetic**. They were generated from independent random draws with seed 42 and
carry a `SYNTHETIC_EXAMPLE_DATA_NOT_STUDY_DATA` marker column in every row.

They exist so the code paths can be exercised without restricted data. They bear **no statistical
relationship** to the BREATHE or PSOPT data and **cannot reproduce any published result**. Do not
analyse them as study data; do not cite any number derived from them. The test suite deliberately
refuses to run the numeric reproducibility checks when `data_root` points here — it skips them
rather than asserting against noise.

See `../docs/privacy_and_data_access.md` for the data-access procedure and
`../docs/data_dictionary.md` for variable definitions.
