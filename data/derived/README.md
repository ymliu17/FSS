# Derived data (working space)

Empty in the distribution. Git-ignored.

Intermediate derived tables land here when you run the pipeline locally. Most are participant-level
and must never be committed — `.gitignore` blocks this directory's contents, and the privacy tests
re-check on every run.

Publishable aggregate outputs go to `../../results/` via
`scripts/14_collect_published_results.py`, not here.

## Feature naming

Candidate features follow:

```
training_<across_session_agg>_<session_statistic>_<CHANNEL>_<window_statistic>
```

4 across-session aggregations × 12 session-level statistics × 23 channels × 2 window-level
statistics = 2,208 candidates. See `../../docs/data_dictionary.md`.
