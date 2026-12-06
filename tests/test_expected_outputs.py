"""Check 10-12: the published primary results, reproduced from actual computation.

Nothing here is hard-coded to force a pass: every assertion recomputes the value
from the analysis code and compares it to the number reported in the paper. When
the restricted data are absent these tests skip rather than pass vacuously.
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
import pytest

from conftest import requires_data
from facial_signature import pipeline as pl
from facial_signature.config import repo_root

TOL = 0.01  # rounding tolerance on AUROC


@requires_data
def test_breathe_fixed_signature_auroc(cohorts, published):
    row, _fss, _link = pl.develop_fixed_signature(cohorts)
    assert row["auroc"] == pytest.approx(published["breathe_fixed_auroc"], abs=TOL)
    assert row["n"] == 87


@requires_data
def test_locked_link_is_reproduced(cohorts):
    import facial_signature as fs
    _row, _fss, link = pl.develop_fixed_signature(cohorts)
    assert float(link.params[0]) == pytest.approx(fs.LINK_INTERCEPT, abs=5e-4)
    assert float(link.params[1]) == pytest.approx(fs.LINK_SLOPE, abs=5e-4)
    assert len(link.params) == 2, "the link must have exactly two fitted parameters"


@requires_data
@pytest.mark.slow
def test_breathe_nested_loso_auroc(cohorts, published):
    row, _ = pl.nested_loso_fss(cohorts)
    assert row["auroc"] == pytest.approx(published["breathe_nested_auroc"], abs=TOL)


@requires_data
def test_psopt_external_aurocs(cohorts, published):
    _row, _fss, link = pl.develop_fixed_signature(cohorts)
    rows = {r["analysis"]: r for r in pl.external_validation(cohorts, link)}
    frozen = rows["PSOPT frozen (FSS)"]
    recal = rows["PSOPT recalibrated (FSS)"]
    assert frozen["auroc"] == pytest.approx(published["psopt_frozen_auroc"], abs=TOL)
    assert recal["auroc"] == pytest.approx(published["psopt_recalibrated_auroc"], abs=TOL)
    assert frozen["n"] == recal["n"] == 39


@requires_data
@pytest.mark.slow
def test_permutation_p_values(cohorts, published):
    summary, null_int, null_ext = pl.permutation_tests(cohorts)
    by = {s["test"]: s for s in summary}
    assert by["internal_full_pipeline_FSS"]["p"] == pytest.approx(
        published["breathe_permutation_p"], abs=0.005)
    assert by["external_frozen_FSS"]["p"] == pytest.approx(
        published["psopt_permutation_p"], abs=0.005)
    # The internal null must sit above chance -- selection optimism is real and
    # this is exactly why the full-pipeline null is required.
    assert null_int.mean() > 0.60
    # The external null is conditional and must centre on chance.
    assert 0.45 < null_ext.mean() < 0.55


@requires_data
def test_analysis_specific_sample_sizes_are_preserved(cohorts):
    """The primary and interval pipelines legitimately differ in n; both must be honest."""
    assert cohorts.n_dev == 87, "primary development analysis is n=87"
    assert len(cohorts.ext) == 39, "external validation is n=39"


# ---- check 12: no identifiers or absolute paths in published output ---------
ABS_PATH = re.compile(r"/home/[A-Za-z0-9_.-]+|/Users/[A-Za-z0-9_.-]+|[A-Z]:\\\\Users")
STUDY_ID = re.compile(r"\b(s\d{3}|S\d{3}|P1\d{3})\b")


def _published_text_files() -> list[Path]:
    root = repo_root()
    out: list[Path] = []
    for pat in ("results/**/*.csv", "results/**/*.json", "config/*.yaml",
                "src/**/*.py", "scripts/**/*.py", "tests/*.py", "docs/*.md",
                "*.md", "*.toml", "*.cff", "*.yml", "*.txt"):
        out += [p for p in root.glob(pat) if p.is_file()]
    # config/paths.yaml holds the operator's real data locations and is git-ignored,
    # so it is never published. test_local_config_is_git_ignored enforces that.
    return [p for p in out if p.name != "paths.yaml"]


def test_local_config_is_git_ignored():
    """The only file allowed to contain real paths must be excluded from git."""
    ignore = (repo_root() / ".gitignore").read_text()
    assert "config/paths.yaml" in ignore, (
        "config/paths.yaml holds real data locations and MUST be git-ignored"
    )


def test_example_config_contains_no_real_paths():
    text = (repo_root() / "config" / "paths.example.yaml").read_text()
    assert not ABS_PATH.search(text), "the config template must not contain real paths"


def test_no_absolute_local_paths_in_published_files():
    offenders = []
    for p in _published_text_files():
        text = p.read_text(errors="ignore")
        for m in ABS_PATH.finditer(text):
            # The pattern itself appears in this test file and in the audit prose.
            if p.name in ("test_expected_outputs.py",):
                continue
            offenders.append(f"{p.relative_to(repo_root())}: {m.group(0)}")
    assert not offenders, "absolute local paths found:\n  " + "\n  ".join(offenders)


def test_no_participant_identifiers_in_published_tables():
    offenders = []
    for p in repo_root().glob("results/**/*.csv"):
        df = pd.read_csv(p, dtype=str, keep_default_na=False)
        bad_cols = [c for c in df.columns
                    if c.lower() in {"subject_id", "participant_id", "record_id", "mrn", "pid"}]
        if bad_cols:
            offenders.append(f"{p.name}: identifier column(s) {bad_cols}")
        for c in df.columns:
            hits = df[c].astype(str).str.fullmatch(STUDY_ID)
            if hits.any():
                offenders.append(f"{p.name}: study-ID values in column {c!r}")
                break
    assert not offenders, "participant identifiers found:\n  " + "\n  ".join(offenders)


def test_no_participant_identifiers_in_code_or_documentation():
    """Study IDs must not appear in source, comments, docstrings or docs.

    Real participant identifiers were embedded in preprocessing comments (one of
    which also disclosed a physical characteristic of named participants). Text
    files are checked here; the published tables are checked separately.
    """
    offenders = []
    for p in _published_text_files():
        if p.name == "test_expected_outputs.py":
            continue
        for i, line in enumerate(p.read_text(errors="ignore").split("\n"), 1):
            for m in STUDY_ID.finditer(line):
                offenders.append(f"{p.relative_to(repo_root())}:{i}: {m.group(0)}")
    assert not offenders, (
        "participant identifiers in code or documentation:\n  " + "\n  ".join(offenders)
    )


def test_no_email_addresses_other_than_the_contact():
    allowed = {"yl2025@stanford.edu", "noreply@anthropic.com"}
    pattern = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
    offenders = []
    for p in _published_text_files():
        for m in pattern.findall(p.read_text(errors="ignore")):
            if m not in allowed and not m.endswith(("example.com", "example.org")):
                offenders.append(f"{p.relative_to(repo_root())}: {m}")
    assert not offenders, "unexpected email addresses:\n  " + "\n  ".join(offenders)


def test_no_credentials_in_published_files():
    pattern = re.compile(
        r"(AKIA[0-9A-Z]{16}|sk-[A-Za-z0-9]{20,}|(?:api[_-]?key|password|secret)\s*[:=]\s*['\"][^'\"]{8,})",
        re.I)
    offenders = [f"{p.relative_to(repo_root())}" for p in _published_text_files()
                 if pattern.search(p.read_text(errors="ignore"))]
    assert not offenders, f"possible credentials in: {offenders}"


def test_every_executable_script_has_a_module_docstring():
    import ast
    missing = []
    for p in sorted(repo_root().glob("scripts/**/*.py")):
        tree = ast.parse(p.read_text())
        if not (tree.body and isinstance(tree.body[0], ast.Expr)
                and isinstance(tree.body[0].value, ast.Constant)
                and isinstance(tree.body[0].value.value, str)):
            missing.append(p.name)
    assert not missing, f"scripts without a module docstring: {missing}"


def test_no_public_module_imports_from_the_archive():
    offenders = []
    for p in list(repo_root().glob("src/**/*.py")) + list(repo_root().glob("scripts/**/*.py")):
        text = p.read_text()
        for bad in ("paper_archive", "old_src", "topk_common", "cognitive_biomarker_pipeline",
                    "_figstyle"):
            if re.search(rf"(^|\s)(import|from)\s+{bad}\b", text, re.M):
                offenders.append(f"{p.relative_to(repo_root())} imports {bad}")
    assert not offenders, "release code depends on archived modules:\n  " + "\n  ".join(offenders)


def test_scripts_use_no_flat_layout_idioms():
    """Scripts must not rely on the original flat project layout.

    Both idioms below silently broke after the scripts moved into scripts/ and were
    renamed: ``ROOT = Path(__file__).parent`` (ROOT then points at scripts/), and
    importing a sibling script by its ORIGINAL module name. Use
    ``facial_signature.paths.ROOT`` and ``facial_signature.paths.legacy`` instead.
    """
    from facial_signature.paths import LEGACY_MODULES
    archived = ("B2_batch2_audit", "A1_batch1_audit", "make_supplement", "make_figure",
                "update_fss_outputs", "make_fss_primary", "make_task_ci", "_regen_perm_null")
    names = "|".join(list(LEGACY_MODULES) + list(archived))
    offenders = []
    for p in sorted(repo_root().glob("scripts/**/*.py")):
        text = p.read_text()
        if re.search(r"^\s*ROOT\s*=\s*Path\(__file__\)", text, re.M):
            offenders.append(f"{p.relative_to(repo_root())}: ROOT = Path(__file__)")
        for m in re.finditer(rf"^\s*(?:import|from)\s+({names})\b", text, re.M):
            offenders.append(f"{p.relative_to(repo_root())}: imports legacy module {m.group(1)}")
        if re.search(r'Path\("(?:label|data)/', text):
            offenders.append(f"{p.relative_to(repo_root())}: CWD-relative label/ or data/ path")
    assert not offenders, "flat-layout idioms found:\n  " + "\n  ".join(offenders)


def test_legacy_names_resolve_to_existing_scripts():
    from facial_signature.paths import LEGACY_MODULES
    missing = [f"{old} -> {new}" for old, new in LEGACY_MODULES.items()
               if not list(repo_root().glob(f"scripts/**/{new}.py"))]
    assert not missing, f"legacy module map points at missing scripts: {missing}"


@requires_data
def test_psopt_unknown_education_code_is_missing():
    """PSOPT codes unknown education as 999; it must never enter a model as 999 years."""
    from facial_signature.paths import legacy
    cov = legacy("E4_external_incremental").load_covariates()
    assert (cov["edu"].dropna() < 100).all(), "education value >= 100 years (unknown code 999?)"


def test_each_output_file_has_exactly_one_writer():
    """Two scripts writing the same file make results depend on run order.

    This happened twice: stage 12 overwrote the FSS Tables S5A/S5B with superseded
    logistic-regression versions, and stage 11 overwrote the FSS Figure S2.
    """
    pat = re.compile(r'(?:to_csv|savefig|save)\(\s*[^)]*?"((?:Table|figure|fig_)[A-Za-z0-9_]+\.(?:csv|png|pdf|docx))"')
    writers: dict[str, set[str]] = {}
    for p in repo_root().glob("scripts/**/*.py"):
        for m in pat.finditer(p.read_text()):
            writers.setdefault(m.group(1), set()).add(p.name)
    dup = {f: sorted(s) for f, s in writers.items() if len(s) > 1}
    assert not dup, f"output files written by more than one script: {dup}"


def test_net_benefit_reference_identities():
    """Predicting everyone positive equals treat-all; a perfect predictor earns the prevalence."""
    import numpy as np
    y = np.array([1, 1, 1, 0, 0, 1, 0, 1, 1, 0])
    allpos = pl.net_benefit(y, np.ones(len(y)))
    assert np.allclose(allpos.model, allpos.treat_all)
    perfect = pl.net_benefit(y, y.astype(float))
    assert np.allclose(perfect.model, y.mean())
    assert len(pl.DCA_THRESHOLDS) == 19


@requires_data
def test_signature_composition_published_row_matches_primary(cohorts, published):
    rows = {r["signature"]: r for r in pl.signature_composition(cohorts)}
    pub = rows["Published: AU10-, AU17-, AU05+"]
    assert pub["breathe_auroc"] == pytest.approx(published["breathe_fixed_auroc"], abs=TOL)
    assert pub["psopt_frozen_auroc"] == pytest.approx(published["psopt_frozen_auroc"], abs=TOL)
    assert pub["psopt_recalibrated_auroc"] == pytest.approx(published["psopt_recalibrated_auroc"], abs=TOL)
    assert all(r["breathe_n"] == 87 and r["psopt_n"] == 39 for r in rows.values())


@requires_data
def test_decision_curve_uses_the_locked_link(cohorts):
    import facial_signature as fs
    import numpy as np
    _row, fss, link = pl.develop_fixed_signature(cohorts)
    dca = pl.decision_curve(cohorts, fss, link)
    assert float(link.params[0]) == pytest.approx(fs.LINK_INTERCEPT, abs=5e-4)
    # response and non-response curves share n; prevalences sum to one
    g = dca.groupby(["cohort", "target"]).prevalence.first().unstack()
    assert np.allclose(g.sum(axis=1), 1.0)


def test_every_cited_table_is_published():
    """Table 1 and every supplementary table cited in the manuscript has a published CSV."""
    have = {p.name.split("_")[1] for p in (repo_root() / "results/tables").glob("table_*.csv")}
    need = {"1", "s1a", "s1b", "s2", "s3", "s4a", "s4b", "s4c", "s5a", "s5b", "s5c", "s6", "s7a", "s7b",
            "s8", "s9a", "s9b", "s9c", "s10", "s11a", "s11b", "s12", "s13"}
    assert not need - have, f"missing published tables: {sorted(need - have)}"


@requires_data
def test_participant_tables_match_the_primary_samples(cohorts):
    from facial_signature import participants as pt
    from facial_signature.paths import ROOT
    missing = [f for f in (pt.BREATHE_MASTER, pt.PSOPT_GROUPS) if not (ROOT / f).is_file()]
    if missing:
        pytest.skip(f"needs outputs of earlier stages (preprocessing/export_master_table, 09b): {missing}")
    bt, ps = pt.breathe(cohorts), pt.psopt(cohorts)
    assert len(bt) == 87 and len(ps) == 39
    assert (ps["mci"] == 1).all(), "all PSOPT participants have MCI"
    assert not (ps["education"] == 999).any(), "999 (unknown education) must be missing"
    assert bt["arm"].notna().all() and ps["arm"].notna().all()
