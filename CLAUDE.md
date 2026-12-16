# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A Python toolkit that checks whether a tabular dataset suits the scikit-learn models someone plans to use (regression, classification, clustering), and finds data-integrity problems before modelling. Every check returns a plain-language note and recommendation alongside its numbers.

## Commands

```bash
pip install -e ".[dev]"                                   # install with jupyter, nbstripout, openpyxl, pytest
pytest                                                    # full suite (about 40s, mostly clustering)
pytest tests/test_regression.py                           # one file
pytest tests/test_clustering.py -k "non_convex"           # tests matching a name
```

`.github/workflows/tests.yml` runs the suite on the oldest supported Python and a recent one.

No linter or formatter is configured. Tests also run without installing the package, because `tests/conftest.py` puts the repo root on `sys.path`.

Reports print emoji. On a Windows console that isn't UTF-8 this raises `UnicodeEncodeError`; set `PYTHONIOENCODING=utf-8` when running scripts that call `report_assumptions()`.

`pyproject.toml` holds the real dependency ranges (pandas 2.2 to 3.x, numpy 1.26 and 2.x). `requirements.txt` is a pip-compiled pin of `requirements.in` for one environment.

## Architecture

There are two top-level packages, both installed by `pyproject.toml`:

- `assumptions/` has the **checkers**, the public entry points. They choose which checks to run for an algorithm, turn results into verdicts, rank models and print reports.
- `overlays/` has the **diagnostics**. Each `check_*` method computes statistics and returns a result dict. Overlays know nothing about algorithm rankings.

### Model-family checkers

The regression, classification and clustering checkers extend `BaseAssumptionsChecker` (`assumptions/_common.py`), which provides the missingness summary, ranking, `report_assumptions()` and `export_report("dict" | "json")`. Each one combines a family-specific overlay with `SharedOverlay` (scaling, multicollinearity, tree suitability, class imbalance).

`check_assumptions()` has two modes. With `algorithm` set, it runs the checks relevant to that model and sets `status` and `reason`. With `algorithm=None`, it runs everything and calls `recommend_models()`, which ranks candidates as `high`, `plausible`, `medium`, `low` or `unsuitable` (defined beside `SUITABILITY_ORDER` in `assumptions/_common.py`).

In every family, `_assess()` rates one algorithm and serves both modes, so a status can't disagree with the ranking. `STATUS` maps ratings to statuses.

`DataIntegrityChecker` and `ExploratoryDataChecker` are standalone: they don't use the base class and have their own reporting methods.

### Conventions that span files

- **Verdicts have three states.** A check's verdict key (e.g. `linearity`, `has_noise`) is `True`, `False`, or `None` when the check was skipped. A skipped check must count as unknown in recommendations, never as a pass or a fail. Read verdicts with `verdict(result, key)`, which also converts numpy bools; `is True` / `is False` fails on those.
- **New verdict keys go in `VERDICT_KEYS`** (`assumptions/_common.py`), or reports silently omit a skipped check instead of printing `skipped`.
- **Some verdict keys mean "good" when True and others mean "bad"** (`homoscedasticity` vs `has_multicollinearity`), so check the polarity before using one.
- **Ratings must not claim more than was tested.** `high` needs a check of that model's own assumptions; otherwise the ceiling is `plausible`. Routine steps such as scaling go in `preprocessing` and never lower a rating. Projected class overlap is exploratory and never affects one.
- **Never modify the caller's DataFrame.** Checkers copy it, and overlays then clean that copy in place.
- **Overlay construction order matters.** `RegressionOverlay`, `ClassificationOverlay` and `ClusteringOverlay` replace missing-value tokens (`"?"`, `"-999"` and so on) with NaN in the shared copy, so they must be built before `SharedOverlay`. Text columns with leading zeros (ZIP codes) stay text.
- **Nullable dtypes are normalised once**, in `MissingnessAwareOverlay.__init__`: `Int64`/`Float64` columns become plain numpy ones, because numpy, statsmodels and scikit-learn reject them. Individual checks don't need to handle them.
- **Missing data:** overlays extending `MissingnessAwareOverlay` (`overlays/_common.py`) use `working_df` (complete rows only) and skip via `too_much_missing()` above `missingness_threshold`. Checkers pass `suppress_missing_warnings=True` because they report missingness once, centrally.
- **Use `overlay.features`** for the predictors. It handles `target=None`, which is how clustering works.
- **Use the helpers in `overlays/_common.py`** for dtype and VIF work: `is_text` (pandas 2 object and pandas 3 `str` columns), `split_numeric` (treats booleans as non-numeric) and `vif_drop_set` (adds the intercept that VIF needs).

### Clustering

With no target, `ClusteringOverlay` infers structure from the data. It finds density-connected regions with a mutual k-NN graph, then tests whether K-Means or a Gaussian mixture reproduces them. That decides whether the shape is `globular`, `ellipsoidal` or `non_convex`. The module docstring explains the method, and all thresholds are constants at the top of the file. Geometry runs on a standardised sample of at most `max_samples` rows, and expensive steps are cached properties shared between checks.

`ClusteringAssumptionsChecker` is table-driven, unlike the other two, whose `_assess()` methods use if/elif branches. `_facts()` flattens the check results, and each entry in `RULES` maps a condition on those facts to an effect per algorithm: `FAIL` (unsuitable), `CAP` (at most low), `WARN` (down one level), `NOTE` or `GOOD`. Only scikit-learn algorithms are in scope. To add one, update `ALGORITHMS`, `ALIASES`, `BASELINE`, `PROPERTIES` and the relevant `RULES` entries.

Clustering tests use synthetic data whose geometry is known by construction (blobs, moons, circles). Verdicts near a threshold can flip with the random seed, so check several seeds when changing one.

### Placeholders

`DistributionalDiagnosticsOverlay`, `ConfidenceTrustOverlay` and `TextAssumptionsChecker` are unimplemented stubs for roadmap items in the README. `ExplorationOverlay` isn't used by any checker.

## Notebooks

Example notebooks are in the repo root and `notebooks/`, with outputs committed. `.gitattributes` uses nbstripout to remove execution counts and kernel metadata; enable it once per clone:

```bash
nbstripout --install --keep-output --extra-keys "metadata.kernelspec metadata.language_info.version"
```

`data/` and `*.csv` are gitignored, so notebooks that read local datasets won't run on a fresh clone. `notebooks/clustering_examples.ipynb` needs three UCI datasets in `data/`: Online Retail, Human Activity Recognition and Estimation of Obesity Levels.

## Contributing

From the README: submit modular overlays with clear diagnostics and stakeholder-aligned reporting, and add tests under `tests/`.
