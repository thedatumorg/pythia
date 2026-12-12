# Changelog

## 0.1.1 (unreleased)

Fixes installation on Python 3.12, where pip picks newer dependency releases than on 3.10 and 3.11.

- **scikit-learn 1.10**: `import pythia.forecasting` failed because `PassiveAggressiveRegressor`
  was removed. The `passiveaggressive` model now uses `SGDRegressor(learning_rate="pa1")` on
  scikit-learn 1.8 and later, which gives the same forecasts.
- **statsmodels 0.15**: quantile forecasts of `ets`, `autoets` and the Holt-Winters models failed
  because `simulate()` renamed `random_state` to `rng`.
- **Autoformer and FEDformer** no longer import matplotlib, which was unused and missing when only
  `pythia[tirex]` is installed.
- **Dependency upper bounds** at the newest releases tested, so a future release of a dependency
  cannot break a fresh install.
- **Continuous integration**: every push and pull request installs each extra on Python 3.10, 3.11
  and 3.12 (and macOS) and runs the tests; releases run them before uploading.

## 0.1.0 (2026-12-12)

First stable release: 100 forecasting models (statistical, machine-learning, deep-learning and
foundation models) behind one API, with quantile forecasts, 30 evaluation metrics and a
command-line benchmark.
