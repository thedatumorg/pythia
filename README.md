<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/thedatumorg/pythia/main/docs/_static/logo-dark.svg">
    <img src="https://raw.githubusercontent.com/thedatumorg/pythia/main/docs/_static/logo-light.svg" alt="pythia" height="72">
  </picture>
</p>

<p align="center"><b>Time-series forecasting in Python: 100 models, one API.</b></p>

<p align="center">
  <a href="https://thedatumorg.github.io/pythia/installation.html"><img src="https://img.shields.io/badge/python-3.10%E2%80%933.12-3776AB?logo=python&logoColor=white" alt="Python 3.10 to 3.12"></a>
  <a href="https://github.com/thedatumorg/pythia/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-4c1" alt="License: Apache-2.0"></a>
  <a href="https://github.com/thedatumorg/pythia/actions/workflows/docs.yml"><img src="https://github.com/thedatumorg/pythia/actions/workflows/docs.yml/badge.svg?branch=main" alt="Documentation build"></a>
  <a href="https://github.com/thedatumorg/pythia/blob/main/CHANGELOG.md"><img src="https://img.shields.io/badge/status-alpha-f7a600" alt="Status: alpha"></a>
</p>

<p align="center">
  <a href="https://thedatumorg.github.io/pythia/">Documentation</a> ·
  <a href="https://thedatumorg.github.io/pythia/getting_started.html">Getting started</a> ·
  <a href="https://thedatumorg.github.io/pythia/models/">Models</a> ·
  <a href="https://thedatumorg.github.io/pythia/examples/">Examples</a>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/thedatumorg/pythia/main/docs/_static/readme-banner-dark.svg">
    <img src="https://raw.githubusercontent.com/thedatumorg/pythia/main/docs/_static/readme-banner-light.svg" alt="pythia: one API, 100 forecasters" width="100%">
  </picture>
</p>

pythia brings 100 forecasting models together behind a single scikit-learn-style interface. Every model is created by name,
trained with `fit`, and evaluated with `predict` / `rolling_predict`. Probabilistic models also return
quantile forecasts, and a command-line benchmark compares models on your own data.

- **One interface for every family.** ARIMA, ETS and Theta; LightGBM and XGBoost; DLinear, PatchTST,
  iTransformer and TimesNet; Chronos, TimesFM, Moirai and Toto.
- **Point and quantile forecasts.** Probabilistic models return quantiles alongside the point forecast.
  30 evaluation metrics cover both, from MAE, sMAPE and MASE to CRPS, weighted quantile loss,
  interval coverage and MSIS.
- **Built-in benchmark.** `pythia-bench` runs a rolling-window evaluation of several models on a bundled
  dataset or a CSV file and prints a leaderboard.
- **Install only what you need.** The core depends on NumPy, pandas, SciPy, scikit-learn and
  statsmodels. Deep-learning and foundation models come with optional extras and are loaded lazily.

## Installation

```bash
pip install pythia            # core: statistical and scikit-learn models
pip install "pythia[all]"     # every model family (Mamba and TiRex are separate, see below)
```

| Extra | Adds |
|---|---|
| `pythia[stats]` | AutoARIMA, Prophet, BATS/TBATS |
| `pythia[ml]` | LightGBM, XGBoost |
| `pythia[dl]` | deep-learning models (PyTorch) |
| `pythia[fm]` | pretrained foundation models (PyTorch, Hugging Face) |
| `pythia[mamba]` | Mamba (needs CUDA kernels; install after the others with `--no-build-isolation`) |
| `pythia[tirex]` | TiRex (NXAI Community License) |

Python 3.10, 3.11 or 3.12 is required. For GPU models, install the PyTorch build for your CUDA version first
(see [pytorch.org](https://pytorch.org/get-started/locally/)).

> **Tip:** GPT4TS, PatchMLP, SimMTM and SimpleTM need network code from their authors, whose repositories
> have no license. Pass your class to `pf.register_external_model`; each [model page](https://thedatumorg.github.io/pythia/models/) shows how.

## Quickstart

```python
import pythia.forecasting as pf
from pythia.datasets import load_airpassengers

df = load_airpassengers()                      # long format: id, date, cols, data
train = df[df.date < "1960-01-01"]

model = pf.create_forecaster("theta", pred_len=12, dataset_config={"frequency": "MS"})
model.fit(train)
forecast = model.predict(train)                # the next 12 months

# quantile forecasts from a pretrained foundation model
fm = pf.create_forecaster("chronos_bolt", pred_len=12, quantiles=[0.1, 0.5, 0.9],
                          dataset_config={"frequency": "MS"})
fm.fit(train)
fm.predict(train)                              # adds passengers_q0.1 / _q0.5 / _q0.9

# rolling evaluation over every window of the series
preds, trues, qpreds = fm.rolling_predict(df)
pf.evaluate_model(trues, preds)                # MAE, MSE, sMAPE, ...
```

Find models by capability:

```python
pf.list_models(family="deep_learning")
pf.list_models(probabilistic=True)             # models that support quantiles=[...]
pf.models_table()                              # family, capabilities and dependencies of every model
```

## Benchmark from the command line

```bash
pythia-bench --data airpassengers --model naiveseasonal theta ridge dlinear
pythia-bench --data my_series.csv --model chronos_bolt timesfm --horizon 14 --quantiles 0.1,0.5,0.9
pythia-predict --data my_series.csv --model theta --future --save forecast.csv
```

`--data` accepts a bundled dataset (`airpassengers`, `sunspots`, `co2`, `macro`, `etth1`) or a CSV file
in long, wide or single-column format; the file is validated before anything runs.

## Documentation

The [documentation](https://thedatumorg.github.io/pythia/) covers installation, a getting-started guide, example notebooks, a page for every
model, the evaluation metrics and the benchmark tools. Build it locally with `docs/build.sh`
(see [docs/README.md](https://github.com/thedatumorg/pythia/blob/main/docs/README.md)); example notebooks are in [examples/](https://github.com/thedatumorg/pythia/tree/main/examples).

## License

pythia is released under the [Apache License 2.0](https://github.com/thedatumorg/pythia/blob/main/LICENSE).

Several models adapt code from other open-source projects, which keeps its original license (mostly
MIT, BSD-3-Clause or Apache-2.0); see [THIRD_PARTY_LICENSES](https://github.com/thedatumorg/pythia/blob/main/THIRD_PARTY_LICENSES) and
[NOTICE](https://github.com/thedatumorg/pythia/blob/main/NOTICE). Pretrained weights are not distributed with pythia: they are downloaded from
Hugging Face on first use and are governed by their own licenses. In particular, the Moirai weights
are for non-commercial use only (CC BY-NC 4.0). TiRex is not part of pythia: the optional `tirex-ts`
package and its weights are under the NXAI Community License. Built with technology from NXAI.

## Meet the Team

Pythia is developed and maintained by the DATUM Lab at The Ohio State University and Aristotle University of Thessaloniki:

- Fan Yang
- Teo Mastro
- Kiki Potamopoulou
- Yusen Peng
- Dr. John Paparrizos ([paparrizos.1@osu.edu](mailto:paparrizos.1@osu.edu))

Contributions are welcome! Bug reports, documentation fixes and new models can all be sent as a
pull request; see [CONTRIBUTING](https://github.com/thedatumorg/pythia/blob/main/CONTRIBUTING.md) for
how to set up a development environment. For questions, feel free to open an
[issue](https://github.com/thedatumorg/pythia/issues) or email us!

## Citation

If pythia helps your research, please cite:

```bibtex
@misc{pythia2026,
  title  = {pythia: A Unified Library for Time-Series Forecasting},
  author = {The pythia authors},
  year   = {2026},
  url    = {https://github.com/thedatumorg/pythia}
}
```

## Affiliations

pythia is developed by researchers at:

<p align="center">
  <a href="https://www.osu.edu/"><img src="https://raw.githubusercontent.com/thedatumorg/pythia/main/docs/_static/affiliations/osu-seal.svg" alt="The Ohio State University" height="80"></a>
  &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;
  <a href="https://www.auth.gr/en/"><picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/thedatumorg/pythia/main/docs/_static/affiliations/auth-dark.png">
    <img src="https://raw.githubusercontent.com/thedatumorg/pythia/main/docs/_static/affiliations/auth-light.png" alt="Aristotle University of Thessaloniki" height="80">
  </picture></a>
</p>
