"""Generate the example notebooks in examples/ (executed afterwards with nbconvert)."""
from pathlib import Path

import nbformat as nbf

OUT = Path(__file__).resolve().parents[1] / "examples"
SETUP = """import logging, warnings
warnings.filterwarnings("ignore")
logging.disable(logging.WARNING)   # quiet notebook output; use pf.enable_console_logging() to see progress
import numpy as np, pandas as pd, matplotlib.pyplot as plt
import pythia.forecasting as pf
from pythia import datasets"""


def nb(cells):
    book = nbf.v4.new_notebook()
    book.cells = [nbf.v4.new_markdown_cell(c[3:]) if c.startswith("md:") else nbf.v4.new_code_cell(c) for c in cells]
    book.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    return book


NOTEBOOKS = {
"01_quickstart.ipynb": [
"md:# Quickstart: point forecasts\n\nLoad a dataset, fit a forecaster, forecast the next horizon, and evaluate it.",
SETUP,
"md:## Data\n\npythia works on a **long** table: one row per series `id`, timestamp `date`, channel `cols` and value `data`. Bundled datasets come in that format.",
"df = datasets.load_airpassengers()\ndf.head()",
"datasets.list_datasets()[[\"freq\", \"horizon\", \"channels\", \"description\"]]",
"md:Hold out the last 12 months for evaluation.",
"horizon = 12\ncutoff = df[\"date\"].drop_duplicates().iloc[-horizon]\ntrain, test = df[df.date < cutoff], df[df.date >= cutoff]\nlen(train), len(test)",
"md:## Fit and forecast\n\n`create_forecaster` builds any registered model by name; without `model_config` it uses the packaged defaults. `predict` forecasts `pred_len` steps after the end of the context.",
"model = pf.create_forecaster(\"arima\", pred_len=horizon, dataset_config={\"frequency\": \"MS\"}, verbose=False)\nmodel.fit(train)\nforecast = model.predict(train)\nforecast.head()",
"truth = pf.long_to_wide(test)\npf.evaluate_model(truth[[\"passengers\"]].to_numpy(), forecast[[\"passengers\"]].to_numpy(), history=train, seasonal_period=12)",
"fig, ax = plt.subplots(figsize=(9, 3.5))\nax.plot(train.date, train.data, label=\"history\", color=\"0.4\")\nax.plot(test.date, test.data, label=\"actual\", color=\"black\")\nax.plot(forecast.date, forecast.passengers, label=\"ARIMA forecast\", color=\"#7c3aed\")\nax.set_title(\"AirPassengers: 12-month forecast\"); ax.legend(); plt.show()",
"md:## Compare a few models\n\nThe same API covers statistical, machine-learning, deep-learning and foundation models. Deep models normalise internally; `inverse=True` returns forecasts in the original units.",
"rows = []\nfor name in [\"naiveseasonal\", \"arima\", \"theta\", \"ridge\", \"dlinear\"]:\n    m = pf.create_forecaster(name, seq_len=24, pred_len=horizon, num_features=1,\n                             dataset_config={\"frequency\": \"MS\"}, inverse=True, verbose=False)\n    m.fit(train)\n    fc = m.predict(train)\n    met = pf.evaluate_model(truth[[\"passengers\"]].to_numpy(), fc[[\"passengers\"]].to_numpy(),\n                            selected_metrics=[\"mae\", \"rmse\", \"smape\"], history=train, seasonal_period=12)\n    rows.append({\"model\": name, **met})\npd.DataFrame(rows).set_index(\"model\").sort_values(\"mae\").round(3)",
"md:## Rolling evaluation\n\n`rolling_predict` forecasts every window of a series (here, after fitting on the training part) and returns predictions and ground truth with shape `(n_windows, pred_len, n_channels)`.",
"m = pf.create_forecaster(\"ridge\", seq_len=24, pred_len=horizon, num_features=1, dataset_config={\"frequency\": \"MS\"}, verbose=False)\nm.fit(train)\npreds, trues = m.rolling_predict(df)\npreds.shape, pf.evaluate_model(trues, preds, selected_metrics=[\"mae\", \"rmse\"])",
"md:## Finding models\n\n`list_models` filters by family and capability; `models_table` summarises every model.",
"print(pf.list_models(family=\"statistical\")[:10])\nprint(pf.list_models(probabilistic=True))",
"pf.models_table().groupby(\"family\")[[\"multivariate\", \"probabilistic\"]].sum()",
],
"02_quantile_forecasting.ipynb": [
"md:# Probabilistic forecasts with quantiles\n\nModels tagged `capability:probabilistic` accept `quantiles=[...]`. Point forecasts stay unchanged; the quantile forecasts are returned alongside them.",
SETUP,
"print(pf.list_models(probabilistic=True))\npf.get_model_cls(\"chronos_bolt\").get_class_tag(\"capability:probabilistic\")",
"df = datasets.load_airpassengers()\nhorizon = 12\ncutoff = df[\"date\"].drop_duplicates().iloc[-horizon]\ntrain, test = df[df.date < cutoff], df[df.date >= cutoff]",
"md:## Quantile forecast for one window\n\n`predict` adds one column per channel and level (`<channel>_q<level>`). Chronos-Bolt is a pretrained foundation model: `fit` only prepares the data (zero-shot).",
"levels = [0.1, 0.25, 0.5, 0.75, 0.9]\nimport torch\ndevice = \"cuda:0\" if torch.cuda.is_available() else \"cpu\"\nmodel = pf.create_forecaster(\"chronos_bolt\", seq_len=48, pred_len=horizon, num_features=1, quantiles=levels,\n                             dataset_config={\"frequency\": \"MS\"}, device=device, inverse=True, verbose=False)\nmodel.fit(train)\nfc = model.predict(train)\nfc.round(1).head()",
"fig, ax = plt.subplots(figsize=(9, 3.5))\nax.plot(train.date.iloc[-48:], train.data.iloc[-48:], color=\"0.4\", label=\"history\")\nax.plot(test.date, test.data, color=\"black\", label=\"actual\")\nax.fill_between(fc.date, fc[\"passengers_q0.1\"], fc[\"passengers_q0.9\"], color=\"#7c3aed\", alpha=0.2, label=\"80% interval\")\nax.fill_between(fc.date, fc[\"passengers_q0.25\"], fc[\"passengers_q0.75\"], color=\"#7c3aed\", alpha=0.35, label=\"50% interval\")\nax.plot(fc.date, fc[\"passengers_q0.5\"], color=\"#7c3aed\", label=\"median\")\nax.legend(loc=\"upper left\"); ax.set_title(\"Chronos-Bolt quantile forecast\"); plt.show()",
"md:## Quantile metrics\n\n`evaluate_quantiles` reports a quantile-based CRPS, the mean weighted quantile loss (WQL), and the empirical coverage and width of the outer interval.",
"from pythia.forecasting.evaluate.eval_function import evaluate_quantiles\ny = pf.long_to_wide(test)[[\"passengers\"]].to_numpy()\nq = np.stack([fc[[f\"passengers_q{l:g}\" for l in levels]].to_numpy()], axis=1)   # (H, C=1, Q)\nevaluate_quantiles(y, q, levels)",
"md:## Rolling quantile forecasts\n\nWith `return_type=\"array\"`, `rolling_predict` returns `(preds, trues, quantile_preds)`.",
"preds, trues, qpreds = model.rolling_predict(df)\nprint(preds.shape, qpreds.shape)\nevaluate_quantiles(trues, qpreds, levels)",
],
"03_multivariate_and_custom_csv.ipynb": [
"md:# Multivariate series and your own CSV files",
SETUP,
"md:## A multivariate dataset\n\n`macro` has five quarterly US series. Forecasters tagged `capability:multivariate` accept several channels; they are forecast jointly or channel by channel depending on the model.",
"df = datasets.load_macro()\nchannels = sorted(df.cols.unique()); print(channels)\nhorizon = 8\ncutoff = df.date.drop_duplicates().iloc[-horizon]\ntrain, test = df[df.date < cutoff], df[df.date >= cutoff]\ntruth = pf.long_to_wide(test)",
"rows = []\nfor name in [\"lasso\", \"theta\", \"dlinear\"]:\n    m = pf.create_forecaster(name, seq_len=24, pred_len=horizon, num_features=len(channels),\n                             dataset_config={\"frequency\": \"QS\"}, inverse=True, verbose=False)\n    m.fit(train)\n    fc = m.predict(train)\n    met = pf.evaluate_model(truth[channels].to_numpy(), fc[channels].to_numpy(), selected_metrics=[\"mae\", \"smape\"],\n                            history=train, seasonal_period=4)\n    rows.append({\"model\": name, **met})\npd.DataFrame(rows).set_index(\"model\").round(3)",
"md:Univariate-only models say so up front:",
"print(pf.get_model_cls(\"ridge\").get_class_tag(\"capability:multivariate\"))\ntry:\n    pf.create_forecaster(\"ridge\", pred_len=horizon, num_features=5)\nexcept ValueError as e:\n    print(\"ValueError:\", e)",
"md:## Your own CSV\n\n`pythia.bench.read_series` accepts **long** (`date, cols, data`), **wide** (`date` + one column per channel) or **single-column** (`date, value`) tables, checks them (parseable dates, regular frequency, numeric values, no duplicates) and returns the long format.",
"from pythia.bench import read_series, SeriesFormatError\nwide = pd.DataFrame({\"date\": pd.date_range(\"2022-01-01\", periods=120, freq=\"D\"),\n                     \"sales\": 100 + 10 * np.sin(np.arange(120) / 7 * 2 * np.pi) + np.random.default_rng(0).normal(0, 2, 120),\n                     \"visits\": 50 + np.arange(120) * 0.3})\nwide.to_csv(\"my_series.csv\", index=False)\nseries, info = read_series(\"my_series.csv\")\ninfo",
"try:\n    read_series(wide.drop(index=[5, 17]), name=\"gappy\")\nexcept SeriesFormatError as e:\n    print(\"SeriesFormatError:\", e)",
"m = pf.create_forecaster(\"theta\", pred_len=14, num_features=2, dataset_config={\"frequency\": info[\"freq\"]}, verbose=False)\nm.fit(series)\nm.predict(series).round(1).head()",
],
"04_benchmark.ipynb": [
"md:# Benchmarking with pythia-bench\n\n`pythia-bench` runs the library's benchmark pipeline: chronological train / validation / test split, training, rolling evaluation over the test windows, metrics, and result files, for one or more models, then prints a leaderboard. From a shell:\n\n```bash\npythia-bench --data airpassengers --model naiveseasonal theta ridge dlinear\npythia-bench --data my_series.csv --model chronos_bolt --horizon 14 --quantiles 0.1,0.5,0.9\n```\n\nThe same entry point can be called from Python:",
"import logging, warnings\nwarnings.filterwarnings(\"ignore\")\nfrom pythia.bench import run_rolling\nrun_rolling.main([\"--data\", \"airpassengers\", \"--model\", \"naiveseasonal\", \"theta\", \"ridge\", \"dlinear\",\n                  \"--output\", \"bench_results\", \"--log-level\", \"WARNING\"])",
"md:Results land in `bench_results/<model>/<dataset>/<config>/<seed>/` (`eval_metrics/*.json` and raw forecasts as Parquet); `collect_results` turns them into a table.",
"from pythia.bench import collect_results\ncollect_results(\"bench_results\")[[\"model\", \"pred_len\", \"mae\", \"mse\", \"mase\", \"smape\"]].round(4)",
],
}

if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for name, cells in NOTEBOOKS.items():
        nbf.write(nb(cells), OUT / name)
        print("wrote", OUT / name)
