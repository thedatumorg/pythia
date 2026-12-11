"""pythia-predict: fit a forecaster and forecast the next horizon (single window).

Holds out the last ``horizon`` steps, fits on the rest, forecasts them with
``predict()`` and reports metrics; with ``--future`` it fits on the whole series and
forecasts beyond its end instead.

Examples::

    pythia-predict --data airpassengers --model arima
    pythia-predict --data my_series.csv --model chronos_bolt --horizon 24 --quantiles 0.1,0.5,0.9
    pythia-predict --data macro --model ridge --future --save forecast.csv
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _parse_args(argv=None):
    p = argparse.ArgumentParser(prog="pythia-predict", description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True, help="bundled dataset name or path to a CSV file")
    p.add_argument("--model", required=True, help="registry name, e.g. arima, ridge, dlinear, chronos_bolt")
    p.add_argument("--horizon", type=int, help="forecast horizon (default: dataset default or 12)")
    p.add_argument("--seq-len", type=float, help="look-back length, or a ratio of the horizon if <= 5 (default 1.5)")
    p.add_argument("--quantiles", help="comma-separated levels, e.g. 0.1,0.5,0.9 (probabilistic models only)")
    p.add_argument("--future", action="store_true", help="fit on all data and forecast beyond the end")
    p.add_argument("--save", help="write the forecast to this CSV file")
    p.add_argument("--device", default=None, help='torch device, e.g. "cuda:0" or "cpu"')
    p.add_argument("--date-col", default="date")
    p.add_argument("--verbose", action="store_true", help="show the model's progress messages")
    return p.parse_args(argv)


def resolve_lengths(horizon: int, seq_len, label_len_cfg=0.5):
    """Look-back and decoder lengths exactly as the benchmark pipeline derives them."""
    seq = 1.5 if seq_len is None else seq_len
    seq = int(horizon * seq) if 0 < seq <= 5 else int(seq)
    label = int(seq * label_len_cfg) if 0 < label_len_cfg <= 1 else 0
    return seq, label


def main(argv=None) -> int:
    args = _parse_args(argv)

    import numpy as np

    import pythia.forecasting as pf
    from pythia import datasets
    from pythia.bench.data_io import read_series
    from pythia.forecasting.data.data_utils import find_model_config, load_config

    pf.enable_console_logging()
    if args.data.lower() in datasets.DATASETS:
        meta = datasets.DATASETS[args.data.lower()]
        df, info = read_series(datasets.load_dataset(args.data), name=args.data.lower())
        horizon = args.horizon or meta["horizon"]
    else:
        df, info = read_series(args.data, date_col=args.date_col)
        horizon = args.horizon or 12
    if info["n_series"] > 1:
        print(f"note: {info['n_series']} series found; each is forecast separately")

    cls = pf.get_model_cls(args.model)
    if len(info["channels"]) > 1 and not cls.get_class_tag("capability:multivariate"):
        alts = [n for n in pf.list_models(cls.get_class_tag("family"))
                if pf.get_model_cls(n).get_class_tag("capability:multivariate")][:5]
        raise SystemExit(f"{args.model} supports univariate data only, but {args.data} has "
                         f"{len(info['channels'])} channels. Try e.g.: {', '.join(alts)}")
    model_config = dict(find_model_config(args.model, load_config(Path(pf.__file__).parent / "configs" / "model_config.json")))
    model_config = {k: (v["__grid__"][0] if isinstance(v, dict) and "__grid__" in v else v) for k, v in model_config.items()}
    seq_len, label_len = resolve_lengths(horizon, args.seq_len, model_config.get("label_len", 0.5))
    quantiles = [float(q) for q in args.quantiles.split(",")] if args.quantiles else None

    dates = df["date"].drop_duplicates().sort_values()
    if args.future:
        train, test = df, None
    else:
        cutoff = dates.iloc[-horizon]
        train, test = df[df["date"] < cutoff], df[df["date"] >= cutoff]
    if train["date"].nunique() < seq_len + horizon:
        raise SystemExit(f"not enough history: {train['date'].nunique()} steps for seq_len={seq_len} + horizon={horizon}")

    kwargs = dict(seq_len=seq_len, pred_len=horizon, label_len=label_len, num_features=len(info["channels"]),
                  model_config=model_config, dataset_config={"dataset": args.data, "frequency": info["freq"]},
                  inverse=True, verbose=args.verbose)
    if quantiles:
        kwargs["quantiles"] = quantiles
    if pf.get_model_cls(args.model).get_class_tag("requires_torch"):
        import torch
        kwargs["device"] = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")

    model = pf.create_forecaster(args.model, **kwargs)
    model.fit(data_df=train)
    forecast = model.predict(context_df=train)  # wide: id | date | <channel> [| <channel>_q<level> ...]

    print(f"\n{type(model).__name__} | {args.data} | {info['n_steps']} steps x {len(info['channels'])} channel(s) "
          f"| freq={info['freq']} | horizon={horizon} | seq_len={seq_len}")
    if test is not None:
        truth = pf.long_to_wide(test).sort_values(["id", "date"])
        fc = forecast.sort_values(["id", "date"])
        ch = info["channels"]
        metrics = pf.evaluate_model(truth[ch].to_numpy(), fc[ch].to_numpy(),
                                    history=train, seasonal_period=1)
        print("metrics on the held-out horizon: " + ", ".join(f"{k}={v:.4f}" for k, v in metrics.items()))
        if quantiles:
            from pythia.forecasting.evaluate.eval_function import evaluate_quantiles
            q = np.stack([fc[[f"{c}_q{lv:g}" for lv in quantiles]].to_numpy() for c in ch], axis=1)
            qm = evaluate_quantiles(truth[ch].to_numpy(), q, quantiles)
            print("quantile metrics: " + ", ".join(f"{k}={v:.4f}" for k, v in qm.items()))
    print("\nforecast (first rows):")
    print(forecast.head().to_string(index=False))
    if args.save:
        forecast.to_csv(args.save, index=False)
        print(f"\nforecast saved -> {args.save}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
