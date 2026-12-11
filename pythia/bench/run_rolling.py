"""pythia-bench: rolling-window benchmark of one or more forecasters on a dataset.

Runs the library's benchmark pipeline (``pythia.forecasting.pipeline.run_pipeline``)
end to end: data preparation, chronological train/val/test split, training,
rolling evaluation over the test windows, metrics, and result files; then prints a
leaderboard.

Examples::

    pythia-bench --data airpassengers --model arima ridge dlinear
    pythia-bench --data my_series.csv --model chronos_bolt --horizon 24 --quantiles 0.1,0.5,0.9
    python -m pythia.bench.run_rolling --data etth1 --model timesfm --horizon 96

``--data`` is a bundled dataset name (see ``pythia.datasets.list_datasets()``) or a
CSV file in long, wide or single-column format (see :mod:`pythia.bench.data_io`).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path


def _parse_args(argv=None):
    p = argparse.ArgumentParser(prog="pythia-bench", description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True, help="bundled dataset name or path to a CSV file")
    p.add_argument("--model", nargs="+", required=True, help="one or more registry names, e.g. arima dlinear")
    p.add_argument("--horizon", type=int, nargs="+", help="forecast horizon(s); default: dataset default")
    p.add_argument("--seq-len", type=float, help="look-back length, or a ratio of the horizon if <= 5 (default 1.5)")
    p.add_argument("--output", default="bench_results", help="results directory (default: bench_results)")
    p.add_argument("--quantiles", help="comma-separated levels, e.g. 0.1,0.5,0.9 (probabilistic models only)")
    p.add_argument("--eval-target", default="test", choices=["test", "val"])
    p.add_argument("--seed", type=int, default=2025)
    p.add_argument("--cuda-device", default="0")
    p.add_argument("--num-thread", type=int, default=10)
    p.add_argument("--date-col", default="date", help="timestamp column of a CSV input")
    p.add_argument("--model-param", nargs="+", default=[], help="model overrides: key=value")
    p.add_argument("--eval-param", nargs="+", default=[], help="evaluation overrides: key=value")
    p.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return p.parse_args(argv)


def _set_resources(cuda_device: str, num_thread: int):
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", str(cuda_device))
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(var, str(num_thread))


def prepare_workspace(data: str, out_dir: Path, date_col: str = "date"):
    """Write the data and a config directory the pipeline can read; return (name, config_dir, meta)."""
    import pandas as pd

    from pythia import datasets
    from pythia.bench.data_io import normalize_freq, read_series

    work = out_dir / "_workspace"
    if work.exists():
        shutil.rmtree(work)
    if data.lower() in datasets.DATASETS:
        name = data.lower()
        meta = dict(datasets.DATASETS[name])
        long, info = read_series(datasets.load_dataset(name), name=name)
        info["freq"] = normalize_freq(meta["freq"])
    else:
        long, info = read_series(data, date_col=date_col)
        name = Path(data).stem
        meta = {"horizon": None, "seq_len": None}

    data_dir = work / "data" / name
    data_dir.mkdir(parents=True)
    for sid, g in long.groupby("id"):  # the pipeline reads one CSV per series id
        g[["date", "data", "cols"]].to_csv(data_dir / f"{sid}.csv", index=False)

    import pythia.forecasting as pf
    cfg_src = Path(pf.__file__).parent / "configs"
    cfg_dir = work / "configs"
    shutil.copytree(cfg_src, cfg_dir)
    entry = {"dataset": name, "target": "data", "frequency": info["freq"], "path": str(data_dir),
             "isUnivariate": len(info["channels"]) == 1, "numOfSeries": info["n_series"],
             "category": "custom", "sequence_length": 1.5, "horizon": meta.get("horizon") or 12}
    ds_path = cfg_dir / "dataset_config.json"
    configs = [c for c in json.load(open(ds_path)) if str(c.get("dataset", "")).lower() != name.lower()]
    json.dump(configs + [entry], open(ds_path, "w"), indent=2)
    return name, cfg_dir, {**meta, **info}


def _parse_kv(items):
    from pythia.forecasting.pipeline.run_pipeline import parse_params_to_dict
    return parse_params_to_dict(items) if items else {}


def main(argv=None) -> int:
    args = _parse_args(argv)
    _set_resources(args.cuda_device, args.num_thread)

    import pythia.forecasting as pf
    from pythia.bench.leaderboard import collect_results, format_leaderboard
    from pythia.forecasting.pipeline.run_pipeline import run_forecasting
    from pythia.forecasting.utils.logger import blank_line, progress_bar

    pf.enable_console_logging(level=args.log_level)
    logger = __import__("logging").getLogger("pythia.forecasting.main")

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    name, cfg_dir, meta = prepare_workspace(args.data, out_dir, args.date_col)
    horizons = args.horizon or [meta.get("horizon") or 12]
    logger.info(f"{name}: {meta['n_series']} series x {len(meta['channels'])} channel(s), "
                f">= {meta['n_steps']} steps, freq={meta['freq']}", extra={"tag": "data-meta"})

    eval_overrides = _parse_kv(args.eval_param)
    model_overrides = _parse_kv(args.model_param)
    dataset_overrides_base = {} if args.seq_len is None else {"sequence_length": args.seq_len}

    runs = [(m, h) for m in args.model for h in horizons]
    for i, (model, horizon) in enumerate(runs, 1):
        blank_line()
        logger.info(f"▶ run {i}/{len(runs)} {progress_bar(i, len(runs))} | {model} | horizon={horizon}",
                    extra={"tag": "hp-search"})
        run_eval = dict(eval_overrides)
        if args.quantiles:
            if pf.get_model_cls(model).get_class_tag("capability:probabilistic"):
                run_eval["quantiles"] = args.quantiles
            else:
                logger.info(f"{model} has no quantile forecasts; evaluating point forecasts only",
                            extra={"tag": "eval-config"})
        run_forecasting(
            dataset_name=name, model_name=model, dataset_path=None, output_dir=str(out_dir),
            dataset_overrides={**dataset_overrides_base, "horizon": horizon},
            model_overrides=dict(model_overrides), eval_overrides=run_eval,
            ERROR_PATH=str(out_dir / "errors.csv"), EVAL_TYPE="rolling", SEED=args.seed,
            CUDA_DEVICE=args.cuda_device, NUM_THREAD=args.num_thread, CONFIG_DIR=str(cfg_dir),
            PIPELINE_STRATEGY="single", EVAL_TARGET=args.eval_target, CONFIG_ID=f"predlen--{horizon}",
        )

    table = collect_results(out_dir)
    if table.empty:
        logger.warning(f"no results were produced; see {out_dir / 'errors.csv'}", extra={"tag": "done"})
        return 1
    table.to_csv(out_dir / "leaderboard.csv", index=False)
    blank_line()
    print(format_leaderboard(table))
    logger.info(f"leaderboard -> {out_dir / 'leaderboard.csv'}", extra={"tag": "output"})
    failed = sorted(set(args.model) - set(table["model"].astype(str)))
    if failed:
        logger.error(f"no results for {', '.join(failed)}; see {out_dir / 'errors.csv'}", extra={"tag": "done"})
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
