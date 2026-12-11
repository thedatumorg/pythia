Benchmark
=========

``pythia.bench`` provides two command-line tools on top of the library. They read a bundled dataset
(:doc:`datasets`) or a CSV file, so no configuration files are needed.

pythia-bench: rolling evaluation
--------------------------------

.. code-block:: bash

   pythia-bench --data airpassengers --model naiveseasonal theta ridge dlinear
   pythia-bench --data etth1 --model dlinear patchtst timesfm --horizon 96 192
   pythia-bench --data my_series.csv --model chronos_bolt --horizon 14 --quantiles 0.1,0.5,0.9

For every model and horizon it runs the library's benchmark pipeline: chronological
train / validation / test split (60 / 20 / 20 by default), training, rolling forecasts over every
test window, metrics, and result files. A leaderboard (ranked by MAE) is printed at the end and
saved as ``<output>/leaderboard.csv``.

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Argument
     - Meaning
   * - ``--data``
     - bundled dataset name or CSV path (long, wide or single-column)
   * - ``--model``
     - one or more registry names (``pf.list_models()``)
   * - ``--horizon``
     - one or more forecast horizons (default: the dataset's)
   * - ``--seq-len``
     - look-back length, or a multiple of the horizon if ≤ 5 (default 1.5)
   * - ``--quantiles``
     - comma-separated levels; applied to probabilistic models only
   * - ``--output``
     - results directory (default ``bench_results``)
   * - ``--eval-target``
     - ``test`` (default) or ``val``
   * - ``--model-param`` / ``--eval-param``
     - overrides as ``key=value``, e.g. ``--model-param epochs=20``;
       ``--eval-param extra_metrics=me,rmsse,msis`` adds optional metrics (see :doc:`evaluation`)
   * - ``--seed``, ``--cuda-device``, ``--num-thread``
     - reproducibility and resources
   * - ``--date-col``
     - timestamp column of a CSV input (default ``date``)
   * - ``--log-level``
     - ``DEBUG`` / ``INFO`` (default) / ``WARNING`` / ``ERROR``

Models run with their packaged default hyperparameters (``pf.default_model_config(name)``);
there is no hyperparameter search.

Results are stored as ``<output>/<model>/<dataset>/predlen--<h>/<seed>/`` with metrics in
``eval_metrics/*.json`` and raw forecasts as Parquet. Collect them with Python:

.. code-block:: python

   from pythia.bench import collect_results, format_leaderboard
   df = collect_results("bench_results")
   print(format_leaderboard(df))

pythia-predict: a single forecast
---------------------------------

.. code-block:: bash

   pythia-predict --data airpassengers --model theta                   # hold out last horizon, score it
   pythia-predict --data my_series.csv --model chronos_bolt --future --save forecast.csv

Without ``--future`` the last ``horizon`` steps are held out and the forecast is scored (point
metrics, plus quantile metrics with ``--quantiles``). With ``--future`` the model is fitted on the
whole series and forecasts beyond its end. ``--save`` writes the forecast as CSV.

CSV input
---------

:func:`pythia.bench.read_series` accepts three layouts and checks the data before anything runs:

* **long**: ``date, cols, data`` (optionally ``id``), one row per time step and channel;
* **wide**: ``date`` plus one numeric column per channel (optionally ``id``);
* **single**: ``date`` and one value column.

It verifies that dates parse, the frequency is regular and inferable, values are numeric, there are
no duplicate timestamps, and the series is long enough. Problems raise
:class:`~pythia.bench.SeriesFormatError` with a message that names the offending rows or columns.
