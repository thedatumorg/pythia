Getting started
===============

Data format
-----------

Forecasters take a pandas DataFrame in **long** format, one row per series, time step and channel:

.. list-table::
   :header-rows: 1

   * - id
     - date
     - cols
     - data
   * - AirPassengers
     - 1949-01-01
     - passengers
     - 112
   * - AirPassengers
     - 1949-02-01
     - passengers
     - 118

**Wide** frames (``id, date`` plus one column per channel) are accepted too;
``pythia.forecasting.long_to_wide`` / ``wide_to_long`` convert between the two, and
``pythia.bench.read_series`` reads and validates CSV files in long, wide or single-column form.
The bundled datasets (:doc:`datasets`) are already in long format.

Fit, predict, evaluate
----------------------

.. code-block:: python

   import pythia.forecasting as pf
   from pythia.datasets import load_airpassengers

   df = load_airpassengers()
   horizon = 12
   cutoff = df.date.drop_duplicates().iloc[-horizon]
   train, test = df[df.date < cutoff], df[df.date >= cutoff]

   model = pf.create_forecaster("arima", pred_len=horizon, dataset_config={"frequency": "MS"})
   model.fit(train)
   forecast = model.predict(train)            # wide: id, date, passengers

   truth = pf.long_to_wide(test)
   pf.evaluate_model(truth[["passengers"]].to_numpy(), forecast[["passengers"]].to_numpy(),
                     history=train, seasonal_period=12)   # mae, mse, ..., mase

Key constructor arguments shared by all forecasters:

* ``pred_len``: forecast horizon; ``seq_len``: look-back window (deep models).
* ``model_config``: hyperparameters (defaults: ``pf.default_model_config(name)``).
* ``dataset_config``: dataset information, notably ``frequency`` (a pandas offset alias).
* ``inverse=True``: return deep-model forecasts in the original units (they normalise internally).
* ``quantiles=[...]``: quantile forecasts for probabilistic models (see below).
* ``verbose``: print progress messages.

Rolling evaluation
------------------

``rolling_predict`` forecasts every window of a series and returns ``(preds, trues)`` with shape
``(n_windows, pred_len, n_channels)``:

.. code-block:: python

   preds, trues = model.rolling_predict(df)
   pf.evaluate_model(trues, preds)

For a full benchmark (train / validation / test split, rolling test windows, result files,
leaderboard) use :doc:`benchmark`.

Quantile forecasts
------------------

.. code-block:: python

   pf.list_models(probabilistic=True)          # all deep-learning models; Chronos, TimesFM, Moirai, TiRex, ...

   fm = pf.create_forecaster("chronos_bolt", pred_len=12, quantiles=[0.1, 0.5, 0.9],
                             dataset_config={"frequency": "MS"})
   fm.fit(train)
   fm.predict(train)                           # adds passengers_q0.1 / _q0.5 / _q0.9
   preds, trues, qpreds = fm.rolling_predict(df)   # qpreds: (n_windows, pred_len, n_channels, 3)

Deep-learning models learn their quantiles with a small head on top of the network, trained with the
pinball loss. By default the head does not change the network itself, so the point forecast is the
same as without ``quantiles``. Training options go in ``model_config``:

.. code-block:: python

   dl = pf.create_forecaster("patchtst", seq_len=96, pred_len=24, quantiles=[0.1, 0.5, 0.9],
                             model_config={
                                 "loss": "mse",                    # point loss: mse, mae, huber, smooth_l1
                                 "quantile_loss": "pinball",
                                 "quantile_loss_weight": 1.0,
                                 "quantile_head": {"learning_rate": 1e-3,
                                                   "mode": "detach"},  # "joint": also trains the network
                             })

Keys left out of ``model_config`` keep their packaged defaults.

See :doc:`evaluation` for the quantile metrics.

Finding a model
---------------

.. code-block:: python

   pf.list_models()                                   # all registry names
   pf.list_models(family="deep_learning", multivariate=True)
   pf.models_table()                                  # capabilities and dependencies
   pf.get_model_cls("timesfm_v2.5")                   # aliases resolve to the same class

Logging
-------

pythia is silent by default (library convention). ``pf.enable_console_logging()`` prints
progress in a benchmark-style format; per model, ``verbose=False`` silences it.
