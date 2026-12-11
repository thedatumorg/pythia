API reference
=============

Model registry
--------------

.. currentmodule:: pythia.forecasting

.. autofunction:: create_forecaster
.. autofunction:: list_models
.. autofunction:: models_table
.. autofunction:: get_model_cls
.. autofunction:: default_model_config
.. autofunction:: get_model_family
.. autofunction:: unavailable_models

Forecaster base class
---------------------

.. autoclass:: pythia.forecasting.forecaster.base.BaseForecaster
   :members: fit, predict, rolling_predict, get_params, set_params, clone, get_class_tags, get_class_tag, get_tags, get_tag, set_tags
   :show-inheritance:

Evaluation
----------

.. autofunction:: pythia.forecasting.evaluate.eval_function.evaluate_model
.. autofunction:: pythia.forecasting.evaluate.eval_function.evaluate_quantiles
.. autofunction:: pythia.forecasting.evaluate.metrics.mase_denominators

Data utilities
--------------

.. autofunction:: pythia.forecasting.long_to_wide
.. autofunction:: pythia.forecasting.wide_to_long

Logging
-------

.. autofunction:: pythia.forecasting.enable_console_logging

Datasets
--------

.. automodule:: pythia.datasets
   :members: list_datasets, load_dataset

Benchmark tools
---------------

.. autofunction:: pythia.bench.read_series
.. autoexception:: pythia.bench.SeriesFormatError
.. autofunction:: pythia.bench.collect_results
.. autofunction:: pythia.bench.format_leaderboard
