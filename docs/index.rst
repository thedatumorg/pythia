:html_theme.sidebar_secondary.remove:

pythia
======

.. raw:: html

   <section class="px-hero">
     <div class="px-hero-text">
       <p class="px-eyebrow">Time-series forecasting in Python &middot; v0.1 alpha</p>
       <h1>One API.<br><span>100 forecasters.</span></h1>
       <p class="px-lead">Statistical, machine-learning, deep-learning and foundation models with
       <code>fit</code> / <code>predict</code>, point and quantile forecasts, and a benchmark you can
       run from the command line.</p>
       <div class="px-install"><span class="px-prompt">$</span> pip install "pythia[all]==0.1.0a1"</div>
       <div class="px-actions">
         <a class="px-btn px-btn-primary" href="getting_started.html">Get started &rarr;</a>
         <a class="px-btn" href="models/index.html">Browse models</a>
         <a class="px-btn" href="examples/index.html">Examples</a>
       </div>
     </div>
     <div class="px-hero-art"><img class="dark-light" src="_static/hero-forecast.svg" alt="forecast with quantile bands"></div>
   </section>

   <div class="px-stats">
     <div><b>100</b><span>models</span></div>
     <div><b>4</b><span>families</span></div>
     <div><b>30</b><span>metrics</span></div>
     <div><b>2</b><span>CLI tools</span></div>
     <div><b>1</b><span>API</span></div>
   </div>

Same code, any model
--------------------

.. tab-set::

   .. tab-item:: Statistical

      .. code-block:: python

         import pythia.forecasting as pf
         from pythia.datasets import load_airpassengers

         df = load_airpassengers()
         model = pf.create_forecaster("theta", pred_len=12, dataset_config={"frequency": "MS"})
         model.fit(df)
         model.predict(df)

   .. tab-item:: Deep learning

      .. code-block:: python

         model = pf.create_forecaster("patchtst", seq_len=36, pred_len=12, num_features=1,
                                      dataset_config={"frequency": "MS"}, inverse=True)
         model.fit(df)
         preds, trues = model.rolling_predict(df)      # every window of the series

   .. tab-item:: Foundation model

      .. code-block:: python

         model = pf.create_forecaster("timesfm_v2.5", pred_len=12,     # zero-shot
                                      dataset_config={"frequency": "MS"})
         model.fit(df)
         model.predict(df)

   .. tab-item:: Quantiles

      .. code-block:: python

         model = pf.create_forecaster("chronos_bolt", pred_len=12, quantiles=[0.1, 0.5, 0.9],
                                      dataset_config={"frequency": "MS"})
         model.fit(df)
         model.predict(df)          # adds passengers_q0.1 / _q0.5 / _q0.9

         from pythia.forecasting.evaluate.eval_function import evaluate_quantiles
         preds, trues, q = model.rolling_predict(df)
         evaluate_quantiles(trues, q, [0.1, 0.5, 0.9])   # CRPS, WQL, coverage

   .. tab-item:: Command line

      .. code-block:: bash

         pythia-bench --data airpassengers --model naiveseasonal theta ridge dlinear
         pythia-bench --data my_series.csv --model chronos_bolt --horizon 14 --quantiles 0.1,0.5,0.9

Why pythia
----------

.. raw:: html

   <div class="px-features">
     <a href="models/index.html"><b>Every family, one interface</b>
       <span>ARIMA and Theta next to LightGBM, PatchTST, Chronos, TimesFM and Moirai, all created by name.</span></a>
     <a href="evaluation.html"><b>Point and probabilistic</b>
       <span>Quantile forecasts alongside the point forecast, scored with CRPS, WQL and coverage.</span></a>
     <a href="installation.html"><b>Light core, optional extras</b>
       <span>NumPy, pandas, scikit-learn and statsmodels by default; deep and foundation models on demand.</span></a>
     <a href="benchmark.html"><b>Benchmark built in</b>
       <span>Rolling-window evaluation and a leaderboard on bundled data or your own CSV.</span></a>
   </div>

Citation
--------

If pythia helps your research, please cite it:

.. code-block:: bibtex

   @misc{pythia2026,
     title  = {pythia: A Unified Library for Time-Series Forecasting},
     author = {The DATUM Lab},
     year   = {2026},
     url    = {https://github.com/thedatumorg/pythia}
   }

Affiliations
------------

pythia is developed by researchers at:

.. raw:: html

   <div class="px-affiliations">
     <a href="https://www.osu.edu/" title="The Ohio State University">
       <img src="_static/affiliations/osu-seal.svg" alt="The Ohio State University"></a>
     <a href="https://www.auth.gr/en/" title="Aristotle University of Thessaloniki">
       <img class="only-light" src="_static/affiliations/auth-light.png" alt="Aristotle University of Thessaloniki">
       <img class="only-dark" src="_static/affiliations/auth-dark.png" alt="Aristotle University of Thessaloniki"></a>
   </div>

.. toctree::
   :hidden:
   :maxdepth: 2

   installation
   getting_started
   examples/index
   models/index
   evaluation
   benchmark
   datasets
   api
   more
