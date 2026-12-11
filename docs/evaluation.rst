Evaluation
==========

pythia provides 30 evaluation metrics for point and quantile forecasts. Metric definitions live in
:mod:`pythia.forecasting.evaluate.metrics`; two entry points compute
them on arrays of shape ``(N, C)`` or ``(n_windows, pred_len, n_channels)``.

Point forecasts
---------------

.. code-block:: python

   import pythia.forecasting as pf

   pf.evaluate_model(trues, preds)                                   # default metrics
   pf.evaluate_model(trues, preds, selected_metrics=["mae", "smape"])
   pf.evaluate_model(trues, preds, history=train, seasonal_period=12)   # adds MASE

.. list-table::
   :header-rows: 1
   :widths: 15 85

   * - Name
     - Definition
   * - ``mae`` / ``mse`` / ``rmse``
     - mean absolute / squared error, root mean squared error
   * - ``mape``
     - mean absolute percentage error
   * - ``smape``
     - symmetric MAPE, :math:`\frac{2|y-\hat y|}{|y|+|\hat y|}` averaged
   * - ``msmape``
     - modified sMAPE with an :math:`\epsilon` floor in the denominator (robust near zero)
   * - ``wape``
     - :math:`\sum|y-\hat y| / \sum|y|`
   * - ``r2``
     - coefficient of determination
   * - ``rmsle``
     - root mean squared log error (negative values are clipped)
   * - ``mase``
     - MAE scaled by the in-sample seasonal-naive MAE of each channel
   * - ``wql``
     - 0.5-quantile loss of a point forecast (equals ``wape``; not a default)
   * - ``me``
     - mean error (bias) :math:`\frac{1}{n}\sum(\hat y - y)`; positive = over-forecasting
   * - ``medae``
     - median absolute error (robust to outliers)
   * - ``nrmse``
     - RMSE divided by :math:`\frac{1}{n}\sum|y|` (scale-free); other scales with
       ``metric_kwargs={"nrmse": {"normalization": "sd" | "iqr" | "range"}}``
   * - ``maape``
     - mean arctangent absolute percentage error, :math:`\frac{1}{n}\sum\arctan|\frac{y-\hat y}{y}|`
       (bounded by :math:`\pi/2`, defined at :math:`y=0`)
   * - ``rmsse``
     - root mean squared scaled error (M5): per channel :math:`\sqrt{\mathrm{MSE}/s^2}` with
       :math:`s^2 = \frac{1}{T-m}\sum_t (y_t - y_{t-m})^2`, averaged over channels
   * - ``mspe`` / ``rmspe``
     - mean squared percentage error :math:`\frac{1}{n}\sum(\frac{y-\hat y}{y})^2` / its root
   * - ``ope``
     - overall percentage error :math:`|\sum(y-\hat y)| / |\sum y|` (aggregate bias)
   * - ``marre``
     - mean absolute ranged relative error, :math:`|y-\hat y| / (\max y - \min y)` per channel
   * - ``autc``
     - area under the tolerance curve: share of points whose ranged error is at most
       :math:`\tau`, averaged over :math:`\tau \in [0, 1]` (1 = perfect)
   * - ``asym_error``
     - mean asymmetric error, :math:`e = y-\hat y`: squared if :math:`e \le 0`, absolute
       otherwise (sktime defaults; thresholds, functions and penalties via ``metric_kwargs``)
   * - ``linex``
     - mean LinEx loss :math:`b(e^{ae} - ae - 1)`, :math:`a=b=1` by default (scale-dependent)
   * - ``corr``
     - Pearson correlation of forecast and ground truth, averaged over channels
   * - ``da``
     - directional accuracy: share of steps where :math:`\hat y` moves in the same direction as
       :math:`y` (within each window)
   * - ``dtw``
     - dynamic time warping distance (shape error tolerant to time shifts):
       :math:`\sqrt{\min_\pi \sum_{(i,j)\in\pi}(y_i-\hat y_j)^2}` per window and channel, averaged
   * - ``tdi``
     - temporal distortion index (DILATE): :math:`\sum_{(i,j)\in\pi^*}(i-j)^2 / H^2` along the
       optimal DTW path, 0 = no time shift. ``dtw`` / ``tdi`` cost :math:`O(H^2)` per window

Relative to a benchmark forecast (``evaluate_model(..., benchmark=naive_preds)``, same shape as the
predictions):

.. list-table::
   :header-rows: 1
   :widths: 15 85

   * - Name
     - Definition
   * - ``mrae`` / ``gmrae``
     - mean / geometric mean of :math:`|y-\hat y| / |y-\hat y^{b}|`
   * - ``theil_u2``
     - :math:`\mathrm{RMSE}(\hat y) / \mathrm{RMSE}(\hat y^{b})`; Theil's U2 with the naive benchmark
   * - ``owa``
     - overall weighted average (M4): :math:`\frac12(\frac{\mathrm{sMAPE}}{\mathrm{sMAPE}^b} +
       \frac{\mathrm{MASE}}{\mathrm{MASE}^b})`; also needs ``mase_scale`` or ``history``

The defaults are ``mae, mse, rmse, mape, smape, msmape, wape, r2, rmsle``; the others are
computed only when listed in ``selected_metrics``. ``mase`` is added when
``mase_scale`` (one denominator per channel) or ``history`` is given. With ``history``, the
denominators are :math:`\frac{1}{T-m}\sum_t |y_t - y_{t-m}|` per channel, with
``seasonal_period`` :math:`m` (default 1), computed by
:func:`~pythia.forecasting.evaluate.metrics.mase_denominators`.

Quantile forecasts
------------------

.. code-block:: python

   from pythia.forecasting.evaluate.eval_function import evaluate_quantiles

   preds, trues, qpreds = model.rolling_predict(df)       # qpreds: (..., C, Q)
   evaluate_quantiles(trues, qpreds, [0.1, 0.5, 0.9])

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - Name
     - Definition
   * - ``crps``
     - quantile-based CRPS approximation: mean over the levels of twice the pinball loss, in data
       units (as in GluonTS / GIFT-Eval / fev)
   * - ``wql``
     - mean weighted quantile loss: the same sum divided by :math:`\sum|y|` (scale-free)
   * - ``coverage``
     - share of observations inside [lowest, highest] quantile
   * - ``interval_width``
     - mean width of that interval
   * - ``nominal_coverage``
     - the interval's target coverage (highest minus lowest level)
   * - ``msis``
     - mean scaled interval score of the outermost interval (M4), scaled by the seasonal-naive MAE;
       on request: ``evaluate_quantiles(..., selected_metrics=[..., "msis"], history=train)``
   * - ``interval_score``
     - the same interval (Winkler) score unscaled, in data units (on request)
   * - ``incs``
     - interval non-conformity score :math:`\max(l - y, y - u)`, negative inside (on request)
   * - ``interval_violation``
     - mean distance of :math:`y` outside the interval, 0 inside (on request)
   * - ``calibration_error``
     - mean over the levels :math:`a` of :math:`|\mathrm{share}(y \le \hat q_a) - a|`: the area
       between the calibration curve and the diagonal (on request)

In the benchmark pipeline both sets are written to ``eval_metrics/*.json`` for every run; the
optional metrics are added with ``--eval-param extra_metrics=me,medae,nrmse,maape,rmsse,msis`` (any
optional point or quantile metric; the benchmark-relative ones need a benchmark forecast and are
not available there).
