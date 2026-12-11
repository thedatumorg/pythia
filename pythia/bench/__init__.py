"""pythia.bench — command-line benchmarking on top of :mod:`pythia.forecasting`.

* ``pythia-bench`` (:mod:`pythia.bench.run_rolling`): rolling-window evaluation of one or
  more models through the library's benchmark pipeline, plus a leaderboard.
* ``pythia-predict`` (:mod:`pythia.bench.run_predict`): fit and forecast a single window.
* :mod:`pythia.bench.data_io`: read and validate long / wide / single-column CSV input.
"""
from .data_io import SeriesFormatError, detect_format, normalize_freq, read_series  # noqa: F401
from .leaderboard import collect_results, format_leaderboard  # noqa: F401
