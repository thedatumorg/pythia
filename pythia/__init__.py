"""pythia: a time-series forecasting library.

Statistical, machine-learning, deep-learning and foundation-model forecasters
behind one scikit-learn-style API (``fit`` / ``predict`` / ``rolling_predict``).
See :mod:`pythia.forecasting`.
"""
import logging as _logging
from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("pythia")
except PackageNotFoundError:  # running from a source checkout
    __version__ = "0.0.0.dev0"

# Library convention: emit no log output unless the application configures logging
# (e.g. pythia.forecasting.utils.logger.enable_console_logging()).
_logging.getLogger(__name__).addHandler(_logging.NullHandler())

__all__ = ["__version__"]
