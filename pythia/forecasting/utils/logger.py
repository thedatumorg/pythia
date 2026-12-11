"""Logging helpers for the forecasting package.

The library itself never configures logging: every module logs through
``logging.getLogger(__name__)`` and the package root logger carries only a
``NullHandler`` (standard practice for libraries). Applications such as
``main.py`` opt in to console output with :func:`enable_console_logging`.

Log line format::

    2026-11-28 10:15:02 | 🚀 [pythia] | INFO  | [train] message

The icon and name come from ``_meta``; the ``[category]`` tag is either given
explicitly (``extra={"tag": ...}``: data-config, data-meta, model-config,
eval-config, train, test, metric, output, done, hp-search) or derived from the
module that logged the record.
"""
import logging
import os
import sys

from .._meta import LIBRARY_ICON, LIBRARY_NAME

PACKAGE_LOGGER_NAME = __name__.rsplit(".", 2)[0]  # top-level package name, whatever it is called

_CONSOLE_HANDLER_NAME = "forecasting-console"

# first sub-package of the logging module -> component tag shown in [brackets]
_COMPONENTS = {
    "pipeline": "pipeline",
    "forecaster": "model",
    "models": "model",
    "layers": "model",
    "data": "data",
    "evaluate": "metric",
    "utils": "utils",
    "backends": "pipeline",
    "main": "main",
}
_LEVEL_NAMES = {"WARNING": "WARN", "CRITICAL": "CRIT"}

DEFAULT_FORMAT = "%(asctime)s | %(library)s | %(levelshort)-5s | [%(component)s] %(message)s"
DEFAULT_DATEFMT = "%Y-%m-%d %H:%M:%S"


class LibraryFormatter(logging.Formatter):
    """Formatter adding the library name, a short level name, and a component tag."""

    def __init__(self, fmt=DEFAULT_FORMAT, datefmt=DEFAULT_DATEFMT):
        super().__init__(fmt=fmt, datefmt=datefmt)

    def format(self, record):
        icon = "" if os.environ.get("PYTHIA_NO_ICON") else LIBRARY_ICON
        record.library = f"{icon} [{LIBRARY_NAME}]" if icon else f"[{LIBRARY_NAME}]"
        if isinstance(record.msg, str):
            record.msg = record.msg.strip("\n")  # one record = one block, no stray blank lines
        record.levelshort = _LEVEL_NAMES.get(record.levelname, record.levelname)
        parts = record.name.split(".")
        prefix = PACKAGE_LOGGER_NAME.split(".")
        sub = parts[len(prefix)] if parts[:len(prefix)] == prefix and len(parts) > len(prefix) else parts[0]
        # an explicit category (logger.info(..., extra={"tag": "train"})) wins over the module-derived one
        record.component = getattr(record, "tag", None) or _COMPONENTS.get(sub, sub)
        return super().format(record)


def get_package_logger() -> logging.Logger:
    """Return the root logger of this package."""
    return logging.getLogger(PACKAGE_LOGGER_NAME)


def make_handler(stream=None, fmt=DEFAULT_FORMAT) -> logging.Handler:
    """A stream handler using :class:`LibraryFormatter`."""
    handler = logging.StreamHandler(stream if stream is not None else sys.stdout)
    handler.setFormatter(LibraryFormatter(fmt))
    return handler


def enable_console_logging(level=logging.INFO, fmt=DEFAULT_FORMAT, stream=None) -> logging.Logger:
    """Send this package's log records to the console.

    Only the package logger is configured; third-party loggers (lightning,
    autogluon, transformers, ...) are left untouched.

    Parameters
    ----------
    level : int or str, default=logging.INFO
        Minimum level to emit, e.g. ``logging.DEBUG`` or ``"WARNING"``.
    fmt : str, default=DEFAULT_FORMAT
        Format string; may use ``%(library)s``, ``%(levelshort)s`` and ``%(component)s``
        besides the standard :class:`logging.LogRecord` attributes.
    stream : file-like, optional
        Output stream. Defaults to ``sys.stdout``.

    Returns
    -------
    logging.Logger
        The configured package logger.
    """
    logger = get_package_logger()
    for h in list(logger.handlers):
        if h.get_name() == _CONSOLE_HANDLER_NAME:
            logger.removeHandler(h)
    handler = make_handler(stream, fmt)
    handler.set_name(_CONSOLE_HANDLER_NAME)
    logger.addHandler(handler)
    logger.setLevel(level)
    logger.propagate = False
    return logger


def progress_bar(done: int, total: int, width: int = 10) -> str:
    """Text progress bar for log lines, e.g. ``[███░░░░░░░] 30%`` (safe in log files, unlike tqdm)."""
    frac = 0.0 if not total else min(max(done / total, 0.0), 1.0)
    filled = int(round(frac * width))
    return f"[{'█' * filled}{'░' * (width - filled)}] {frac * 100:3.0f}%"


def blank_line() -> None:
    """Write an empty line to this package's console handler (visual separator between runs)."""
    for h in get_package_logger().handlers:
        if h.get_name() == _CONSOLE_HANDLER_NAME and hasattr(h, "stream"):
            h.stream.write("\n")
            h.flush()


def set_verbosity(level) -> None:
    """Change the minimum level of this package's log output (e.g. ``"WARNING"`` to silence info)."""
    get_package_logger().setLevel(level)
