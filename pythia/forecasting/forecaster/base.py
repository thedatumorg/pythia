import contextlib
import copy
import functools
import inspect
import logging
import sys
from typing import Callable, Dict, Any, Tuple, Union
from abc import ABC, abstractmethod

import numpy as np
import pandas as pd

_REGISTRY: Dict[str, type] = {}
_ALIASES: Dict[str, str] = {}

def _canon(name: str) -> str:
    """canonicalize: lowercase and remove '-', '_', and spaces"""
    s = name.strip().lower()
    return s.replace("-", "").replace("_", "").replace(" ", "")

def register(name: str, *aliases: str) -> Callable[[type], type]:
    def _decorator(cls: type) -> type:
        key = _canon(name)
        if key in _REGISTRY:
            raise ValueError(f"Duplicate model name: {name}")
        _REGISTRY[key] = cls
        cls._registered_name = key  # used to look up the model's packaged config (configs/model_config.json)
        # record alias -> canonical key
        for a in aliases:
            _ALIASES[_canon(a)] = key
        # also map the canonical spelling to itself (helps debugging)
        _ALIASES[key] = key
        return cls
    return _decorator

_PACKAGED_CONFIGS = None


def packaged_model_config(name: str) -> Dict[str, Any]:
    """The default hyperparameters of model ``name`` in ``configs/model_config.json`` ({} if not listed).

    Where the file lists a search grid (``{"__grid__": [...]}``) the first value is used.
    """
    global _PACKAGED_CONFIGS
    if _PACKAGED_CONFIGS is None:
        import json
        from pathlib import Path
        with open(Path(__file__).resolve().parent.parent / "configs" / "model_config.json") as f:
            _PACKAGED_CONFIGS = json.load(f)
    from ..data.data_utils import find_model_config
    try:
        cfg = find_model_config(name, _PACKAGED_CONFIGS)
    except ValueError:
        return {}
    return {k: copy.deepcopy(v["__grid__"][0] if isinstance(v, dict) and "__grid__" in v else v)
            for k, v in cfg.items()}


def resolve_alias(model_name: str) -> str:
    """Canonical registry key for a model name or alias (e.g. 'timesfm_25' -> 'timesfm')."""
    key = _canon(model_name)
    return _ALIASES.get(key, key)


def get_model_cls(model_name: str) -> type:
    key = _canon(model_name)
    # resolve alias to canonical registry key
    key = _ALIASES.get(key, key)
    try:
        return _REGISTRY[key]
    except KeyError:
        avail = ", ".join(sorted(_REGISTRY.keys()))
        raise ValueError(f"Unknown model: {model_name}. Available (canonical): {avail}")


class NotFittedError(ValueError, AttributeError):
    """Raised when ``predict``/``rolling_predict`` is called before ``fit``.

    Inherits from both ``ValueError`` and ``AttributeError`` (like scikit-learn's
    ``NotFittedError``) so existing ``except`` clauses keep working.
    """


_WRAPPED_FLAG = "__forecaster_contract_wrapped__"
_DATA_ARG_NAMES = ("data_df", "context_df")
_REQUIRED_COLUMNS = ("id", "date")


def _first_data_arg(args, kwargs):
    if args:
        return args[0]
    for name in _DATA_ARG_NAMES:
        if name in kwargs:
            return kwargs[name]
    return None


def _validate_data_df(owner, method: str, df) -> None:
    """Cheap structural checks on the input frame; only rejects inputs that cannot work."""
    if df is None:
        return
    if not isinstance(df, pd.DataFrame):
        raise TypeError(
            f"{type(owner).__name__}.{method}() expects a pandas DataFrame "
            f"(long: id|date|cols|data, or wide: id|date|<feature columns>), got {type(df).__name__}."
        )
    if df.empty:
        raise ValueError(f"{type(owner).__name__}.{method}() received an empty DataFrame.")
    missing = [c for c in _REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(
            f"{type(owner).__name__}.{method}() input is missing required column(s) {missing}; "
            f"got columns {list(df.columns)}."
        )


_PACKAGE_LOGGER = logging.getLogger(__name__.rsplit(".", 2)[0])  # root logger of this package
_VERBOSITY_DEPTH = [0]


@contextlib.contextmanager
def _verbosity(verbose):
    """Apply a forecaster's ``verbose`` flag to this package's log output for one API call.

    * ``verbose=False``: info messages are suppressed (warnings and errors still show).
    * ``verbose=True``: messages go wherever the application configured logging; if it
      configured nothing, they are printed to stdout for the duration of the call
      (the behaviour of the former ``print`` statements).
    Nested calls (e.g. ``fit`` calling ``rolling_predict``) follow the outermost call.
    """
    if _VERBOSITY_DEPTH[0]:
        yield
        return
    _VERBOSITY_DEPTH[0] += 1
    logger = _PACKAGE_LOGGER
    previous_level = logger.level
    temp_handler = None
    try:
        if not verbose:
            logger.setLevel(logging.WARNING)
        else:
            configured = any(not isinstance(h, logging.NullHandler) for h in logger.handlers) \
                or bool(logging.getLogger().handlers)
            if not configured:
                from ..utils.logger import make_handler
                temp_handler = make_handler(sys.stdout)
                logger.addHandler(temp_handler)
                if logger.level == logging.NOTSET or logger.level > logging.INFO:
                    logger.setLevel(logging.INFO)
        yield
    finally:
        if temp_handler is not None:
            logger.removeHandler(temp_handler)
        logger.setLevel(previous_level)
        _VERBOSITY_DEPTH[0] -= 1


def _check_quantiles(cls, quantiles):
    """Validate the ``quantiles`` constructor argument (None = point forecasts only)."""
    if quantiles is None:
        return None
    q = sorted({float(x) for x in quantiles})
    if not q or not all(0.0 < x < 1.0 for x in q):
        raise ValueError(f"quantiles must be values strictly between 0 and 1, got {quantiles!r}")
    if not cls.get_class_tag("capability:probabilistic"):
        raise ValueError(f"{cls.__name__} does not support quantile forecasts "
                         f"(capability:probabilistic is False); create it without `quantiles`.")
    return q


def _wrap_init(init):
    sig = inspect.signature(init)
    var_kw = next((n for n, p in sig.parameters.items() if p.kind is inspect.Parameter.VAR_KEYWORD), None)

    @functools.wraps(init)
    def __init__(self, *args, **kwargs):
        if "_init_params" in self.__dict__:  # inner super().__init__() call: already recorded
            return init(self, *args, **kwargs)
        # `quantiles` is handled here for every forecaster (subclass signatures need not declare it)
        quantiles = kwargs.pop("quantiles", None)
        self.__dict__["quantiles"] = _check_quantiles(type(self), quantiles)
        try:
            bound = sig.bind(self, *args, **kwargs)
        except TypeError:
            self.__dict__["_init_params"] = dict(kwargs)
            return init(self, *args, **kwargs)  # let the real __init__ raise its own error
        if "dataset_config" in sig.parameters and bound.arguments.get("dataset_config") is None:
            # many forecasters call dataset_config.get(...) directly; None means "no dataset info"
            bound.arguments["dataset_config"] = {}
        full = sig.bind(*bound.args, **bound.kwargs)
        full.apply_defaults()
        params = {k: v for k, v in full.arguments.items() if k != "self"}
        seq_len, label_len = params.get("seq_len"), params.get("label_len")
        if (isinstance(seq_len, int) and isinstance(label_len, int) and label_len > seq_len
                and type(self).get_class_tag("requires_torch")):
            raise ValueError(f"label_len ({label_len}) must not exceed seq_len ({seq_len}): the decoder "
                             "start segment is taken from the end of the look-back window.")
        if var_kw in params:
            params.update(params.pop(var_kw))
        params["quantiles"] = self.__dict__["quantiles"]
        try:
            self.__dict__["_init_params"] = copy.deepcopy(params)
        except Exception:
            self.__dict__["_init_params"] = dict(params)
        with _verbosity(params.get("verbose", True)):
            return init(*bound.args, **bound.kwargs)

    setattr(__init__, _WRAPPED_FLAG, True)
    return __init__


def _wrap_fit(fit):
    @functools.wraps(fit)
    def fit_wrapper(self, *args, **kwargs):
        _validate_data_df(self, "fit", _first_data_arg(args, kwargs))
        self.__dict__["_fit_depth"] = self.__dict__.get("_fit_depth", 0) + 1
        try:
            with _verbosity(self.__dict__.get("verbose", True)):
                out = fit(self, *args, **kwargs)
        finally:
            self.__dict__["_fit_depth"] -= 1
        self.__dict__["_is_fitted"] = True
        return out
    setattr(fit_wrapper, _WRAPPED_FLAG, True)
    return fit_wrapper


def _wrap_predict(method, name):
    @functools.wraps(method)
    def predict_wrapper(self, *args, **kwargs):
        if not self.__dict__.get("_is_fitted", False) and not self.__dict__.get("_fit_depth", 0):
            raise NotFittedError(
                f"This {type(self).__name__} instance is not fitted yet. Call fit() before {name}()."
            )
        _validate_data_df(self, name, _first_data_arg(args, kwargs))
        with _verbosity(self.__dict__.get("verbose", True)):
            return method(self, *args, **kwargs)
    setattr(predict_wrapper, _WRAPPED_FLAG, True)
    return predict_wrapper


class BaseForecaster(ABC):
    """
    Abstract base class for all forecasters (DL or statistical).

    Expected dataframe format:
        id | date | data | cols

    Tags
    ----
    Every forecaster class carries a ``_tags`` dict describing what it is and
    what it can do (in the spirit of sktime's estimator tags). Tags are
    inherited and merged along the MRO, so a family base sets the family-wide
    values and a concrete model only overrides what differs. Read them with
    :meth:`get_class_tags` / :meth:`get_class_tag` (on the class) or
    :meth:`get_tags` / :meth:`get_tag` (on an instance).

    family : {"statistical", "machine_learning", "deep_learning", "foundation_model"}
        Model family.
    capability:univariate : bool
        Accepts single-channel series.
    capability:multivariate : bool
        Accepts multi-channel series (possibly modelled channel-by-channel).
    capability:probabilistic : bool
        Supports quantile forecasts: construct with ``quantiles=[...]`` and
        ``predict`` adds quantile columns, ``rolling_predict(return_type="array")``
        returns ``(preds, trues, quantile_preds)`` with quantile_preds of shape
        (n_windows, pred_len, n_channels, n_quantiles).
    capability:exogenous : bool
        Accepts exogenous covariates through the public API.
    pretrained : bool
        Starts from pretrained weights (foundation models).
    requires_torch : bool
        Needs PyTorch at runtime.
    python_dependencies : list of str
        Extra third-party packages (pip names) needed beyond the core stack.
    """

    _tags: Dict[str, Any] = {
        "family": None,
        "capability:univariate": True,
        "capability:multivariate": True,
        "capability:probabilistic": False,
        "capability:exogenous": False,
        "pretrained": False,
        "requires_torch": False,
        "python_dependencies": [],
    }

    # -------------------------
    # tags
    # -------------------------
    # tags whose values accumulate along the MRO instead of being overridden
    _ACCUMULATING_TAGS = ("python_dependencies",)

    @classmethod
    def get_class_tags(cls) -> Dict[str, Any]:
        """Return the tags of this class, merged along the MRO.

        Subclass values override base-class values, except for
        ``python_dependencies``, which is the union over the MRO (a model needs
        its family's packages plus its own).
        """
        tags: Dict[str, Any] = {}
        accumulated: Dict[str, list] = {k: [] for k in cls._ACCUMULATING_TAGS}
        for klass in reversed(cls.__mro__):
            own = klass.__dict__.get("_tags", {})
            tags.update(own)
            for k in accumulated:
                for dep in own.get(k, []):
                    if dep not in accumulated[k]:
                        accumulated[k].append(dep)
        tags.update(accumulated)
        return tags

    @classmethod
    def get_class_tag(cls, name: str, default: Any = None) -> Any:
        """Return the value of tag ``name`` of this class, or ``default`` if unset."""
        return cls.get_class_tags().get(name, default)

    def get_tags(self) -> Dict[str, Any]:
        """Return the tags of this instance (class tags plus instance overrides)."""
        tags = self.get_class_tags()
        tags.update(self.__dict__.get("_tags_dynamic", {}))
        return tags

    def get_tag(self, name: str, default: Any = None) -> Any:
        """Return the value of tag ``name`` of this instance, or ``default`` if unset."""
        return self.get_tags().get(name, default)

    def set_tags(self, **tags: Any) -> "BaseForecaster":
        """Override tags on this instance only (e.g. capabilities that depend on params)."""
        self.__dict__.setdefault("_tags_dynamic", {}).update(tags)
        return self

    # -------------------------
    # contract enforcement
    # -------------------------
    def __init_subclass__(cls, **kwargs):
        """Wrap the public API of every subclass once.

        * ``__init__`` records the constructor arguments (see :meth:`get_params`)
          and maps ``dataset_config=None`` to ``{}``.
        * ``fit`` validates its input frame and marks the instance as fitted.
        * ``predict`` / ``rolling_predict`` raise :class:`NotFittedError` before
          ``fit`` and validate their input frame.

        The *resolved* attribute is wrapped (not only ``cls.__dict__``), so methods
        inherited from mixins are covered too; already-wrapped functions are skipped.
        """
        super().__init_subclass__(**kwargs)
        wrappers = {
            "__init__": _wrap_init,
            "fit": _wrap_fit,
            "predict": lambda f: _wrap_predict(f, "predict"),
            "rolling_predict": lambda f: _wrap_predict(f, "rolling_predict"),
        }
        for name, wrap in wrappers.items():
            func = getattr(cls, name, None)
            if func is None or getattr(func, _WRAPPED_FLAG, False) or getattr(func, "__isabstractmethod__", False):
                continue
            setattr(cls, name, wrap(func))

    @property
    def is_fitted(self) -> bool:
        """Whether :meth:`fit` has completed on this instance."""
        return bool(self.__dict__.get("_is_fitted", False))

    def check_is_fitted(self) -> None:
        """Raise :class:`NotFittedError` if :meth:`fit` has not been called yet."""
        if not self.is_fitted:
            raise NotFittedError(f"This {type(self).__name__} instance is not fitted yet. Call fit() first.")

    # -------------------------
    # parameters (scikit-learn style)
    # -------------------------
    def get_params(self, deep: bool = False) -> Dict[str, Any]:
        """Return the constructor arguments this instance was created with.

        Values are a deep copy taken *before* ``__init__`` ran, so in-place edits
        that ``__init__`` makes to ``model_config`` are not reflected here.
        ``deep`` is accepted for scikit-learn compatibility and ignored.

        Returns
        -------
        dict
            Mapping of parameter name to value, defaults included.
        """
        return copy.deepcopy(self.__dict__.get("_init_params", {}))

    def set_params(self, **params: Any) -> "BaseForecaster":
        """Re-initialise this instance with updated constructor arguments.

        Unknown names raise ``ValueError``. The instance is reset to the unfitted
        state, since every forecaster derives its internal state in ``__init__``.

        Returns
        -------
        BaseForecaster
            ``self``, re-initialised.
        """
        current = self.get_params()
        unknown = sorted(set(params) - set(current))
        if unknown:
            raise ValueError(
                f"Invalid parameter(s) {unknown} for {type(self).__name__}. Valid parameters: {sorted(current)}."
            )
        current.update(params)
        self.__dict__.clear()
        type(self).__init__(self, **current)
        return self

    def clone(self) -> "BaseForecaster":
        """Return a new, unfitted forecaster with the same constructor arguments."""
        return type(self)(**self.get_params())

    def __init__(self, **kwargs):
        self.config = kwargs

    # -------------------------
    # required methods
    # -------------------------
    @abstractmethod
    def fit(self, data_df: pd.DataFrame, val_ratio: float = 0.25, norm: bool = True) -> None:
        """
        Train the model using per-ID time series with optional normalization and validation split.
        """
        raise NotImplementedError 

    @abstractmethod
    def predict(self, context_df: pd.DataFrame, return_type: str = "dataframe") -> pd.DataFrame:
        """
        Predict a single future window for each ID using the latest context.

        Returns
        -------
        pd.DataFrame or np.ndarray
        """
        raise NotImplementedError
    
    @abstractmethod
    def rolling_predict(
        self,
        data_df: pd.DataFrame,
        rolling_strategy=None,
        norm: bool = False,
        return_type: str = "array"
    ) -> Union[Tuple[np.ndarray, np.ndarray], Tuple[pd.DataFrame, pd.DataFrame]]:
        """
        Multi-step rolling forecast across all windows in each series.

        Returns
        -------
        pd.DataFrame or np.ndarray
        """

    # -------------------------
    # quantile forecasts (models with capability:probabilistic)
    # -------------------------
    def _inverse_quantiles(self, q):
        """Inverse-transform quantile forecasts of shape (B, H, C, Q) channel-wise, if outputs are inverted."""
        import numpy as np
        q = np.asarray(q, dtype=float)
        scaler = getattr(self, "scaler", None)
        if scaler is None or not getattr(self, "inverse", False):
            return q
        B, H, C, Q = q.shape
        out = np.empty_like(q)
        for k in range(Q):
            out[..., k] = scaler.inverse_transform(q[..., k].reshape(B * H, C)).reshape(B, H, C)
        return out

    def _quantiles_from_grid(self, values, grid):
        """Requested quantiles from forecasts at fixed levels ``grid`` (last axis of ``values``).

        Levels on the grid are taken as is; others are linearly interpolated (and held
        constant outside the grid). Returns an array with ``len(self.quantiles)`` on the last axis.
        """
        import numpy as np
        values = np.asarray(values, dtype=float)
        grid = np.asarray(grid, dtype=float)
        out = []
        for level in self.quantiles:
            hit = np.flatnonzero(np.isclose(grid, level))
            if hit.size:
                out.append(values[..., hit[0]])
            else:
                out.append(np.apply_along_axis(lambda v: np.interp(level, grid, v), -1, values))
        return np.stack(out, axis=-1)

    def _quantiles_from_samples(self, samples, axis):
        """Requested quantiles of sample paths along ``axis``; the quantile axis is moved last."""
        import numpy as np
        q = np.quantile(np.asarray(samples, dtype=float), self.quantiles, axis=axis)
        return np.moveaxis(q, 0, -1)

    def _with_quantile_columns(self, point_wide: pd.DataFrame, future_long: pd.DataFrame, qpreds):
        """Add ``<channel>_q<level>`` columns to a wide point forecast.

        ``future_long`` holds the forecast rows (id, date, cols) in the same order as
        ``qpreds[..., k].reshape(-1)``; ``qpreds`` has shape (n_ids, H, C, Q).
        """
        from ..utils.frame import long_to_wide
        parts = []
        for k, level in enumerate(self.quantiles):
            part = future_long[["id", "date", "cols"]].copy()
            part["cols"] = part["cols"].astype(str) + f"_q{level:g}"
            part["data"] = qpreds[..., k].reshape(-1)
            parts.append(part)
        q_wide = long_to_wide(pd.concat(parts, ignore_index=True))
        return point_wide.merge(q_wide, on=["id", "date"], how="left")

    def _predict_via_rolling(self, context_df: pd.DataFrame, return_type: str = "dataframe"):
        """``predict()`` for models whose inference is only implemented in ``rolling_predict()``.

        For each series id, the context is extended with ``pred_len`` placeholder steps
        (the last observed value; only the input window is used for inference),
        ``rolling_predict`` is run, and its last window — whose input is exactly the
        context — is returned with future timestamps.

        Returns
        -------
        pd.DataFrame (wide: id, date, one column per channel) or np.ndarray of shape
        (n_ids, pred_len, n_channels), channels in sorted order.
        """
        import numpy as np
        from ..utils.frame import detect_format, long_to_wide, wide_to_long

        df = wide_to_long(context_df) if detect_format(context_df) == "wide" else context_df
        df = df[["id", "date", "cols", "data"]].copy()
        df["date"] = pd.to_datetime(df["date"])
        preds, futures, qpreds = [], [], []
        for sid, g in df.groupby("id", sort=False):
            dates = pd.DatetimeIndex(sorted(g["date"].unique()))
            freq = pd.infer_freq(dates)
            if freq is None:
                raise ValueError(f"Cannot infer the frequency of series {sid!r}; dates must be regular.")
            future = pd.date_range(dates[-1] + pd.tseries.frequencies.to_offset(freq), periods=self.pred_len, freq=freq)
            cols = sorted(g["cols"].unique())
            last = g[g["date"] == dates[-1]].set_index("cols")["data"].reindex(cols).to_numpy()
            pad = pd.DataFrame({"id": sid, "date": np.repeat(future, len(cols)),
                                "cols": np.tile(cols, len(future)), "data": np.tile(last, len(future))})
            out = self.rolling_predict(pd.concat([g, pad], ignore_index=True), return_type="array")
            pred = np.asarray(out[0] if isinstance(out, tuple) else out)
            preds.append(pred[-1])  # (pred_len, n_channels)
            if getattr(self, "quantiles", None) and isinstance(out, tuple) and len(out) == 3:
                qpreds.append(np.asarray(out[2])[-1])  # (pred_len, n_channels, n_quantiles)
            futures.append(pad)
        preds = np.stack(preds)
        q_arr = np.stack(qpreds).astype(np.float32) if qpreds else None
        if return_type == "array":
            return (preds, q_arr) if q_arr is not None else preds
        future_df = pd.concat(futures, ignore_index=True)
        future_df["data"] = preds.reshape(-1)  # rows are ordered (id, date, channel), like preds
        wide = long_to_wide(future_df)
        if q_arr is not None:
            wide = self._with_quantile_columns(wide, future_df, q_arr)
        return wide

        raise NotImplementedError

    # -------------------------
    # optional helpers
    # -------------------------
    def _resolve_model_config(self, defaults: Dict[str, Any], model_config: Dict[str, Any] = None) -> Dict[str, Any]:
        """The model_config a forecaster runs with, as a new dict (the caller's dict is never modified).

        Later sources override earlier ones: ``defaults`` (the values written in the forecaster
        class), then the model's entry in ``configs/model_config.json``, then the keys the user
        passed in ``model_config``. A partial ``model_config`` therefore only changes the keys it lists.
        """
        cfg = dict(defaults or {})
        name = type(self).__dict__.get("_registered_name")
        if name:
            cfg.update(packaged_model_config(name))
        if model_config:
            cfg.update(model_config)
        return cfg

    def get_config(self) -> Dict[str, Any]:
        """Return the constructor arguments (alias of :meth:`get_params`)."""
        return self.get_params()

    def set_config(self, **kwargs) -> "BaseForecaster":
        """Update constructor arguments and re-initialise (alias of :meth:`set_params`)."""
        return self.set_params(**kwargs)
