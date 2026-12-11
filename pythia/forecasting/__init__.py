"""pythia.forecasting — forecasting models behind a unified API.

Every forecaster is importable from here by class name::

    from pythia.forecasting import ArimaForecaster, DLinearForecaster

or created by its registry name::

    from pythia.forecasting import create_forecaster
    model = create_forecaster("arima", pred_len=12, model_config={"order": [1, 1, 1]})

Model modules are imported lazily: importing this package is cheap, and only the
module of the forecaster you use is loaded (so only its optional dependencies are
needed). :func:`list_models` lists every model without importing any of them;
``REGISTRY`` and :func:`unavailable_models` load all models on first use.
"""
import importlib as _importlib
import inspect as _inspect
import logging as _logging

_logging.getLogger(__name__).addHandler(_logging.NullHandler())

from ._index import CLASS_INDEX as _CLASS_INDEX  # noqa: E402
from ._index import MODEL_INDEX as _MODEL_INDEX  # noqa: E402
from .forecaster import base as _base  # noqa: E402
from .forecaster.base import BaseForecaster, NotFittedError, register  # noqa: E402
from .forecaster.statistical.statistical_base import StatisticalForecaster  # noqa: E402
from .forecaster.machinelearning.sklearn_base import SklearnForecaster  # noqa: E402

# evaluation and data-format helpers
from .evaluate.eval_function import evaluate_model  # noqa: E402
from .utils.frame import detect_format, long_to_wide, wide_to_long  # noqa: E402
from .utils.logger import enable_console_logging, set_verbosity  # noqa: E402
from .models._external import missing_model_code, register_external_model  # noqa: E402

# torch-based family bases, resolved on first access
_LAZY_BASES = {
    "DeepLearningForecaster": ".forecaster.deeplearning.deeplearning_base",
    "FoundationModelForecaster": ".forecaster.foundationmodel.deeplearning_base",
}

_FAMILY_SHORT = {"deep_learning": "DL", "statistical": "Stats", "machine_learning": "ML", "foundation_model": "FM"}


def _import(module, what):
    """Import ``module`` (relative to this package); turn a missing third-party package into a clear error."""
    try:
        return _importlib.import_module(module, __name__)
    except ModuleNotFoundError as e:
        if e.name and e.name.split(".")[0] == __name__.split(".")[0]:
            raise
        if e.name is None:  # raised by hand inside a third-party package
            raise ImportError(f"{what}: {e}") from e
        raise ImportError(f"{what} needs the optional dependency {e.name!r}: "
                          f"pip install 'pythia[{_extra_for_module(module)}]'") from e
    except Exception as e:  # noqa: BLE001
        from ._deps import failing_third_party_package
        package = failing_third_party_package(e)
        if package is None:
            raise
        raise ImportError(f"{what}: the installed package {package!r} failed to import "
                          f"({type(e).__name__}: {e}); check its version against pythia's extras") from e


def _extra_for_module(module):
    """The pip extra that installs the optional packages of the forecasters in ``module``."""
    for folder, extra in (("deeplearning", "dl"), ("foundationmodel", "fm"),
                          ("statistical", "stats"), ("machinelearning", "ml")):
        if f".{folder}." in module:
            return extra
    return "all"


# pip name -> import name, where they differ
_IMPORT_NAME = {"scikit-learn": "sklearn", "PyWavelets": "pywt", "hydra-core": "hydra", "mamba-ssm": "mamba_ssm",
                "tirex-ts": "tirex"}
# pip extra that installs a family's optional packages
_FAMILY_EXTRA = {"statistical": "stats", "machine_learning": "ml", "deep_learning": "dl", "foundation_model": "fm"}


def missing_dependencies(name):
    """Optional packages (pip names) that model ``name`` needs and that are not installed."""
    import importlib.util
    deps = get_model_cls(name).get_class_tag("python_dependencies") or []
    return [d for d in deps if importlib.util.find_spec(_IMPORT_NAME.get(d, d.replace("-", "_"))) is None]


def _require_dependencies(name, cls):
    """Raise a clear ImportError if ``cls`` misses its network code or optional packages (naming the pip extra)."""
    no_code = missing_model_code(name)
    if no_code:
        raise ImportError(no_code)
    missing = missing_dependencies(name)
    if missing:
        extra = ({"mamba-ssm": "mamba", "tirex-ts": "tirex"}.get(missing[0]) if len(missing) == 1 else None) \
            or _FAMILY_EXTRA.get(cls.get_class_tag("family"), "all")
        raise ImportError(f"{cls.__name__} needs {', '.join(repr(m) for m in missing)}: "
                          f"pip install 'pythia[{extra}]'")


_FAMILY_FOLDERS = {"statistical": "statistical", "machine_learning": "machinelearning",
                   "deep_learning": "deeplearning", "foundation_model": "foundationmodel"}


def list_models(family=None, probabilistic=None, multivariate=None):
    """Registry names of the forecasters, optionally filtered.

    Parameters
    ----------
    family : {"statistical", "machine_learning", "deep_learning", "foundation_model"}, optional
        Restrict to one family (from the module path; no import needed).
    probabilistic : bool, optional
        Keep only models that do (True) or do not (False) support quantile forecasts.
    multivariate : bool, optional
        Keep only models that do (True) or do not (False) accept multi-channel input.

    Capability filters read the model tags, which imports the candidate modules
    (models whose optional dependencies are missing are skipped).

    Examples
    --------
    >>> list_models(probabilistic=True)
    ['chronosbolt', 'chronost5', 'timesfm']
    """
    names = sorted(k for k, (_, _, primary) in _MODEL_INDEX.items() if primary)
    if family is not None:
        if family not in _FAMILY_FOLDERS:
            raise ValueError(f"family must be one of {sorted(_FAMILY_FOLDERS)}, got {family!r}")
        names = [n for n in names if _MODEL_INDEX[n][0].split(".")[2] == _FAMILY_FOLDERS[family]]
    wanted = {"capability:probabilistic": probabilistic, "capability:multivariate": multivariate}
    wanted = {k: v for k, v in wanted.items() if v is not None}
    if not wanted:
        return names
    out = []
    for n in names:
        try:
            cls = get_model_cls(n)
        except ImportError:
            continue
        if all(bool(cls.get_class_tag(k)) is v for k, v in wanted.items()):
            out.append(n)
    return out


def models_table(family=None):
    """One row per forecaster: class, family, capabilities and extra dependencies.

    Imports every model module (missing optional dependencies are reported in the
    ``available`` column instead of failing).
    """
    import pandas as pd

    rows = []
    for n in list_models(family=family):
        module, cls_name, _ = _MODEL_INDEX[n]
        aliases = sorted(k for k, (m, c, primary) in _MODEL_INDEX.items() if c == cls_name and not primary)
        row = {"name": n, "class": cls_name, "aliases": ", ".join(aliases),
               "family": next(f for f, d in _FAMILY_FOLDERS.items() if module.split(".")[2] == d)}
        try:
            cls = get_model_cls(n)
            tags = cls.get_class_tags()
            missing = missing_dependencies(n)
            no_code = missing_model_code(n)
            row.update(available=not (missing or no_code), univariate=tags["capability:univariate"],
                       multivariate=tags["capability:multivariate"], probabilistic=tags["capability:probabilistic"],
                       pretrained=tags["pretrained"], requires_torch=tags["requires_torch"],
                       dependencies=", ".join(tags["python_dependencies"]),
                       summary=("unavailable: network code not included (no licence), see "
                                "register_external_model" if no_code
                                else f"unavailable: needs {', '.join(missing)}" if missing
                                else ((cls.__doc__ or "").strip().splitlines() or [""])[0]))
        except ImportError as e:
            row.update(available=False, summary=f"unavailable: {e}")
        rows.append(row)
    return pd.DataFrame(rows).set_index("name")


def get_model_cls(name):
    """Return the forecaster class registered as ``name`` (or an alias), importing only its module."""
    entry = _MODEL_INDEX.get(_base._canon(name))
    if entry is None:
        raise ValueError(f"Unknown model: {name}. Available: {', '.join(list_models())}")
    module, cls_name, _ = entry
    return getattr(_import(module, cls_name), cls_name)


def default_model_config(name):
    """The packaged default hyperparameters of a model (``configs/model_config.json``).

    Where the file lists a search grid (``{"__grid__": [...]}``) the first value is used.
    """
    import copy
    import json
    from pathlib import Path

    from .data.data_utils import find_model_config

    configs = json.load(open(Path(__file__).parent / "configs" / "model_config.json"))
    cfg = copy.deepcopy(find_model_config(name, configs))
    return {k: (v["__grid__"][0] if isinstance(v, dict) and "__grid__" in v else v) for k, v in cfg.items()}


def create_forecaster(name, **kwargs):
    """Instantiate the forecaster registered as ``name`` with ``kwargs``.

    Without ``model_config``, the model's packaged defaults are used
    (see :func:`default_model_config`). ``num_features`` defaults to 1 (a
    univariate series) for models that require it, univariate-only models and the
    machine-learning forecasters.
    """
    cls = get_model_cls(name)
    _require_dependencies(name, cls)
    if kwargs.get("model_config") is None:
        try:
            kwargs["model_config"] = default_model_config(name)
        except ValueError:  # no packaged defaults for this model
            kwargs.pop("model_config", None)
    if "num_features" not in kwargs:
        param = _inspect.signature(cls.__init__).parameters.get("num_features")
        # None is not valid for univariate-only models, nor for the ML forecasters, whose
        # __init__ compares it with 1 (the ML base class does not use it otherwise)
        needs_count = (not cls.get_class_tag("capability:multivariate", True)
                       or cls.get_class_tag("family") == "machine_learning")
        if param is not None and (param.default is _inspect.Parameter.empty
                                  or (param.default is None and needs_count)):
            kwargs["num_features"] = 1
    return cls(**kwargs)


def get_model_family(name):
    """Short family label of a registered model: 'DL', 'Stats', 'ML' or 'FM'."""
    return _FAMILY_SHORT.get(get_model_cls(name).get_class_tag("family"), "unknown")


def load_all():
    """Import every forecaster module (skipping those with missing dependencies) and return the registry."""
    _importlib.import_module(".forecaster.factory", __name__)
    return _base._REGISTRY


def unavailable_models():
    """``{module: missing package}`` for forecasters that cannot be imported in this environment."""
    return _importlib.import_module(".forecaster.factory", __name__).unavailable_models()


def __getattr__(name):
    if name == "REGISTRY":
        return load_all()
    if name in _LAZY_BASES:
        value = getattr(_import(_LAZY_BASES[name], name), name)
    elif name in _CLASS_INDEX:
        value = getattr(_import(_CLASS_INDEX[name], name), name)
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))


__all__ = [
    "REGISTRY",
    "BaseForecaster",
    "StatisticalForecaster",
    "SklearnForecaster",
    "DeepLearningForecaster",
    "FoundationModelForecaster",
    "NotFittedError",
    "create_forecaster",
    "default_model_config",
    "get_model_cls",
    "get_model_family",
    "list_models",
    "models_table",
    "load_all",
    "unavailable_models",
    "missing_dependencies",
    "missing_model_code",
    "register_external_model",
    "register",
    "evaluate_model",
    "detect_format",
    "long_to_wide",
    "wide_to_long",
    "enable_console_logging",
    "set_verbosity",
] + sorted(_CLASS_INDEX)
