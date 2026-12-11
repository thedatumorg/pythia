import importlib
import logging
import pkgutil
from typing import Dict

from .base import get_model_cls
from .._deps import failing_third_party_package as _failing_third_party_package

logger = logging.getLogger(__name__)

_ROOT_PACKAGE = __package__.split(".")[0]

# forecaster module -> top-level name of the optional third-party package it is missing
_UNAVAILABLE: Dict[str, str] = {}


def _import_submodules(package: str):
    """Import every forecaster module under ``package`` so their ``@register`` decorators run.

    A module whose *third-party* dependency is not installed (e.g. ``autogluon``)
    is skipped with a warning and listed by :func:`unavailable_models`; all other
    models stay usable. Import errors inside this package are re-raised.
    """
    pkg = importlib.import_module(package)
    for _, modname, ispkg in pkgutil.walk_packages(pkg.__path__, pkg.__name__ + "."):
        try:
            importlib.import_module(modname)
        except ModuleNotFoundError as e:
            missing = (e.name or "").split(".")[0]
            if not missing or missing == _ROOT_PACKAGE:
                raise
            _UNAVAILABLE[modname] = missing
            logger.warning(f"Skipping {modname}: optional dependency '{missing}' is not installed.")
        except Exception as e:  # noqa: BLE001
            # an installed third-party package that fails to import (e.g. incompatible
            # torch / transformers versions) disables only the models that use it
            package = _failing_third_party_package(e)
            if package is None:
                raise
            _UNAVAILABLE[modname] = package
            logger.warning(f"Skipping {modname}: optional dependency '{package}' failed to import "
                           f"({type(e).__name__}: {e}).")


# Import all DL and stats forecasters
_import_submodules(f"{__package__}.deeplearning")
_import_submodules(f"{__package__}.statistical")
_import_submodules(f"{__package__}.machinelearning")
_import_submodules(f"{__package__}.foundationmodel")


def unavailable_models() -> Dict[str, str]:
    """Return ``{forecaster module: missing package}`` for models skipped at import time."""
    return dict(_UNAVAILABLE)


def create_forecaster(name: str, **kwargs):
    try:
        cls = get_model_cls(name)
    except ValueError as e:
        if _UNAVAILABLE:
            hint = ", ".join(f"{m.rsplit('.', 1)[-1]} (needs '{pkg}')" for m, pkg in sorted(_UNAVAILABLE.items()))
            raise ValueError(f"{e}\nSome forecaster modules were skipped because optional dependencies are missing: {hint}") from None
        raise
    try:  # pythia's top-level package names the pip extra to install
        from .. import _require_dependencies
    except ImportError:
        _require_dependencies = None
    if _require_dependencies is not None:
        _require_dependencies(name, cls)
    return cls(**kwargs)


_FAMILY_TAG_TO_SHORT = {
    "deep_learning": "DL",
    "statistical": "Stats",
    "machine_learning": "ML",
    "foundation_model": "FM",
}


def get_model_family(name: str) -> str:
    """Return the short family label of a registered model: 'DL', 'Stats', 'ML', 'FM' or 'unknown'.

    The label comes from the class's ``family`` tag, so it does not depend on
    where the module lives. Classes without the tag fall back to the legacy
    module-path heuristic.
    """
    cls = get_model_cls(name)
    get_tag = getattr(cls, "get_class_tag", None)
    family = get_tag("family") if get_tag is not None else None
    if family in _FAMILY_TAG_TO_SHORT:
        return _FAMILY_TAG_TO_SHORT[family]

    module = cls.__module__
    if "deeplearning" in module.lower():
        return "DL"
    elif "stat" in module.lower():
        return "Stats"
    elif "machinelearning" in module.lower():
        return "ML"
    elif "foundation" in module.lower():
        return "FM"
    else:
        return "unknown"