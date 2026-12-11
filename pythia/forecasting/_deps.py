"""Helpers for optional third-party dependencies."""
import os
import traceback

_ROOT_PACKAGE = __package__.split(".")[0]


def failing_third_party_package(exc):
    """Top-level name of the installed package where ``exc`` was raised, or None if it was
    raised in pythia itself (or the origin cannot be told)."""
    frames = traceback.extract_tb(exc.__traceback__)
    if not frames:
        return None
    parts = os.path.normpath(frames[-1].filename).split(os.sep)
    for marker in ("site-packages", "dist-packages"):
        if marker in parts:
            rest = parts[parts.index(marker) + 1:]
            if rest and rest[0] != _ROOT_PACKAGE:
                return rest[0].removesuffix(".py")
    return None
