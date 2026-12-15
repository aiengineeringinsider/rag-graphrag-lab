"""Optional dependencies, imported once at module load and checked at use."""

from __future__ import annotations

import importlib
from types import ModuleType

from raglab.core.errors import ConfigurationError


def optional_import(name: str) -> ModuleType | None:
    """Return the module, or None if it is not installed."""
    try:
        return importlib.import_module(name)
    except ImportError:
        return None


def require(module: ModuleType | None, package: str, extra: str) -> ModuleType:
    """Return ``module`` or explain exactly which extra installs it."""
    if module is None:
        raise ConfigurationError(f"{package} is missing: pip install 'raglab[{extra}]'")
    return module
