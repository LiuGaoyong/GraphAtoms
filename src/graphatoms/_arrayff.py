"""Optional ``arrayff>=0.4.0`` runtime detection and backend dispatch."""

from __future__ import annotations

import importlib
import os
import sys
import threading
import warnings
from types import ModuleType
from typing import Literal

ENV_VAR = "GRAPHATOMS_USE_ARRAYFF"

_PROBE_LOCK = threading.Lock()
_VALID_AUTO_VALUES = frozenset({"", "auto", "1", "true", "yes", "on"})
_VALID_BUILTIN_VALUES = frozenset({"0", "false", "no", "off", "builtin"})
_VALID_REQUIRE_VALUES = frozenset({"require", "always", "arrayff"})

_REQUIRED_NEIGHBORS: tuple[str, ...] = (
    "MICKDTree",
    "PeriodicImageTree",
    "aabb_mic_candidates",
    "complete_cell",
    "displacements_mic",
    "distance_pairs",
    "lattice_shifts",
    "mic_pairs_within",
    "mic_self_pairs_within",
)

_REQUIRED_PARALLEL: tuple[str, ...] = (
    "EXECUTOR_BACKENDS",
    "ThreadExecutor",
    "normalize_backend",
    "parallel_map",
)

_UNSET = object()
_NEIGHBORS_MOD: ModuleType | object | None = _UNSET
_PARALLEL_MOD: ModuleType | object | None = _UNSET

__all__ = [
    "ENV_VAR",
    "active_neighbors_backend",
    "active_parallel_backend",
    "get_arrayff_neighbors",
    "get_arrayff_parallel",
    "has_arrayff_neighbors",
    "has_arrayff_parallel",
]


def _mode() -> Literal["auto", "builtin", "require"]:
    raw = os.environ.get(ENV_VAR, "").strip().lower()
    if raw in _VALID_BUILTIN_VALUES:
        return "builtin"
    if raw in _VALID_REQUIRE_VALUES:
        return "require"
    if raw not in _VALID_AUTO_VALUES:
        warnings.warn(
            f"Unrecognized {ENV_VAR}={raw!r}; expected one of 'auto', "
            "'builtin'/'0', or 'require'. Falling back to 'auto'.",
            UserWarning,
            stacklevel=3,
        )
    return "auto"


def _require_message(feature: str) -> str:
    return (
        f"{ENV_VAR} requires compatible arrayff>=0.4.0 for {feature}; "
        "install with `pip install 'graphatoms[arrayff]'`."
    )


def get_arrayff_neighbors() -> ModuleType | None:
    """Return compatible ``arrayff.neighbors`` module, or ``None``.

    Prefers ``arrayff.neighbors`` when ``arrayff>=0.4.0`` is installed and
    enabled via :data:`ENV_VAR`. Older incompatible releases (``<0.4.0``)
    automatically resolve to ``None`` so ``graphatoms`` falls back cleanly
    to its built-in MIC implementation.
    """
    global _NEIGHBORS_MOD
    mode = _mode()
    if mode == "builtin":
        return None
    if _NEIGHBORS_MOD is _UNSET:
        with _PROBE_LOCK:
            if _NEIGHBORS_MOD is _UNSET:
                try:
                    mod = importlib.import_module("arrayff.neighbors")
                    if all(hasattr(mod, name) for name in _REQUIRED_NEIGHBORS):
                        _NEIGHBORS_MOD = mod
                    else:
                        _NEIGHBORS_MOD = None
                except ImportError:
                    _NEIGHBORS_MOD = None
    if _NEIGHBORS_MOD is None and mode == "require":
        raise ImportError(_require_message("neighbors"))
    return _NEIGHBORS_MOD  # type: ignore[return-value]


def get_arrayff_parallel() -> ModuleType | None:
    """Return compatible ``arrayff.parallel`` module, or ``None``.

    Prefers ``arrayff.parallel`` when ``arrayff>=0.4.0`` is installed and
    enabled via :data:`ENV_VAR`. Uses ``__all__`` inspection so probing does
    not eagerly load unused optional backends inside ``arrayff.parallel``.
    """
    global _PARALLEL_MOD
    mode = _mode()
    if mode == "builtin":
        return None
    if _PARALLEL_MOD is _UNSET:
        with _PROBE_LOCK:
            if _PARALLEL_MOD is _UNSET:
                try:
                    mod = importlib.import_module("arrayff.parallel")
                    exported = set(getattr(mod, "__all__", ()))
                    if all(
                        name in exported or hasattr(mod, name)
                        for name in _REQUIRED_PARALLEL
                    ):
                        _PARALLEL_MOD = mod
                    else:
                        _PARALLEL_MOD = None
                except ImportError:
                    _PARALLEL_MOD = None
    if _PARALLEL_MOD is None and mode == "require":
        raise ImportError(_require_message("parallel"))
    return _PARALLEL_MOD  # type: ignore[return-value]


def has_arrayff_neighbors() -> bool:
    """Return ``True`` when compatible ``arrayff.neighbors`` is active."""
    return get_arrayff_neighbors() is not None


def has_arrayff_parallel() -> bool:
    """Return ``True`` when compatible ``arrayff.parallel`` is active."""
    return get_arrayff_parallel() is not None


def active_neighbors_backend() -> Literal["arrayff", "builtin"]:
    """Return the active spatial neighbor backend name."""
    return "arrayff" if has_arrayff_neighbors() else "builtin"


def active_parallel_backend() -> Literal["arrayff", "builtin"]:
    """Return the active parallel execution backend name."""
    return "arrayff" if has_arrayff_parallel() else "builtin"


def _reset_arrayff_cache() -> None:
    """Clear cached backend probes and lazy neighbor re-exports (for tests)."""
    global _NEIGHBORS_MOD, _PARALLEL_MOD
    with _PROBE_LOCK:
        _NEIGHBORS_MOD = _UNSET
        _PARALLEL_MOD = _UNSET
    nbr_mod = sys.modules.get("graphatoms.geometry.neighbors")
    if nbr_mod is not None:
        clear_fn = getattr(nbr_mod, "_clear_delegated_cache", None)
        if callable(clear_fn):
            clear_fn()
