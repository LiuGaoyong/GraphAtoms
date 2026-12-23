"""Low-level parallel execution primitives (Layer 0, zero domain imports).

This module deliberately imports only :mod:`graphatoms.utils._arrayff` and
:mod:`graphatoms.parallel._builtin` so that lower layers (``geometry/``,
``system/``, ``system/database/``) can execute parallel maps and thread pools
without creating circular imports with domain code.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any

from graphatoms.parallel._builtin import (
    ALL_KNOWN_BACKENDS,
    BUILTIN_BACKENDS,
    DISTRIBUTED_BACKENDS,
    BuiltInThreadExecutor,
    _resolve_nworkers,
    _validate_chunksize,
    _validate_workers,
    builtin_parallel_map,
    normalize_backend as _builtin_normalize_backend,
)
from graphatoms.utils._arrayff import get_arrayff_parallel

__all__ = [
    "_dispatch_parallel_map",
    "_normalize_and_validate_backend",
    "_run_map",
    "_thread_executor",
    "parallel_map",
]

_NULL_STATE_SENTINEL = "__graphatoms_null_shared_state__"


class _NullStateFactoryAdapter:
    """Picklable adapter bridging ``shared_state=None`` + ``state_factory``.

    ``arrayff.parallel.parallel_map`` skips ``state_factory`` when
    ``shared_state is None``. Passing :data:`_NULL_STATE_SENTINEL` with this
    adapter preserves exact ``state_factory(None)`` semantics across both
    ``arrayff.parallel`` and :mod:`graphatoms.parallel._builtin`.
    """

    def __init__(self, factory: Callable[[Any], Any]) -> None:
        self._factory = factory

    def __call__(self, _sentinel: Any) -> Any:
        return self._factory(None)


def _thread_executor(
    nworkers: int | None = None,
    *,
    thread_limit: int | None = 1,
) -> Any:
    """Return ``arrayff.parallel.ThreadExecutor`` or built-in fallback."""
    resolved_workers = _resolve_nworkers(nworkers)
    aff_par = get_arrayff_parallel()
    if aff_par is not None:
        return aff_par.ThreadExecutor(
            nworkers=resolved_workers, thread_limit=thread_limit
        )
    return BuiltInThreadExecutor(
        nworkers=resolved_workers, thread_limit=thread_limit
    )


def _normalize_and_validate_backend(
    backend: str,
    *,
    default_auto: str,
) -> tuple[str, Any | None]:
    """Normalize backend aliases identically with or without ``arrayff``."""
    if not isinstance(backend, str):
        raise TypeError(f"backend must be a str, got {type(backend).__name__}.")
    normalized = backend.strip().lower()
    aff_par = get_arrayff_parallel()
    canonical = (
        default_auto
        if normalized == "auto"
        else _builtin_normalize_backend(normalized)
    )
    if aff_par is not None:
        resolved = aff_par.normalize_backend(canonical)
        if resolved not in aff_par.EXECUTOR_BACKENDS:
            raise ValueError(
                f"Unknown backend {backend!r}; expected 'auto' or one of "
                f"{aff_par.EXECUTOR_BACKENDS}."
            )
        return resolved, aff_par
    if canonical not in ALL_KNOWN_BACKENDS:
        raise ValueError(
            f"Unknown backend {backend!r}; expected 'auto' or one of "
            f"{ALL_KNOWN_BACKENDS}."
        )
    return canonical, None


def _dispatch_parallel_map[T, R](
    fn: Callable[..., R],
    items: Iterable[T],
    *,
    backend: str = "multiprocessing",
    workers: int | None = 1,
    shared_state: Any = None,
    state_factory: Callable[[Any], Any] | None = None,
    chunksize: int | None = None,
    worker_threads: int | None = 1,
    mp_context: str | None = "spawn",
) -> list[R]:
    """Dispatch to ``arrayff.parallel.parallel_map`` or built-in fallback."""
    canonical = _builtin_normalize_backend(backend)
    _validate_workers(workers)
    valid_chunk = _validate_chunksize(chunksize)
    is_distributed = canonical in DISTRIBUTED_BACKENDS
    # For distributed backends, pass 0 for None/<=0 so arrayff.parallel
    # uses the full cluster (arrayff expects int ``workers <= 0`` for auto,
    # not ``None``) without clamping to the driver node's local CPU count.
    eff_workers: int = (
        (0 if workers is None or workers <= 0 else int(workers))
        if is_distributed
        else _resolve_nworkers(workers)
    )
    aff_par = get_arrayff_parallel()
    if aff_par is not None:
        aff_backend = aff_par.normalize_backend(canonical)
        eff_state = shared_state
        eff_factory = state_factory
        if eff_state is None and eff_factory is not None:
            eff_state = _NULL_STATE_SENTINEL
            eff_factory = _NullStateFactoryAdapter(eff_factory)
        return aff_par.parallel_map(
            fn,
            items,
            backend=aff_backend,
            workers=eff_workers,
            shared_state=eff_state,
            state_factory=eff_factory,
            chunksize=valid_chunk,
            worker_threads=worker_threads,
            mp_context=mp_context,
        )
    return builtin_parallel_map(
        fn,
        items,
        backend=canonical,
        workers=eff_workers,
        shared_state=shared_state,
        state_factory=state_factory,
        chunksize=valid_chunk,
        worker_threads=worker_threads,
        mp_context=mp_context,
    )


def _run_map[T, R](
    fn: Callable[..., R],
    items: Iterable[T],
    *,
    workers: int | None = 1,
    backend: str = "auto",
    default_auto: str = "thread",
    shared_state: Any = None,
    state_factory: Callable[[Any], Any] | None = None,
    chunksize: int | None = None,
) -> list[R]:
    """Validate backend, short-circuit trivial local runs, and execute map."""
    resolved, aff_par = _normalize_and_validate_backend(
        backend, default_auto=default_auto
    )
    if aff_par is None and resolved not in BUILTIN_BACKENDS:
        raise ImportError(
            f"Backend {resolved!r} requires optional dependency "
            "'arrayff>=0.4.0'; install with "
            "`pip install 'graphatoms[arrayff]'`."
        )
    _validate_workers(workers)
    valid_chunk = _validate_chunksize(chunksize)
    seq = list(items)
    is_distributed = resolved in DISTRIBUTED_BACKENDS

    # Never short-circuit collective MPI execution (even on empty slices),
    # and never silently downgrade explicit distributed backends (ray/dask/
    # dask-mpi/mpi) to local serial when workers=1 or len(seq) <= 1.
    if is_distributed:
        if resolved != "mpi" and not seq:
            return []
        return _dispatch_parallel_map(
            fn,
            seq,
            backend=resolved,
            workers=workers,
            shared_state=shared_state,
            state_factory=state_factory,
            chunksize=valid_chunk,
            worker_threads=1,
            mp_context="spawn",
        )

    if not seq:
        return []
    n_workers = _resolve_nworkers(workers)
    if resolved == "serial" or n_workers == 1 or len(seq) <= 1:
        if shared_state is None and state_factory is None:
            return [fn(item) for item in seq]
        state = (
            state_factory(shared_state)
            if state_factory is not None
            else shared_state
        )
        return [fn(item, state) for item in seq]
    return _dispatch_parallel_map(
        fn,
        seq,
        backend=resolved,
        workers=n_workers,
        shared_state=shared_state,
        state_factory=state_factory,
        chunksize=valid_chunk,
        worker_threads=1,
        mp_context="spawn",
    )


def parallel_map[T, R](
    fn: Callable[[T], R],
    items: Iterable[T],
    *,
    workers: int | None = 1,
    backend: str = "auto",
    chunksize: int | None = None,
) -> list[R]:
    """Map ``fn`` across ``items`` via ``arrayff.parallel`` or built-in."""
    return _run_map(
        fn,
        items,
        workers=workers,
        backend=backend,
        default_auto="thread",
        chunksize=chunksize,
    )
