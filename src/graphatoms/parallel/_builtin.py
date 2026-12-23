"""Built-in local parallel execution layer (zero ``arrayff`` dependency).

Provides thread, spawn-multiprocessing, and joblib execution with thread-safe
BLAS thread pinning and once-per-worker ``shared_state`` / ``state_factory``
broadcasting. Used automatically when optional ``arrayff>=0.4.0`` is not
installed or disabled via ``GRAPHATOMS_USE_ARRAYFF=0``.
"""

from __future__ import annotations

import contextlib
import multiprocessing
import os
import threading
import uuid
from collections import OrderedDict
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from typing import Any, cast

BUILTIN_BACKENDS: tuple[str, ...] = (
    "serial",
    "thread",
    "multiprocessing",
    "joblib",
)
DISTRIBUTED_BACKENDS: tuple[str, ...] = (
    "ray",
    "dask",
    "dask-mpi",
    "mpi",
)
ALL_KNOWN_BACKENDS: tuple[str, ...] = BUILTIN_BACKENDS + DISTRIBUTED_BACKENDS

_BACKEND_ALIASES: dict[str, str] = {
    "process": "multiprocessing",
    "processes": "multiprocessing",
    "mp": "multiprocessing",
    "threads": "thread",
    "loky": "joblib",
    "dask_mpi": "dask-mpi",
    "distributed": "dask",
    "dask.distributed": "dask",
    "mpi4py": "mpi",
}

_BLAS_ENV_VARS: tuple[str, ...] = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)

_WORKER_STATE: dict[str, Any] = {}
_JOBLIB_LOCK = threading.Lock()
_JOBLIB_STATE_CACHE: OrderedDict[str, Any] = OrderedDict()
_JOBLIB_PINNED_THREADS: int | None = None
_JOBLIB_CACHE_LIMIT = 8

# Thread-safe reference-counted BLAS threadpool controller.
_BLAS_REF_LOCK = threading.Lock()
_BLAS_ACTIVE_LIMITS: list[int] = []
_BLAS_BASELINE_CM: Any = None
_BLAS_CURRENT_LIMIT: int | None = None


def _clear_forked_caches() -> None:
    global _JOBLIB_LOCK, _JOBLIB_PINNED_THREADS
    global _BLAS_REF_LOCK, _BLAS_BASELINE_CM, _BLAS_CURRENT_LIMIT
    _JOBLIB_LOCK = threading.Lock()
    _JOBLIB_STATE_CACHE.clear()
    _JOBLIB_PINNED_THREADS = None
    _BLAS_REF_LOCK = threading.Lock()
    _BLAS_ACTIVE_LIMITS.clear()
    _BLAS_BASELINE_CM = None
    _BLAS_CURRENT_LIMIT = None


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_clear_forked_caches)

__all__ = [
    "ALL_KNOWN_BACKENDS",
    "BUILTIN_BACKENDS",
    "DISTRIBUTED_BACKENDS",
    "BuiltInThreadExecutor",
    "builtin_parallel_map",
    "normalize_backend",
]


def normalize_backend(name: str) -> str:
    """Normalize backend aliases to canonical names."""
    key = str(name).strip().lower()
    return _BACKEND_ALIASES.get(key, key)


def _detect_available_cpus() -> int:
    """Detect available CPU cores respecting cgroup affinity and Slurm."""
    candidates: list[int] = []
    if hasattr(os, "sched_getaffinity"):
        with contextlib.suppress(OSError, AttributeError):
            aff = len(os.sched_getaffinity(0))  # type: ignore[attr-defined]
            if aff > 0:
                candidates.append(aff)
    for env_key in ("SLURM_CPUS_PER_TASK", "SLURM_CPUS_ON_NODE"):
        raw = os.environ.get(env_key, "").strip()
        if not raw:
            continue
        # Slurm values can be plain ints or expressions like "32(x2)".
        head = raw.split("(")[0].split(",")[0].strip()
        if head.isdigit() and int(head) > 0:
            candidates.append(int(head))
            break
    if candidates:
        return max(1, min(candidates))
    return max(1, os.cpu_count() or 1)


def _validate_workers(workers: int | None) -> int | None:
    """Validate ``workers``: ``None``, ``-1``, ``0``, or positive ``int``."""
    if workers is None:
        return None
    if isinstance(workers, bool) or not isinstance(workers, int):
        raise TypeError(
            f"workers must be an int or None, got {type(workers).__name__} "
            f"({workers!r})."
        )
    if workers < -1:
        raise ValueError(f"workers must be >= -1 or None, got {workers!r}.")
    return workers


def _validate_chunksize(chunksize: int | None) -> int | None:
    """Validate ``chunksize``: ``None`` or positive ``int``."""
    if chunksize is None:
        return None
    if isinstance(chunksize, bool) or not isinstance(chunksize, int):
        raise TypeError(
            f"chunksize must be a positive int or None, got "
            f"{type(chunksize).__name__} ({chunksize!r})."
        )
    if chunksize <= 0:
        raise ValueError(f"chunksize must be >= 1, got {chunksize!r}.")
    return chunksize


def _resolve_nworkers(workers: int | None, n_items: int | None = None) -> int:
    w = _validate_workers(workers)
    n = _detect_available_cpus() if w is None or w <= 0 else w
    if n_items is not None:
        return max(1, min(n, max(1, n_items)))
    return max(1, n)


@contextlib.contextmanager
def _scoped_blas_limit(thread_limit: int | None) -> Iterator[None]:
    """Thread-safe ref-counted BLAS thread limit without env mutation."""
    global _BLAS_BASELINE_CM, _BLAS_CURRENT_LIMIT
    if thread_limit is None:
        yield
        return
    try:
        from threadpoolctl import threadpool_limits  # type: ignore[import-not-found]
    except ImportError:
        yield
        return

    lim = max(1, int(thread_limit))
    with _BLAS_REF_LOCK:
        _BLAS_ACTIVE_LIMITS.append(lim)
        target = min(_BLAS_ACTIVE_LIMITS)
        if _BLAS_BASELINE_CM is None:
            cm = threadpool_limits(limits=target)
            cm.__enter__()
            _BLAS_BASELINE_CM = cm
            _BLAS_CURRENT_LIMIT = target
        elif target != _BLAS_CURRENT_LIMIT:
            threadpool_limits(limits=target)
            _BLAS_CURRENT_LIMIT = target
    try:
        yield
    finally:
        with _BLAS_REF_LOCK:
            with contextlib.suppress(ValueError):
                _BLAS_ACTIVE_LIMITS.remove(lim)
            if not _BLAS_ACTIVE_LIMITS:
                cm_exit = _BLAS_BASELINE_CM
                _BLAS_BASELINE_CM = None
                _BLAS_CURRENT_LIMIT = None
                if cm_exit is not None:
                    cm_exit.__exit__(None, None, None)
            else:
                new_target = min(_BLAS_ACTIVE_LIMITS)
                if new_target != _BLAS_CURRENT_LIMIT:
                    threadpool_limits(limits=new_target)
                    _BLAS_CURRENT_LIMIT = new_target


def _pin_worker_blas_threads(worker_threads: int | None) -> None:
    if worker_threads is None:
        return
    limit = str(max(1, int(worker_threads)))
    for key in _BLAS_ENV_VARS:
        os.environ[key] = limit
    try:
        from threadpoolctl import threadpool_limits  # type: ignore[import-not-found]
    except ImportError:
        return
    threadpool_limits(limits=max(1, int(worker_threads)))


class BuiltInThreadExecutor:
    """Thread-pool context manager matching ``ThreadExecutor``."""

    def __init__(
        self,
        nworkers: int | None = None,
        *,
        thread_limit: int | None = 1,
    ) -> None:
        self._nworkers = _resolve_nworkers(nworkers)
        self._thread_limit = thread_limit
        self._limit_cm: contextlib.AbstractContextManager[Any] | None = None
        self._pool: ThreadPoolExecutor | None = None

    def __enter__(self) -> BuiltInThreadExecutor:
        cm = _scoped_blas_limit(self._thread_limit)
        cm.__enter__()
        try:
            self._pool = ThreadPoolExecutor(max_workers=self._nworkers)
        except BaseException:
            cm.__exit__(None, None, None)
            raise
        self._limit_cm = cm
        return self

    def map[T, R](
        self,
        fn: Callable[[T], R],
        items: Iterable[T],
        chunksize: int | None = None,
    ) -> list[R]:
        """Apply ``fn`` across ``items`` using the active thread pool."""
        _validate_chunksize(chunksize)
        if self._pool is None:
            raise RuntimeError(
                "BuiltInThreadExecutor must be entered as a context manager."
            )
        return list(self._pool.map(fn, items))

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        try:
            if self._pool is not None:
                self._pool.shutdown(wait=True)
                self._pool = None
        finally:
            if self._limit_cm is not None:
                self._limit_cm.__exit__(exc_type, exc, tb)
                self._limit_cm = None


def _init_mp_worker(
    worker_threads: int | None,
    fn: Callable[..., Any],
    has_state: bool,
    shared_state: Any,
    state_factory: Callable[[Any], Any] | None,
) -> None:
    _pin_worker_blas_threads(worker_threads)
    _WORKER_STATE.clear()
    _WORKER_STATE["fn"] = fn
    _WORKER_STATE["has_state"] = has_state
    if has_state:
        _WORKER_STATE["state"] = (
            state_factory(shared_state)
            if state_factory is not None
            else shared_state
        )


def _run_mp_item(item: Any) -> Any:
    fn = _WORKER_STATE["fn"]
    if _WORKER_STATE["has_state"]:
        return fn(item, _WORKER_STATE["state"])
    return fn(item)


def _run_joblib_chunk(
    fn: Callable[..., Any],
    chunk: list[Any],
    has_state: bool,
    token: str | None,
    shared_state: Any,
    state_factory: Callable[[Any], Any] | None,
    worker_threads: int | None,
) -> list[Any]:
    global _JOBLIB_PINNED_THREADS
    is_worker_proc = multiprocessing.current_process().name != "MainProcess"
    if is_worker_proc:
        with _JOBLIB_LOCK:
            if (
                worker_threads is not None
                and worker_threads != _JOBLIB_PINNED_THREADS
            ):
                _pin_worker_blas_threads(worker_threads)
                _JOBLIB_PINNED_THREADS = worker_threads
        blas_cm: contextlib.AbstractContextManager[Any] = (
            contextlib.nullcontext()
        )
    else:
        # Running inside the main process (e.g. joblib threading backend):
        # never mutate os.environ; use a scoped, ref-counted BLAS limit.
        blas_cm = _scoped_blas_limit(worker_threads)

    with blas_cm:
        if not has_state:
            return [fn(item) for item in chunk]
        if token is None:
            raise RuntimeError("Internal error: missing joblib state token.")
        with _JOBLIB_LOCK:
            if token not in _JOBLIB_STATE_CACHE:
                state = (
                    state_factory(shared_state)
                    if state_factory is not None
                    else shared_state
                )
                _JOBLIB_STATE_CACHE[token] = state
                _JOBLIB_STATE_CACHE.move_to_end(token)
                while len(_JOBLIB_STATE_CACHE) > _JOBLIB_CACHE_LIMIT:
                    _JOBLIB_STATE_CACHE.popitem(last=False)
            else:
                _JOBLIB_STATE_CACHE.move_to_end(token)
                state = _JOBLIB_STATE_CACHE[token]
        return [fn(item, state) for item in chunk]


def builtin_parallel_map[T, R](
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
    """Execute ``fn`` over ``items`` using built-in local backends.

    Supports ``serial``, ``thread``, ``multiprocessing`` (``process``), and
    ``joblib``. Distributed backends (``ray``, ``dask``, ``dask-mpi``,
    ``mpi``) raise an :class:`ImportError` pointing to
    ``pip install 'graphatoms[arrayff]'``.
    """
    resolved = normalize_backend(backend)
    if resolved in DISTRIBUTED_BACKENDS:
        raise ImportError(
            f"Backend {resolved!r} requires optional dependency "
            "'arrayff>=0.4.0'; install with "
            "`pip install 'graphatoms[arrayff]'`."
        )
    if resolved not in BUILTIN_BACKENDS:
        raise ValueError(
            f"Unknown backend {backend!r}; expected one of "
            f"{ALL_KNOWN_BACKENDS}."
        )
    _validate_workers(workers)
    valid_chunk = _validate_chunksize(chunksize)

    seq = list(items)
    if not seq:
        return []

    has_state = shared_state is not None or state_factory is not None
    n_workers = _resolve_nworkers(workers, len(seq))
    if resolved == "serial" or n_workers == 1 or len(seq) <= 1:
        if not has_state:
            return [fn(item) for item in seq]
        state = (
            state_factory(shared_state)
            if state_factory is not None
            else shared_state
        )
        return [fn(item, state) for item in seq]

    if resolved == "thread":
        if not has_state:
            with BuiltInThreadExecutor(
                nworkers=n_workers, thread_limit=worker_threads
            ) as executor:
                return executor.map(fn, seq, chunksize=valid_chunk)
        state = (
            state_factory(shared_state)
            if state_factory is not None
            else shared_state
        )
        with BuiltInThreadExecutor(
            nworkers=n_workers, thread_limit=worker_threads
        ) as executor:
            return executor.map(
                lambda item: fn(item, state), seq, chunksize=valid_chunk
            )

    chunk = (
        max(1, min(64, len(seq) // (n_workers * 4)))
        if valid_chunk is None
        else valid_chunk
    )

    if resolved == "multiprocessing":
        ctx = multiprocessing.get_context(mp_context or "spawn")
        with ProcessPoolExecutor(
            max_workers=n_workers,
            mp_context=ctx,
            initializer=_init_mp_worker,
            initargs=(
                worker_threads,
                fn,
                has_state,
                shared_state,
                state_factory,
            ),
        ) as pool:
            return list(pool.map(_run_mp_item, seq, chunksize=chunk))

    # joblib backend: chunk items so shared_state is pickled once per chunk
    # rather than once per item.
    from joblib import Parallel, delayed

    token = uuid.uuid4().hex if has_state else None
    chunks = [seq[i : i + chunk] for i in range(0, len(seq), chunk)]
    chunk_results = Parallel(
        n_jobs=n_workers,
        prefer="processes",
        batch_size=1,  # type: ignore[arg-type]
    )(
        delayed(_run_joblib_chunk)(
            fn,
            part,
            has_state,
            token,
            shared_state,
            state_factory,
            worker_threads,
        )
        for part in chunks
    )
    out: list[R] = []
    for part_out in cast(list[list[R]], chunk_results):
        out.extend(part_out)
    return out
