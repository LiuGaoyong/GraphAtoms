"""Domain parallel helpers with optional ``arrayff.parallel`` acceleration.

Preferentially delegates parallel execution to optional :mod:`arrayff.parallel`
(``arrayff>=0.4.0``, unlocking distributed ``ray``, ``dask``, ``dask-mpi``, and
``mpi`` backends in addition to local executors) when installed, and seamlessly
falls back to :mod:`graphatoms._parallel_builtin` (``serial``, ``thread``,
``multiprocessing``, ``joblib`` with BLAS thread pinning) otherwise.
"""

from __future__ import annotations

import os
import warnings
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any

from graphatoms._arrayff import get_arrayff_parallel
from graphatoms._parallel_builtin import (
    ALL_KNOWN_BACKENDS,
    BuiltInThreadExecutor,
    builtin_parallel_map,
    normalize_backend as _builtin_normalize_backend,
)

__all__ = [
    "canonical_keys",
    "from_ase_many",
    "local_adsorption_keys",
    "match_many",
    "match_targets",
    "parallel_map",
    "select_clusters_many",
]


def _warn_deprecated(name: str, replacement: str) -> None:
    warnings.warn(
        f"graphatoms.parallel.{name} is deprecated; use {replacement} instead.",
        DeprecationWarning,
        stacklevel=3,
    )


def _thread_executor(
    nworkers: int | None = None,
    *,
    thread_limit: int | None = 1,
) -> Any:
    """Return ``arrayff.parallel.ThreadExecutor`` or built-in fallback."""
    aff_par = get_arrayff_parallel()
    if aff_par is not None:
        return aff_par.ThreadExecutor(
            nworkers=nworkers, thread_limit=thread_limit
        )
    return BuiltInThreadExecutor(nworkers=nworkers, thread_limit=thread_limit)


def _dispatch_parallel_map[T, R](
    fn: Callable[..., R],
    items: Iterable[T],
    *,
    backend: str = "multiprocessing",
    workers: int = 1,
    shared_state: Any = None,
    state_factory: Callable[[Any], Any] | None = None,
    chunksize: int | None = None,
    worker_threads: int | None = 1,
    mp_context: str | None = "spawn",
) -> list[R]:
    """Dispatch to ``arrayff.parallel.parallel_map`` or built-in fallback."""
    aff_par = get_arrayff_parallel()
    if aff_par is not None:
        return aff_par.parallel_map(
            fn,
            items,
            backend=backend,
            workers=workers,
            shared_state=shared_state,
            state_factory=state_factory,
            chunksize=chunksize,
            worker_threads=worker_threads,
            mp_context=mp_context,
        )
    return builtin_parallel_map(
        fn,
        items,
        backend=backend,
        workers=workers,
        shared_state=shared_state,
        state_factory=state_factory,
        chunksize=chunksize,
        worker_threads=worker_threads,
        mp_context=mp_context,
    )


def _normalize_and_validate_backend(
    backend: str,
    *,
    default_auto: str,
) -> tuple[str, Any | None]:
    aff_par = get_arrayff_parallel()
    if aff_par is not None:
        resolved = (
            default_auto
            if backend == "auto"
            else aff_par.normalize_backend(backend)
        )
        if resolved not in aff_par.EXECUTOR_BACKENDS:
            raise ValueError(
                f"Unknown backend {backend!r}; expected 'auto' or one of "
                f"{aff_par.EXECUTOR_BACKENDS}."
            )
        return resolved, aff_par
    resolved = (
        default_auto
        if backend == "auto"
        else _builtin_normalize_backend(backend)
    )
    if resolved not in ALL_KNOWN_BACKENDS:
        raise ValueError(
            f"Unknown backend {backend!r}; expected 'auto' or one of "
            f"{ALL_KNOWN_BACKENDS}."
        )
    return resolved, None


def _run_map[T, R](
    fn: Callable[..., R],
    items: Iterable[T],
    *,
    workers: int = 1,
    backend: str = "auto",
    default_auto: str = "thread",
    shared_state: Any = None,
    state_factory: Callable[[Any], Any] | None = None,
    chunksize: int | None = None,
) -> list[R]:
    resolved, aff_par = _normalize_and_validate_backend(
        backend, default_auto=default_auto
    )
    if aff_par is None and resolved not in (
        "serial",
        "thread",
        "multiprocessing",
        "joblib",
    ):
        raise ImportError(
            f"Backend {resolved!r} requires optional dependency "
            "'arrayff>=0.4.0'; install with "
            "`pip install 'graphatoms[arrayff]'`."
        )
    seq = list(items)
    if not seq:
        return []
    if workers == 1 or len(seq) <= 1:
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
        workers=workers,
        shared_state=shared_state,
        state_factory=state_factory,
        chunksize=chunksize,
        worker_threads=1,
        mp_context="spawn",
    )


def parallel_map[T, R](
    fn: Callable[[T], R],
    items: Iterable[T],
    *,
    workers: int = 1,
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


def _from_ase_worker(
    args: tuple[Any, Any, Mapping[str, Any] | None, bool, dict[str, Any]],
) -> Any:
    atoms, cls, parse_bonds, parse_outer, kwargs = args
    if cls is None:
        from graphatoms.system import System

        cls = System
    return cls.from_ase(
        atoms,
        parse_bonds=parse_bonds,
        parse_atoms_is_outer_or_not=parse_outer,
        **kwargs,
    )


def from_ase_many(
    atoms_list: Iterable[Any],
    *,
    cls: Any = None,
    parse_bonds: Mapping[str, Any] | None = {"method": "raw"},
    parse_atoms_is_outer_or_not: bool = False,
    workers: int = 1,
    backend: str = "auto",
    **kwargs: Any,
) -> list[Any]:
    """Convert many ``ase.Atoms`` objects into ``SysGraph``/``System``."""
    tasks = [
        (atoms, cls, parse_bonds, parse_atoms_is_outer_or_not, kwargs)
        for atoms in atoms_list
    ]
    return _run_map(
        _from_ase_worker,
        tasks,
        workers=workers,
        backend=backend,
        default_auto="thread",
    )


def _canonical_key_worker(args: tuple[Any, str, int | None]) -> str:
    system, method, distance_digits = args
    if distance_digits is None:
        return system.get_canonical_key(method)
    return system.get_canonical_key(method, distance_digits=distance_digits)


def canonical_keys(
    systems: Iterable[Any],
    *,
    method: str = "bliss",
    distance_digits: int | None = None,
    workers: int = 1,
    backend: str = "process",
) -> list[str]:
    """Compute canonical keys for many systems in parallel."""
    tasks = [(sys, method, distance_digits) for sys in systems]
    return _run_map(
        _canonical_key_worker,
        tasks,
        workers=workers,
        backend=backend,
        default_auto="multiprocessing",
    )


def _local_key_shared_worker(
    item: tuple[Any, Any],
    state: tuple[Any, dict[str, Any]],
) -> Any:
    structure, is_adsorbate = item
    reference, kwargs = state
    from graphatoms.system.local_key import local_adsorption_key

    if reference is None:
        return local_adsorption_key(
            structure, is_adsorbate=is_adsorbate, **kwargs
        )
    return local_adsorption_key(
        structure,
        is_adsorbate=is_adsorbate,
        reference=reference,
        **kwargs,
    )


def local_adsorption_keys(
    structures: Iterable[Any],
    *,
    reference: Any = None,
    is_adsorbate: Any = None,
    workers: int = 1,
    backend: str = "process",
    **kwargs: Any,
) -> list[Any]:
    """Compute local adsorption canonical keys for many configurations.

    A single :class:`SubstrateReference` is built once and broadcast once per
    worker across local backends (``serial``, ``thread``, ``process``,
    ``joblib``) and, when optional ``arrayff>=0.4.0`` is installed,
    distributed backends (``ray``, ``dask``, ``dask-mpi``, ``mpi``) so
    clean-substrate WL ranks are never recomputed per structure.
    """
    from graphatoms.system.local_key import SubstrateReference

    items = list(structures)
    if not items:
        return []
    if reference is not None and not isinstance(reference, SubstrateReference):
        reference = SubstrateReference.from_substrate(
            reference,
            parse_bonds=kwargs.get("parse_bonds"),
            pair_overrides=kwargs.get("pair_overrides"),
        )
    masks: list[Any]
    if is_adsorbate is None:
        masks = [None] * len(items)
    elif (
        isinstance(is_adsorbate, Sequence)
        and not isinstance(is_adsorbate, (str, bytes))
        and len(is_adsorbate) == len(items)
        and not isinstance(is_adsorbate[0], bool)
        and (
            isinstance(is_adsorbate[0], (Sequence, int))
            or hasattr(is_adsorbate[0], "shape")
        )
    ):
        masks = list(is_adsorbate)
    else:
        masks = [is_adsorbate] * len(items)

    return _run_map(
        _local_key_shared_worker,
        list(zip(items, masks, strict=True)),
        workers=workers,
        backend=backend,
        default_auto="multiprocessing",
        shared_state=(reference, kwargs),
    )


def _match_many_shared_worker(
    pattern: Any,
    state: tuple[Any, dict[str, Any]],
) -> Any:
    target, kwargs = state
    return target.get_match_mode(pattern, **kwargs)


def _match_targets_shared_worker(
    target: Any,
    state: tuple[Any, dict[str, Any]],
) -> Any:
    pattern, kwargs = state
    return target.get_match_mode(pattern, **kwargs)


def match_many(
    target: Any,
    patterns: Iterable[Any],
    *,
    workers: int = 1,
    backend: str = "auto",
    **kwargs: Any,
) -> list[Any]:
    """Match many patterns against one target system."""
    pats = list(patterns)
    if backend != "auto":
        kwargs = dict(kwargs)
        kwargs["backend"] = backend
    sub_backend = kwargs.get("backend", "igraph")
    if workers == 1 or len(pats) <= 1:
        return [target.get_match_mode(pat, **kwargs) for pat in pats]
    allowed_fast = {
        "backend",
        "algorithm",
        "only_number_color",
        "induced",
        "return_match_target",
        "only_count",
        "unique_sites",
    }
    if (
        sub_backend == "rdkit"
        and not kwargs.get("use_itlee", False)
        and not kwargs.get("return_metrics", False)
        and set(kwargs) <= allowed_fast
    ):
        return _match_many_rdkit_threads(
            target, pats, workers=workers, **kwargs
        )
    par_backend = "thread" if sub_backend == "rdkit" else "multiprocessing"
    return _run_map(
        _match_many_shared_worker,
        pats,
        workers=workers,
        backend=par_backend,
        shared_state=(target, kwargs),
    )


def _match_many_rdkit_threads(
    target: Any,
    patterns: list[Any],
    *,
    workers: int,
    **kwargs: Any,
) -> list[Any]:
    import numpy as np

    from graphatoms.system.bonds import (
        BondGraph,
        count_match_sites,
        deduplicate_match_sites,
        match_rows_to_sparse,
    )
    from graphatoms.system.subiso import SubgraphMatcher

    only_number_color = bool(kwargs.get("only_number_color", False))
    induced = bool(kwargs.get("induced", True))
    return_match_target = kwargs.get("return_match_target", False)
    only_count = bool(kwargs.get("only_count", False))
    unique_sites = bool(kwargs.get("unique_sites", False))
    target_colors = target.numbers if only_number_color else target.node_colors
    matcher = SubgraphMatcher(
        target.P,
        target_colors,
        backend="rdkit",
        algorithm="vf2",
        induced=induced,
    )
    if not isinstance(target, BondGraph) or not isinstance(
        patterns[0], BondGraph
    ):
        raise TypeError("match_many expects BondGraph/SysGraph objects.")

    def run_one(pat: Any) -> Any:
        pattern_colors = pat.numbers if only_number_color else pat.node_colors
        rows = matcher.match(pat.P, pattern_colors)
        if len(rows) == 0:
            return None
        if only_count:
            return count_match_sites(rows)
        if unique_sites:
            rows = deduplicate_match_sites(rows)
        if return_match_target == "sparse":
            return match_rows_to_sparse(rows, target.natoms)
        if return_match_target:
            warnings.warn(
                "return_match_target=True returns a dense "
                "(N_match, N_system) array that uses O(N_match * N_system) "
                "memory.",
                DeprecationWarning,
                stacklevel=3,
            )
            out = -np.ones((len(rows), target.natoms), dtype=int)
            out[np.arange(len(rows))[:, None], rows] = np.arange(
                pat.natoms, dtype=int
            )
            return out
        return rows

    n_workers = os.cpu_count() or 1 if int(workers) <= 0 else int(workers)
    n_workers = max(1, min(n_workers, len(patterns)))
    with _thread_executor(nworkers=n_workers, thread_limit=1) as executor:
        return executor.map(run_one, patterns)


def match_targets(
    targets: Iterable[Any],
    pattern: Any,
    *,
    workers: int = 1,
    backend: str = "auto",
    **kwargs: Any,
) -> list[Any]:
    """Match one pattern against many target systems in parallel."""
    tgts = list(targets)
    if backend != "auto":
        kwargs = dict(kwargs)
        kwargs["backend"] = backend
    sub_backend = kwargs.get("backend", "igraph")
    par_backend = "thread" if sub_backend == "rdkit" else "multiprocessing"
    return _run_map(
        _match_targets_shared_worker,
        tgts,
        workers=workers,
        backend=par_backend,
        shared_state=(pattern, kwargs),
    )


def _build_cluster_worker_state(
    raw: tuple[
        Any, str, float | int | None, float | int | None, dict[str, Any]
    ],
) -> tuple[Any, dict[str, Any]]:
    system, method, max_moved_threshold, env_threshold, kwargs = raw
    neighbor_ids = (
        None
        if system.pair is None or system.nbonds == 0
        else system._BondGraph__NEIGHBOR_CSR
    )
    spatial_index = None
    if method == "distance" and "spatial_index" not in kwargs:
        from graphatoms.geometry.neighbors import MICKDTree

        env = 15.0 if env_threshold is None else float(env_threshold)
        spatial_index = MICKDTree(
            system.positions,
            cell=system.ase_cell.array,
            pbc=system.ase_pbc,
            cutoff=env,
        )
    return system, {
        "method": method,
        "max_moved_threshold": max_moved_threshold,
        "env_threshold": env_threshold,
        "neighbor_ids": neighbor_ids,
        "spatial_index": spatial_index,
        **kwargs,
    }


def _select_cluster_shared_worker(
    core: Any,
    state: tuple[Any, dict[str, Any]],
) -> Any:
    from graphatoms.system.cluster import Cluster

    system, kwargs = state
    return Cluster.from_select(system, core, **kwargs)


def select_clusters_many(
    system: Any,
    cores: Iterable[Any],
    *,
    method: str = "distance",
    max_moved_threshold: float | int | None = None,
    env_threshold: float | int | None = None,
    workers: int = 1,
    backend: str = "thread",
    **kwargs: Any,
) -> list[Any]:
    """Select a :class:`Cluster` around each core in parallel."""
    _warn_deprecated("select_clusters_many", "Cluster.batch_from_select")
    core_list = list(cores)
    if not core_list:
        return []
    resolved, _ = _normalize_and_validate_backend(
        backend, default_auto="thread"
    )
    if resolved in ("serial", "thread") and set(kwargs) <= {
        "spatial_index",
        "unwrap_to_core",
        "as_isolated_cluster",
    }:
        from graphatoms.system.cluster import Cluster

        return Cluster.batch_from_select(
            system,
            core_list,
            method=method,  # type: ignore[arg-type]
            max_moved_threshold=max_moved_threshold,
            env_threshold=env_threshold,
            workers=1 if resolved == "serial" else workers,
            **kwargs,
        )
    return _run_map(
        _select_cluster_shared_worker,
        core_list,
        workers=workers,
        backend=resolved,
        shared_state=(
            system,
            method,
            max_moved_threshold,
            env_threshold,
            kwargs,
        ),
        state_factory=_build_cluster_worker_state,
    )
