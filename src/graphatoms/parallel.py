"""Parallel execution helpers for high-throughput GraphAtoms workflows.

The backend is chosen according to whether the operation releases the GIL:

* Numeric / NumPy / SciPy / ``cKDTree`` work releases the GIL and uses threads
  (low startup overhead, zero-copy sharing of NumPy arrays).
* ``igraph`` (BLISS/LAD/VF2) and ``pynauty`` hold the GIL, so batch operations
  use a process pool instead.  Our lazy imports keep worker startup small and
  ``__getstate__`` keeps pickled systems slim.

All existing single-object APIs keep ``workers=1`` by default to avoid
oversubscription inside external ``joblib`` / ``dask`` / MPI jobs.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
import multiprocessing
import os
from typing import Any, Literal

__all__ = [
    "canonical_keys",
    "from_ase_many",
    "local_adsorption_keys",
    "match_many",
    "match_targets",
    "parallel_map",
    "select_clusters_many",
]

_BLAS_ENV_VARS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


_WORKER_STATE: dict[str, Any] = {}


def _init_worker() -> None:
    """Restrict BLAS threads in workers to avoid oversubscription."""
    for key in _BLAS_ENV_VARS:
        os.environ.setdefault(key, "1")


def _process_map_with_init[T, R](
    fn: Callable[[T], R],
    seq: list[T],
    *,
    workers: int,
    initializer: Callable[..., None],
    initargs: tuple[Any, ...],
    chunksize: int | None = None,
) -> list[R]:
    """Run ``fn`` in a spawn process pool with once-per-worker shared state."""
    from concurrent.futures import ProcessPoolExecutor

    n_workers = os.cpu_count() or 1 if int(workers) <= 0 else int(workers)
    n_workers = max(1, min(n_workers, len(seq)))
    if chunksize is None:
        chunksize = max(1, len(seq) // (n_workers * 4))
    mp_ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(
        max_workers=n_workers,
        mp_context=mp_ctx,
        initializer=initializer,
        initargs=initargs,
    ) as executor:
        return list(executor.map(fn, seq, chunksize=chunksize))


def parallel_map[T, R](
    fn: Callable[[T], R],
    items: Iterable[T],
    *,
    workers: int = 1,
    backend: Literal["auto", "thread", "process"] = "auto",
    chunksize: int | None = None,
) -> list[R]:
    """Apply ``fn`` to ``items`` in parallel and return results in order.

    Args:
        fn: Picklable callable when ``backend="process"`` or ``"auto"`` falls
            back to processes.
        items: Input items.
        workers: Number of workers.  ``1`` runs serially with no pool
            overhead; ``<= 0`` uses ``os.cpu_count()``.
        backend: ``"thread"`` (``ThreadPoolExecutor``), ``"process"``
            (``ProcessPoolExecutor``) or ``"auto"`` (currently threads, which
            is safe for GIL-releasing numeric code; callers whose work is
            GIL-bound pass ``"process"`` explicitly).
        chunksize: Optional batch size for process execution. Defaults to
            ``max(1, len(items) // (workers * 4))``.

    Returns:
        List of results in the same order as ``items``.
    """
    seq = list(items)
    if workers == 1 or len(seq) <= 1:
        return [fn(item) for item in seq]
    n_workers = os.cpu_count() or 1 if int(workers) <= 0 else int(workers)
    n_workers = max(1, min(n_workers, len(seq)))
    if backend == "auto":
        backend = "thread"
    if backend not in ("thread", "process"):
        raise ValueError(
            f"backend must be 'auto', 'thread' or 'process', got {backend!r}."
        )
    if backend == "thread":
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=n_workers) as executor:
            return list(executor.map(fn, seq))
    from concurrent.futures import ProcessPoolExecutor

    if chunksize is None:
        chunksize = max(1, len(seq) // (n_workers * 4))
    mp_ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(
        max_workers=n_workers,
        mp_context=mp_ctx,
        initializer=_init_worker,
    ) as executor:
        return list(executor.map(fn, seq, chunksize=chunksize))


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
    backend: Literal["auto", "thread", "process"] = "auto",
    **kwargs: Any,
) -> list[Any]:
    """Convert many ``ase.Atoms`` objects into ``SysGraph``/``System`` objects.

    With ``parse_atoms_is_outer_or_not=True`` or large structures the raw
    ``cKDTree``/BLAS work releases the GIL and benefits from threads; pass
    ``backend="process"`` for CPU-bound pydantic/igraph dominated batches.
    """
    tasks = [
        (atoms, cls, parse_bonds, parse_atoms_is_outer_or_not, kwargs)
        for atoms in atoms_list
    ]
    return parallel_map(
        _from_ase_worker, tasks, workers=workers, backend=backend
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
    backend: Literal["auto", "thread", "process"] = "process",
) -> list[str]:
    """Compute canonical keys for many systems in parallel.

    BLISS and nauty hold the GIL, so ``backend="process"`` is the default.
    """
    tasks = [(sys, method, distance_digits) for sys in systems]
    return parallel_map(
        _canonical_key_worker, tasks, workers=workers, backend=backend
    )


def _local_adsorption_key_worker(
    args: tuple[Any, Any, Any, dict[str, Any]],
) -> str:
    structure, reference, is_adsorbate, kwargs = args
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


def _init_local_key_worker(
    reference: Any,
    kwargs: dict[str, Any],
) -> None:
    _init_worker()
    _WORKER_STATE.clear()
    _WORKER_STATE["reference"] = reference
    _WORKER_STATE["kwargs"] = kwargs


def _local_adsorption_key_shared_worker(args: tuple[Any, Any]) -> str:
    structure, is_adsorbate = args
    from graphatoms.system.local_key import local_adsorption_key

    reference = _WORKER_STATE["reference"]
    kwargs = _WORKER_STATE["kwargs"]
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
    backend: Literal["auto", "thread", "process"] = "process",
    **kwargs: Any,
) -> list[Any]:
    """Compute local adsorption canonical keys for many configurations.

    A single :class:`SubstrateReference` is built once and broadcast once per
    worker process (never duplicated per task over IPC) so clean-substrate WL
    ranks are never recomputed per structure.
    """
    from graphatoms.system.local_key import SubstrateReference

    items = list(structures)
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
        and len(items) > 0
        and not isinstance(is_adsorbate[0], bool)
        and (
            isinstance(is_adsorbate[0], (Sequence, int))
            or hasattr(is_adsorbate[0], "shape")
        )
    ):
        masks = list(is_adsorbate)
    else:
        masks = [is_adsorbate] * len(items)
    if workers == 1 or len(items) <= 1:
        return [
            _local_adsorption_key_worker((structure, reference, mask, kwargs))
            for structure, mask in zip(items, masks, strict=True)
        ]
    if backend in ("process", "auto"):
        return _process_map_with_init(
            _local_adsorption_key_shared_worker,
            list(zip(items, masks, strict=True)),
            workers=workers,
            initializer=_init_local_key_worker,
            initargs=(reference, kwargs),
        )
    tasks = [
        (structure, reference, mask, kwargs)
        for structure, mask in zip(items, masks, strict=True)
    ]
    return parallel_map(
        _local_adsorption_key_worker,
        tasks,
        workers=workers,
        backend=backend,
    )


def _match_pair_worker(args: tuple[Any, Any, dict[str, Any]]) -> Any:
    target, pattern, kwargs = args
    return target.get_match_mode(pattern, **kwargs)


def _init_match_many_worker(
    target: Any,
    kwargs: dict[str, Any],
) -> None:
    _init_worker()
    _WORKER_STATE.clear()
    _WORKER_STATE["target"] = target
    _WORKER_STATE["kwargs"] = kwargs


def _match_many_shared_worker(pattern: Any) -> Any:
    return _WORKER_STATE["target"].get_match_mode(
        pattern, **_WORKER_STATE["kwargs"]
    )


def match_many(
    target: Any,
    patterns: Iterable[Any],
    *,
    workers: int = 1,
    backend: str = "auto",
    **kwargs: Any,
) -> list[Any]:
    """Match many patterns against one target system.

    In process mode ``target`` is broadcast once per worker via pool
    initialization rather than pickled alongside every pattern, eliminating
    repeated IPC copies and target graph reconstruction on 10k-50k systems.

    Args:
        target: Target ``SysGraph`` / ``System``.
        patterns: Iterable of pattern ``BondGraph`` objects.
        workers: Number of workers (``1`` = serial).
        backend: Subgraph matching backend (``"igraph"``, ``"rdkit"``,
            ``"rustworkx"``, ``"networkx"`` or ``"auto"`` meaning use
            ``kwargs["backend"]`` if given else ``"igraph"``).
        **kwargs: Forwarded to :meth:`SysGraph.get_match_mode`.

    Returns:
        List of results in the same order as ``patterns``.
    """
    pats = list(patterns)
    if backend != "auto":
        kwargs = dict(kwargs)
        kwargs["backend"] = backend
    sub_backend = kwargs.get("backend", "igraph")
    if workers == 1 or len(pats) <= 1:
        return [target.get_match_mode(pat, **kwargs) for pat in pats]
    # RDKit target mol construction is reusable across patterns; a cached
    # SubgraphMatcher inside threads avoids rebuilding it per pattern.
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
    if sub_backend == "rdkit":
        tasks = [(target, pat, kwargs) for pat in pats]
        return parallel_map(
            _match_pair_worker,
            tasks,
            workers=workers,
            backend="thread",
        )
    return _process_map_with_init(
        _match_many_shared_worker,
        pats,
        workers=workers,
        initializer=_init_match_many_worker,
        initargs=(target, kwargs),
    )


def _match_many_rdkit_threads(
    target: Any,
    patterns: list[Any],
    *,
    workers: int,
    **kwargs: Any,
) -> list[Any]:
    import numpy as np
    from concurrent.futures import ThreadPoolExecutor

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
            import warnings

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
    with ThreadPoolExecutor(max_workers=n_workers) as executor:
        return list(executor.map(run_one, patterns))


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
    par_backend: Literal["auto", "thread", "process"] = (
        "thread" if sub_backend == "rdkit" else "process"
    )
    tasks = [(target, pattern, kwargs) for target in tgts]
    return parallel_map(
        _match_pair_worker, tasks, workers=workers, backend=par_backend
    )


def _select_cluster_worker(args: tuple[Any, Any, dict[str, Any]]) -> Any:
    system, core, kwargs = args
    from graphatoms.system.cluster import Cluster

    return Cluster.from_select(system, core, **kwargs)


def _init_select_cluster_worker(
    system: Any,
    method: str,
    max_moved_threshold: float | int | None,
    env_threshold: float | int | None,
    kwargs: dict[str, Any],
) -> None:
    _init_worker()
    _WORKER_STATE.clear()
    neighbor_ids = _symmetric_csr_neighbor_ids(system)
    spatial_index = None
    if method == "distance":
        from graphatoms.geometry.neighbors import MICKDTree

        env = 15.0 if env_threshold is None else float(env_threshold)
        spatial_index = MICKDTree(
            system.positions,
            cell=system.ase_cell.array,
            pbc=system.ase_pbc,
            cutoff=env,
        )
    _WORKER_STATE["system"] = system
    _WORKER_STATE["kwargs"] = {
        "method": method,
        "max_moved_threshold": max_moved_threshold,
        "env_threshold": env_threshold,
        "neighbor_ids": neighbor_ids,
        "spatial_index": spatial_index,
        **kwargs,
    }


def _select_cluster_shared_worker(core: Any) -> Any:
    from graphatoms.system.cluster import Cluster

    return Cluster.from_select(
        _WORKER_STATE["system"], core, **_WORKER_STATE["kwargs"]
    )


def _symmetric_csr_neighbor_ids(system: Any) -> tuple[Any, Any] | None:
    if system.pair is None or system.nbonds == 0:
        return None
    return system._BondGraph__NEIGHBOR_CSR


def select_clusters_many(
    system: Any,
    cores: Iterable[Any],
    *,
    method: str = "distance",
    max_moved_threshold: float | int | None = None,
    env_threshold: float | int | None = None,
    workers: int = 1,
    backend: Literal["auto", "thread", "process"] = "thread",
    **kwargs: Any,
) -> list[Any]:
    """Select a :class:`Cluster` around each core in parallel.

    Builds one :class:`MICKDTree` spatial index (for ``method="distance"``)
    and reuses the compact ``int32`` symmetric CSR adjacency across all cores,
    reducing batch complexity from ``O(S * N log N)`` to
    ``O(N log N + S * k log N)``.  In process mode ``system`` is broadcast once
    per worker instead of pickled with every core.
    """
    core_list = list(cores)
    if not core_list:
        return []
    if backend == "process" and workers != 1 and len(core_list) > 1:
        return _process_map_with_init(
            _select_cluster_shared_worker,
            core_list,
            workers=workers,
            initializer=_init_select_cluster_worker,
            initargs=(
                system,
                method,
                max_moved_threshold,
                env_threshold,
                kwargs,
            ),
        )
    neighbor_ids = _symmetric_csr_neighbor_ids(system)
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
    shared_kw = {
        "method": method,
        "max_moved_threshold": max_moved_threshold,
        "env_threshold": env_threshold,
        "neighbor_ids": neighbor_ids,
        "spatial_index": spatial_index,
        **kwargs,
    }
    tasks = [(system, core, shared_kw) for core in core_list]
    return parallel_map(
        _select_cluster_worker, tasks, workers=workers, backend=backend
    )
