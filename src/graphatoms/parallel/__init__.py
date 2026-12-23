"""Domain parallel batch facades with optional ``arrayff.parallel`` support.

Low-level execution primitives live in :mod:`graphatoms.parallel._exec` and
:mod:`graphatoms.parallel._builtin` with zero top-level imports of
``geometry/`` or ``system/``, so lower layers can import them without cycles.
"""

from __future__ import annotations

import warnings
from collections.abc import Iterable, Mapping
from types import MappingProxyType
from typing import Any

from graphatoms.parallel._builtin import (
    DISTRIBUTED_BACKENDS,
    _resolve_nworkers,
)
from graphatoms.parallel._exec import (
    _normalize_and_validate_backend,
    _run_map,
    _thread_executor,
    parallel_map,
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

_DEFAULT_PARSE_BONDS: Mapping[str, Any] = MappingProxyType({"method": "raw"})


def _warn_deprecated(name: str, replacement: str) -> None:
    warnings.warn(
        f"graphatoms.parallel.{name} is deprecated; use {replacement} instead.",
        DeprecationWarning,
        stacklevel=3,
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
    parse_bonds: Mapping[str, Any] | None = _DEFAULT_PARSE_BONDS,
    parse_atoms_is_outer_or_not: bool = False,
    workers: int | None = 1,
    backend: str = "auto",
    **kwargs: Any,
) -> list[Any]:
    """Convert many ``ase.Atoms`` objects into ``SysGraph``/``System``."""
    bonds_cfg = None if parse_bonds is None else dict(parse_bonds)
    tasks = [
        (atoms, cls, bonds_cfg, parse_atoms_is_outer_or_not, kwargs)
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
    workers: int | None = 1,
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


def local_adsorption_keys(
    structures: Iterable[Any],
    *,
    reference: Any = None,
    is_adsorbate: Any = None,
    workers: int | None = 1,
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
    from graphatoms.system.local_key import (
        local_adsorption_keys as _local_keys,
    )

    return _local_keys(
        structures,
        is_adsorbate=is_adsorbate,
        reference=reference,
        workers=workers,
        backend=backend,
        **kwargs,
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
    workers: int | None = 1,
    backend: str = "auto",
    exec_backend: str = "auto",
    **kwargs: Any,
) -> list[Any]:
    """Match many patterns against one target system.

    Args:
        target: Full ``SysGraph`` / ``System`` target.
        patterns: Iterable of ``Cluster`` / pattern graphs.
        workers: Number of parallel workers (``None`` / ``0`` / ``-1`` auto).
        backend: Subgraph-isomorphism backend (``"auto"``, ``"igraph"``,
            ``"rdkit"``, etc.).
        exec_backend: Parallel execution backend (``"auto"``, ``"serial"``,
            ``"thread"``, ``"process"``, ``"joblib"``, or distributed
            ``"ray"``/``"dask"``/``"dask-mpi"``/``"mpi"`` with ``arrayff``).
        **kwargs: Additional keyword arguments forwarded to
            :meth:`SysGraph.get_match_mode`.
    """
    pats = list(patterns)
    if backend != "auto":
        kwargs = dict(kwargs)
        kwargs["backend"] = backend
    sub_backend = kwargs.get("backend", "igraph")
    default_exec = "thread" if sub_backend == "rdkit" else "multiprocessing"
    resolved_exec, _ = _normalize_and_validate_backend(
        exec_backend, default_auto=default_exec
    )
    if resolved_exec in DISTRIBUTED_BACKENDS:
        return _run_map(
            _match_many_shared_worker,
            pats,
            workers=workers,
            backend=resolved_exec,
            shared_state=(target, kwargs),
        )
    if not pats:
        return []
    n_workers = _resolve_nworkers(workers, len(pats))
    if resolved_exec == "serial" or n_workers == 1 or len(pats) <= 1:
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
        resolved_exec == "thread"
        and sub_backend == "rdkit"
        and not kwargs.get("use_itlee", False)
        and not kwargs.get("return_metrics", False)
        and set(kwargs) <= allowed_fast
    ):
        return _match_many_rdkit_threads(
            target, pats, workers=n_workers, **kwargs
        )
    return _run_map(
        _match_many_shared_worker,
        pats,
        workers=n_workers,
        backend=resolved_exec,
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

    if not isinstance(target, BondGraph) or not all(
        isinstance(pat, BondGraph) for pat in patterns
    ):
        raise TypeError("match_many expects BondGraph/SysGraph objects.")

    algorithm = kwargs.get("algorithm", "auto")
    if algorithm not in ("auto", "vf2", "lad"):
        raise ValueError(
            f"Unknown algorithm {algorithm!r}; "
            "expected 'auto', 'lad', or 'vf2'."
        )
    # Match subgraph_isomorphisms_between / get_match_mode (workers=1):
    # LAD is igraph-only, so normalize to VF2 for backend='rdkit'.

    return_match_target = kwargs.get("return_match_target", False)
    if return_match_target not in (False, True, "sparse"):
        raise ValueError(
            "return_match_target must be False, True, or 'sparse'; "
            f"got {return_match_target!r}."
        )

    if target.check_induced_graph():
        raise ValueError("Target must be a non-CN graph (System / SysGraph).")
    for pat in patterns:
        if pat.coordination is None:
            raise ValueError("Pattern must be a has-CN graph (Cluster).")
        if pat.natoms > target.natoms:
            raise ValueError(
                f"Pattern has more atoms ({pat.natoms}) than target "
                f"({target.natoms})."
            )

    only_number_color = bool(kwargs.get("only_number_color", False))
    induced = bool(kwargs.get("induced", True))
    only_count = bool(kwargs.get("only_count", False))
    unique_sites = bool(kwargs.get("unique_sites", False))

    if return_match_target is True and not only_count:
        warnings.warn(
            "return_match_target=True returns a dense "
            "(N_match, N_system) array that uses O(N_match * N_system) "
            "memory.",
            DeprecationWarning,
            stacklevel=3,
        )

    target_colors = target.numbers if only_number_color else target.node_colors
    matcher = SubgraphMatcher(
        target.P,
        target_colors,
        backend="rdkit",
        algorithm="vf2",
        induced=induced,
    )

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
        if return_match_target is True:
            out = -np.ones((len(rows), target.natoms), dtype=int)
            out[np.arange(len(rows))[:, None], rows] = np.arange(
                pat.natoms, dtype=int
            )
            return out
        return rows

    n_workers = _resolve_nworkers(workers, len(patterns))
    with _thread_executor(nworkers=n_workers, thread_limit=1) as executor:
        return executor.map(run_one, patterns)


def match_targets(
    targets: Iterable[Any],
    pattern: Any,
    *,
    workers: int | None = 1,
    backend: str = "auto",
    exec_backend: str = "auto",
    **kwargs: Any,
) -> list[Any]:
    """Match one pattern against many target systems in parallel.

    Args:
        targets: Iterable of full ``SysGraph`` / ``System`` targets.
        pattern: ``Cluster`` / pattern graph to match.
        workers: Number of parallel workers (``None`` / ``0`` / ``-1`` auto).
        backend: Subgraph-isomorphism backend (``"auto"``, ``"igraph"``,
            ``"rdkit"``, etc.).
        exec_backend: Parallel execution backend (``"auto"``, ``"serial"``,
            ``"thread"``, ``"process"``, ``"joblib"``, or distributed
            ``"ray"``/``"dask"``/``"dask-mpi"``/``"mpi"`` with ``arrayff``).
        **kwargs: Additional keyword arguments forwarded to
            :meth:`SysGraph.get_match_mode`.
    """
    tgts = list(targets)
    if backend != "auto":
        kwargs = dict(kwargs)
        kwargs["backend"] = backend
    sub_backend = kwargs.get("backend", "igraph")
    default_exec = "thread" if sub_backend == "rdkit" else "multiprocessing"
    return _run_map(
        _match_targets_shared_worker,
        tgts,
        workers=workers,
        backend=exec_backend,
        default_auto=default_exec,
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
        else system.get_neighbor_csr()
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
    workers: int | None = 1,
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
            workers=1 if resolved == "serial" else _resolve_nworkers(workers),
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
