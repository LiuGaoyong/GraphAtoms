"""Tests for parallel execution, arrayff probing, and Array API compat."""

from __future__ import annotations

import importlib
import os
import threading
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from ase.build import fcc111

from graphatoms.arrayapi import get_namespace
from graphatoms.parallel import (
    match_many,
    match_targets,
    parallel_map,
)
from graphatoms.parallel import _builtin as par_builtin
from graphatoms.parallel import _exec as par_exec
from graphatoms.system import Cluster, System
from graphatoms.utils import _arrayff as arrayff_mod


def test_exec_distributed_no_short_circuit_and_preserves_workers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, Any]] = []

    def fake_parallel_map(fn: Any, items: Any, **kw: Any) -> list[Any]:
        calls.append({"items": list(items), **kw})
        state = kw.get("shared_state")
        factory = kw.get("state_factory")
        if factory is not None:
            state = factory(state)
        if state is not None:
            return [fn(x, state) for x in items]
        return [fn(x) for x in items]

    fake_aff = SimpleNamespace(
        EXECUTOR_BACKENDS=(
            "serial",
            "thread",
            "multiprocessing",
            "joblib",
            "ray",
            "dask",
            "dask-mpi",
            "mpi",
        ),
        normalize_backend=par_builtin.normalize_backend,
        parallel_map=fake_parallel_map,
    )
    monkeypatch.setattr(par_exec, "get_arrayff_parallel", lambda: fake_aff)

    # 1) Distributed backends must NOT short-circuit when workers=1 or len<=1.
    for backend in ("ray", "dask", "dask-mpi", "mpi"):
        calls.clear()
        out = parallel_map(lambda x: x + 1, [41], workers=1, backend=backend)
        assert out == [42]
        assert len(calls) == 1
        assert calls[0]["backend"] == backend
        assert calls[0]["workers"] == 1

    # 2) Distributed backends pass workers=0 for None/0/-1 (arrayff 0.4.x
    #    cluster-auto convention) instead of clamping to local CPU count.
    for w in (None, 0, -1):
        calls.clear()
        out = parallel_map(lambda x: x * 2, [3, 4], workers=w, backend="ray")
        assert out == [6, 8]
        assert len(calls) == 1
        assert calls[0]["workers"] == 0

    # 3) "AUTO" and " Auto " normalize properly.
    out_auto = parallel_map(lambda x: x + 2, [1, 2], workers=1, backend="AUTO")
    assert out_auto == [3, 4]
    out_sp = parallel_map(lambda x: x + 2, [1, 2], workers=1, backend=" Auto ")
    assert out_sp == [3, 4]


def test_match_many_and_targets_rdkit_lad_parity_and_exec_backend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    slab = fcc111("Pt", size=(3, 3, 2), vacuum=8.0)
    sys_ = System.from_ase(slab, parse_bonds={"method": "raw"})
    cl1 = Cluster.from_select(sys_, [0], method="hop", max_moved_threshold=1)
    cl2 = Cluster.from_select(sys_, [1], method="hop", max_moved_threshold=1)

    # 1) backend="rdkit", algorithm="lad" behaves identically for workers=1 & 2.
    r1 = match_many(
        sys_, [cl1, cl2], workers=1, backend="rdkit", algorithm="lad"
    )
    r2 = match_many(
        sys_, [cl1, cl2], workers=2, backend="rdkit", algorithm="lad"
    )
    assert len(r1) == len(r2) == 2
    for a, b in zip(r1, r2, strict=True):
        assert a is not None and b is not None
        assert len(a) == len(b)

    # 2) exec_backend routes independently from subgraph backend.
    r_ser = match_many(
        sys_,
        [cl1, cl2],
        workers=2,
        backend="rdkit",
        exec_backend="serial",
        only_count=True,
    )
    r_thr = match_many(
        sys_,
        [cl1, cl2],
        workers=2,
        backend="rdkit",
        exec_backend="thread",
        only_count=True,
    )
    assert r_ser == r_thr

    t_ser = match_targets(
        [sys_, sys_],
        cl1,
        workers=2,
        backend="rdkit",
        exec_backend="serial",
        only_count=True,
    )
    t_thr = match_targets(
        [sys_, sys_],
        cl1,
        workers=2,
        backend="rdkit",
        exec_backend="thread",
        only_count=True,
    )
    assert t_ser == t_thr

    # 3) Distributed exec_backend dispatches via arrayff.parallel.
    seen_backends: list[str] = []

    def fake_parallel_map(fn: Any, items: Any, **kw: Any) -> list[Any]:
        seen_backends.append(kw["backend"])
        state = kw.get("shared_state")
        return [fn(x, state) for x in items]

    fake_aff = SimpleNamespace(
        EXECUTOR_BACKENDS=("serial", "thread", "multiprocessing", "ray"),
        normalize_backend=par_builtin.normalize_backend,
        parallel_map=fake_parallel_map,
    )
    monkeypatch.setattr(par_exec, "get_arrayff_parallel", lambda: fake_aff)
    out_dist = match_many(
        sys_,
        [cl1],
        workers=None,
        backend="igraph",
        exec_backend="ray",
        only_count=True,
    )
    assert seen_backends == ["ray"]
    assert out_dist == [r_ser[0]]


def test_builtin_fork_locks_env_isolation_and_input_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1) _clear_forked_caches replaces locks with fresh unlocked Lock objects.
    old_jlock = par_builtin._JOBLIB_LOCK
    old_block = par_builtin._BLAS_REF_LOCK
    old_jlock.acquire()
    old_block.acquire()
    try:
        par_builtin._clear_forked_caches()
        assert par_builtin._JOBLIB_LOCK is not old_jlock
        assert par_builtin._BLAS_REF_LOCK is not old_block
        assert par_builtin._JOBLIB_LOCK.acquire(blocking=False)
        par_builtin._JOBLIB_LOCK.release()
        assert par_builtin._BLAS_REF_LOCK.acquire(blocking=False)
        par_builtin._BLAS_REF_LOCK.release()
    finally:
        old_jlock.release()
        old_block.release()

    # 2) MainProcess joblib threading execution must NOT mutate OMP_NUM_THREADS.
    monkeypatch.setenv("OMP_NUM_THREADS", "7")
    res = par_builtin._run_joblib_chunk(
        lambda x: x + 1,
        [1, 2, 3],
        False,
        None,
        None,
        None,
        1,
    )
    assert res == [2, 3, 4]
    assert os.environ["OMP_NUM_THREADS"] == "7"

    # 3) Concurrent BuiltInThreadExecutor instances do not race on BLAS limits.
    errs: list[BaseException] = []

    def _run_exec() -> None:
        try:
            with par_builtin.BuiltInThreadExecutor(
                nworkers=2, thread_limit=1
            ) as ex:
                assert ex.map(lambda x: x * 2, [1, 2, 3]) == [2, 4, 6]
        except BaseException as exc:  # noqa: BLE001
            errs.append(exc)

    threads = [threading.Thread(target=_run_exec) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errs
    assert par_builtin._BLAS_ACTIVE_LIMITS == []

    # 4) Reject bool / < -1 workers and chunksize <= 0.
    for bad_w in (True, False):
        with pytest.raises(TypeError, match="workers"):
            par_builtin._resolve_nworkers(bad_w)
    for bad_neg in (-2, -10):
        with pytest.raises(ValueError, match="workers"):
            par_builtin._resolve_nworkers(bad_neg)
    for bad_chunk in (0, -1):
        with pytest.raises(ValueError, match="chunksize"):
            par_builtin.builtin_parallel_map(
                abs, [-1, 2], workers=1, backend="serial", chunksize=bad_chunk
            )
        with (
            par_builtin.BuiltInThreadExecutor(nworkers=1) as ex,
            pytest.raises(ValueError, match="chunksize"),
        ):
            ex.map(abs, [-1, 2], chunksize=bad_chunk)
    with pytest.raises(TypeError, match="chunksize"):
        par_builtin.builtin_parallel_map(
            abs, [-1, 2], workers=1, backend="serial", chunksize=False
        )


def test_arrayff_preserves_import_cause_and_thread_safe_reset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root_err = ModuleNotFoundError("simulated missing C extension")

    def boom(name: str) -> Any:
        if name.startswith("arrayff"):
            raise root_err
        return importlib.import_module(name)

    monkeypatch.setenv(arrayff_mod.ENV_VAR, "require")
    monkeypatch.setattr(arrayff_mod.importlib, "import_module", boom)
    arrayff_mod._reset_arrayff_cache()
    try:
        with pytest.raises(ImportError, match=r"arrayff>=0\.4\.0") as exc_info:
            arrayff_mod.get_arrayff_neighbors()
        assert exc_info.value.__cause__ is root_err

        with pytest.raises(ImportError, match=r"arrayff>=0\.4\.0") as exc_info2:
            arrayff_mod.get_arrayff_parallel()
        assert exc_info2.value.__cause__ is root_err
    finally:
        monkeypatch.delenv(arrayff_mod.ENV_VAR, raising=False)
        arrayff_mod._reset_arrayff_cache()

    # Concurrent probe + reset never leaks the internal _UNSET sentinel.
    leaked: list[Any] = []

    def _probe() -> None:
        for _ in range(50):
            m = arrayff_mod.get_arrayff_neighbors()
            if m is arrayff_mod._UNSET:
                leaked.append(m)

    def _reset() -> None:
        for _ in range(50):
            arrayff_mod._reset_arrayff_cache()

    t1 = threading.Thread(target=_probe)
    t2 = threading.Thread(target=_reset)
    t1.start()
    t2.start()
    t1.join()
    t2.join()
    assert not leaked


def test_arrayapi_compat_default_and_ndarray_subclass() -> None:
    from array_api_compat import numpy as compat_np

    arr = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    xp = get_namespace(arr)
    assert xp is compat_np
    # Array API standard finfo(arr) works on compat namespace (fails on raw np).
    assert xp.finfo(arr).bits == 64  # type: ignore[arg-type]
    assert int(xp.count_nonzero(arr)) == 3  # type: ignore[arg-type]
    assert xp.unique_values(arr).tolist() == [1.0, 2.0, 3.0]  # type: ignore[arg-type]
    assert get_namespace(arr, use_compat=False) is np

    # Custom np.ndarray subclass with its own __array_namespace__ is honored.
    custom_ns = SimpleNamespace(name="custom_ns")

    class _CustomArray(np.ndarray):
        def __array_namespace__(self, *, api_version: str | None = None) -> Any:
            del api_version
            return custom_ns

    sub = np.zeros(2).view(_CustomArray)
    assert get_namespace(sub) is custom_ns
    # Even when mixed with a plain np.ndarray, do not silently swallow subclass.
    with pytest.raises(TypeError):
        get_namespace(arr, sub)
