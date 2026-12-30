"""Wall-clock benchmark of the main GraphAtoms workloads.

Scenarios (each timed on a fresh object, so ``cached_property`` values are
never reused between repetitions):

* ``from_ase_raw``     ``SysGraph.from_ase(atoms)`` (bond list only)
* ``from_ase_outer``   ``System.from_ase(atoms, parse_atoms_is_outer_or_not=
  True)``
* ``hash``             ``System.hash`` (Weisfeiler-Lehman, depth 3)
* ``bliss``            ``System.get_canonical_key("bliss")``
* ``site_core``        ``System.get_site_core()`` (``hash`` warmed first)
* ``update_geometry``  ``System.update_geometry(positions + 0.01)``
* ``itlee_rows``       ``itlee_check_rows`` on a 12-atom pattern vs
  ``max(2000, 2 * n)`` candidate rows

Inputs are Pt(111) slabs with 10 A vacuum: 100, 1000 and 10000 atoms.

Usage (from the repository root)::

    uv run python benchmarks/bench.py                      # all, 3 reps
    uv run python benchmarks/bench.py --sizes 100 1000 --reps 5
    uv run python benchmarks/bench.py --scenarios hash bliss --json out.json

To benchmark another source tree (e.g. a baseline copy), put its ``src``
directory first on ``PYTHONPATH``; the script prints the imported package
path so you can check which tree was measured::

    PYTHONPATH=/tmp/ga-perf-base/src uv run python benchmarks/bench.py

Each line of output is ``scenario n median min max reps`` in seconds.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from collections.abc import Callable
from typing import Any

import numpy as np
from ase import Atoms
from ase.build import fcc111

import graphatoms
from graphatoms.system import SysGraph, System

SIZES: dict[int, tuple[int, int, int]] = {
    100: (5, 5, 4),
    1000: (10, 10, 10),
    10000: (25, 25, 16),
}
SCENARIOS = (
    "from_ase_raw",
    "from_ase_outer",
    "hash",
    "bliss",
    "site_core",
    "update_geometry",
    "itlee_rows",
)


def make_atoms(n: int) -> Atoms:
    """Return the Pt(111) slab with ``n`` atoms."""
    return fcc111("Pt", size=SIZES[n], vacuum=10.0)


class _Inputs:
    """Lazily built inputs shared by the scenarios of one size."""

    def __init__(self, n: int) -> None:
        self.n = n
        self.atoms = make_atoms(n)
        self._base: dict[str, Any] | None = None

    def base_dict(self) -> dict[str, Any]:
        if self._base is None:
            s = System.from_ase(self.atoms, parse_atoms_is_outer_or_not=True)
            self._base = s.to_dict()
        return self._base

    def fresh(self) -> System:
        return System.from_dict(self.base_dict())


def _setup(name: str, inp: _Inputs) -> Callable[[], object]:
    """Build the untimed state and return the timed call."""
    if name == "from_ase_raw":
        return lambda: SysGraph.from_ase(inp.atoms)
    if name == "from_ase_outer":
        return lambda: System.from_ase(
            inp.atoms, parse_atoms_is_outer_or_not=True
        )
    s = inp.fresh()
    if name == "hash":
        return lambda: s.hash
    if name == "bliss":
        return lambda: s.get_canonical_key("bliss")
    if name == "site_core":
        _ = s.hash
        return lambda: s.get_site_core()
    if name == "update_geometry":
        new_positions = s.positions + 0.01
        return lambda: s.update_geometry(new_positions)
    if name == "itlee_rows":
        from graphatoms.geometry.itlee import itlee_check_rows

        rng = np.random.default_rng(0)
        ref = np.asarray(inp.atoms.positions[:12], dtype=float).copy()
        m = max(2000, 2 * inp.n)
        cur = ref[None, :, :] + rng.normal(0.0, 0.02, size=(m, 12, 3))
        return lambda: itlee_check_rows(ref, cur, delta=0.35)
    raise ValueError(f"Unknown scenario: {name}")


def main() -> None:
    parser = argparse.ArgumentParser(description="GraphAtoms benchmark")
    parser.add_argument(
        "--sizes", type=int, nargs="+", default=sorted(SIZES), choices=SIZES
    )
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument(
        "--scenarios", nargs="+", default=list(SCENARIOS), choices=SCENARIOS
    )
    parser.add_argument("--json", default=None, help="write raw times here")
    args = parser.parse_args()
    if args.reps < 1:
        raise ValueError("--reps must be >= 1")

    print(f"# graphatoms from {graphatoms.__file__}", flush=True)
    print("# scenario n median min max reps", flush=True)
    raw: list[dict[str, Any]] = []
    for n in args.sizes:
        inp = _Inputs(n)
        for name in args.scenarios:
            times: list[float] = []
            for _ in range(args.reps):
                call = _setup(name, inp)
                t0 = time.perf_counter()
                call()
                times.append(time.perf_counter() - t0)
            raw.append({"scenario": name, "n": n, "times": times})
            print(
                f"{name:16s} {n:6d} {statistics.median(times):.6f} "
                f"{min(times):.6f} {max(times):.6f} {len(times)}",
                flush=True,
            )
    if args.json:
        with open(args.json, "w") as f:
            json.dump(raw, f, indent=1)


if __name__ == "__main__":
    main()
