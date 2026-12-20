"""Check that two GraphAtoms source trees give identical results.

The script runs itself once per source tree in a subprocess (with that
tree's ``src`` first on ``PYTHONPATH``), dumps the outputs of a fixed set of
inputs to a pickle, and compares the two dumps exactly (``np.array_equal``
for arrays, ``==`` for strings).

Compared quantities per input: ``hash``, ``hashes``, ``pair``,
``is_outer``, the bliss key ``get_canonical_key("bliss")`` and the
``get_site_core()`` site environments.  For ``get_site_core()`` we compare
the sorted WL environment signatures of each row rather than raw atom-index
masks: two symmetry-equivalent cycles in the same WL class are represented by
whichever atom-index triple is enumerated first, and that tie-breaking order
is an internal detail of igraph's LAD / our CSR cycle enumeration.

Usage (from the repository root)::

    # baseline copy vs. the working tree
    uv run python benchmarks/compare.py /tmp/ga-perf-base/src src

    # include the 10^4-atom slab (slow on old trees)
    uv run python benchmarks/compare.py /tmp/ga-perf-base/src src --large

The exit status is 0 when every quantity is equal and 1 otherwise.
"""

from __future__ import annotations

import argparse
import os
import pickle
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np


def _inputs(large: bool) -> dict[str, Any]:
    from ase.build import add_adsorbate, bulk, fcc111, molecule
    from ase.cluster import Octahedron

    cases: dict[str, Any] = {
        "pt_slab_100": fcc111("Pt", size=(5, 5, 4), vacuum=10.0),
        "pt_slab_1000": fcc111("Pt", size=(10, 10, 10), vacuum=10.0),
        "pd_octahedron": Octahedron("Pd", 6),
        "cu_bulk": bulk("Cu", "fcc", a=3.6, cubic=True).repeat((3, 3, 3)),
        "benzene": molecule("C6H6"),
    }
    s = fcc111("Pt", size=(4, 4, 4), vacuum=10.0)
    add_adsorbate(s, molecule("CO"), 1.9, "ontop")
    cases["pt_slab_co"] = s
    s = fcc111("Pt", size=(4, 4, 3), vacuum=8.0)
    s.numbers[::3] = 29
    add_adsorbate(s, molecule("H2O"), 2.0, "bridge")
    cases["ptcu_slab_h2o"] = s
    if large:
        cases["pt_slab_10000"] = fcc111("Pt", size=(25, 25, 16), vacuum=10.0)
    return cases


def _dump(out: str, large: bool) -> None:
    import graphatoms
    from graphatoms.system import System
    from graphatoms.utils.bytestool import hash_string

    res: dict[str, Any] = {"__file__": graphatoms.__file__}
    for name, atoms in _inputs(large).items():
        s = System.from_ase(atoms, parse_atoms_is_outer_or_not=True)
        res[f"{name}/pair"] = np.asarray(s.P).copy()
        res[f"{name}/is_outer"] = np.asarray(s.is_outer).copy()
        res[f"{name}/hash"] = s.hash
        res[f"{name}/hashes"] = list(s.hashes)
        res[f"{name}/bliss"] = s.get_canonical_key("bliss")
        if s.natoms <= 2000:
            try:
                site: Any = np.asarray(s.get_site_core()).copy()
            except Exception as e:  # noqa: BLE001
                # e.g. no outer atom at all: both trees must fail alike.
                res[f"{name}/site_core"] = f"raised {type(e).__name__}: {e}"
            else:
                if site.ndim == 2:
                    hashes = list(s.hashes)
                    res[f"{name}/site_core"] = sorted(
                        hash_string(
                            "|".join(
                                sorted(hashes[i] for i in np.flatnonzero(row))
                            )
                        )
                        for row in site
                    )
                else:
                    res[f"{name}/site_core"] = site
    Path(out).write_bytes(pickle.dumps(res))


def _equal(a: Any, b: Any) -> bool:
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        a, b = np.asarray(a), np.asarray(b)
        return a.shape == b.shape and bool(np.array_equal(a, b))
    return a == b


def _run(src: str, out: str, large: bool) -> None:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path(src).resolve())
    cmd = [sys.executable, __file__, "--dump", out]
    if large:
        cmd.append("--large")
    subprocess.run(cmd, env=env, check=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare two source trees")
    parser.add_argument("trees", nargs="*", help="two src directories")
    parser.add_argument("--large", action="store_true")
    parser.add_argument("--dump", default=None, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.dump:
        _dump(args.dump, args.large)
        return 0
    if len(args.trees) != 2:
        parser.error("give exactly two src directories")
    with tempfile.TemporaryDirectory() as tmp:
        outs = [str(Path(tmp) / f"{k}.pkl") for k in "ab"]
        for src, out in zip(args.trees, outs, strict=True):
            _run(src, out, args.large)
        a, b = (pickle.loads(Path(o).read_bytes()) for o in outs)
    print(f"# A: {a.pop('__file__')}")
    print(f"# B: {b.pop('__file__')}")
    ok = True
    for key in sorted(set(a) | set(b)):
        same = key in a and key in b and _equal(a[key], b[key])
        ok &= same
        print(f"{key:28s} {'EQUAL' if same else 'DIFF'}")
    print("ALL_EQUAL" if ok else "MISMATCH")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
