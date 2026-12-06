"""Micro-benchmarks for BondGraph hot paths (connected components, model
construction, distance signature).

Run directly: ``uv run python benchmarks/bench_bondgraph.py [out.json]``.
With an output path it also dumps the results so two runs can be compared
for equality.
"""

import json
import sys
from time import perf_counter

import numpy as np
from ase.build import molecule
from ase.cluster import Octahedron

from graphatoms.system import SysGraph, System


def _best(fn, repeat: int = 5) -> float:
    best = float("inf")
    for _ in range(repeat):
        t0 = perf_counter()
        fn()
        best = min(best, perf_counter() - t0)
    return best * 1000


def _gas_box(n_side: int) -> System:
    """n_side**3 separate water molecules: many connected components."""
    w = molecule("H2O")
    pos, num = [], []
    for ix in range(n_side):
        for iy in range(n_side):
            for iz in range(n_side):
                pos.append(w.positions + 4.0 * np.array([ix, iy, iz]))
                num.append(w.numbers)
    return System.from_dict(
        {"numbers": np.concatenate(num), "positions": np.concatenate(pos)},
        parse_bonds={"method": "raw"},
    )


def main(out: str | None) -> None:
    results: dict = {"time_ms": {}, "values": {}}
    for n_side in (6, 10, 14):
        sys_ = _gas_box(n_side)
        sys_.connected_components_number  # warm the label cache  # noqa: B018

        def components(sys_=sys_):
            # Drop only the grouped result so the grouping step is timed.
            vars(sys_).pop("connected_components", None)  # type: ignore[attr-defined]
            return sys_.connected_components

        key = f"gas{n_side**3}"
        results["time_ms"][f"components/{key}"] = _best(components)
        comps = components()
        results["values"][f"components/{key}"] = [c.tolist() for c in comps]

    for n in (8, 16, 25):
        atoms = Octahedron("Au", n)
        sys_ = System.from_ase(atoms, parse_bonds={"method": "raw"})
        dct = sys_.to_dict(exclude_none=True)
        key = f"Au{len(atoms)}"
        results["time_ms"][f"from_dict/{key}"] = _best(
            lambda dct=dct: System.from_dict(dct)
        )
        g = SysGraph.from_dict(dct)
        g = g.model_copy(
            update={"distance": g.get_bond_distance_from_positions()}
        )
        results["time_ms"][f"signature/{key}"] = _best(
            lambda g=g: g.get_distance_signature(2)
        )
        results["values"][f"signature/{key}"] = g.get_distance_signature(2)

    for k, v in results["time_ms"].items():
        print(f"{k:28s} {v:10.3f} ms")
    if out:
        with open(out, "w") as f:
            json.dump(results, f)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
