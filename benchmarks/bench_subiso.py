"""Benchmark the subgraph isomorphism backends.

Atoms are coloured by atomic number and coordination number together
(``Z * 256 + CN``).  Every backend must return the same rows; the script
fails loudly when they disagree.

Run with ``uv run python benchmarks/bench_subiso.py``; it prints a markdown
table that is pasted into the README.
"""

import multiprocessing as mp
import platform
import statistics
import time
from importlib.metadata import version

import numpy as np
from ase.build import add_adsorbate, fcc111, molecule
from ase.cluster import Octahedron

from graphatoms.system import Cluster, System
from graphatoms.system.subiso import available_backends, subgraph_isomorphisms

METHODS = [
    ("igraph", "lad"),
    ("igraph", "vf2"),
    ("rustworkx", "vf2"),
    ("networkx", "vf2"),
    ("rdkit", "vf2"),
]
TIMEOUT = 30.0  # seconds for one call; slower methods are reported as such
REPEAT = 5


def _shell(system: System, centre: int, depth: int) -> np.ndarray:
    idx = {centre}
    for _ in range(depth):
        idx |= set(system.get_neighbors(np.array(sorted(idx))).tolist())
    return np.array(sorted(idx))


def _slab(size) -> System:
    slab = fcc111("Pt", size, vacuum=8.0)
    add_adsorbate(slab, molecule("CO"), 1.8, "ontop")
    return System.from_ase(slab)


def cases():
    for size in [(4, 4, 4), (8, 8, 4)]:
        s = _slab(size)
        carbon = int(np.flatnonzero(s.numbers == 6)[0])
        yield (
            f"CO/Pt(111) {size[0]}x{size[1]}x{size[2]}",
            s,
            (
                "CO + Pt shell",
                _shell(s, carbon, 2),
            ),
        )
    for n in (7, 9, 12):
        o = System.from_ase(Octahedron("Pt", n))
        surface = int(np.flatnonzero(o.CN == 9)[0])
        yield f"Pt octahedron {n}", o, ("Pt(111) site", _shell(o, surface, 1))


def _run(args):
    tp, tc, pp, pc, backend, algorithm, induced = args
    times = []
    rows = None
    for _ in range(REPEAT):
        t = time.perf_counter()
        rows = subgraph_isomorphisms(
            tp,
            tc,
            pp,
            pc,
            backend=backend,
            algorithm=algorithm,
            induced=induced,
        )
        times.append(time.perf_counter() - t)
        if sum(times) > TIMEOUT:
            break
    return statistics.median(times), rows


def timed(args):
    """Run in a child process so a slow method can be cut off."""
    with mp.get_context("spawn").Pool(1) as pool:
        res = pool.apply_async(_run, (args,))
        try:
            return res.get(TIMEOUT * (REPEAT + 1))
        except mp.TimeoutError:
            pool.terminate()
            return None


def main() -> None:
    have = set(available_backends())
    methods = [m for m in METHODS if m[0] in have]
    header = ["System", "N", "Pattern", "k", "Induced", "Matches"] + [
        f"{b}" + (f"-{a}" if b == "igraph" else "") for b, a in methods
    ]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for name, system, (pname, sub) in cases():
        pattern = Cluster.select(
            system, sub_idxs=sub, movefixtag=np.zeros(len(sub), dtype=int)
        )
        for induced in (True, False):
            args0 = (
                system.P,
                system.node_colors,
                pattern.P,
                pattern.node_colors,
            )
            ref = None
            cells = []
            for backend, algorithm in methods:
                out = timed((*args0, backend, algorithm, induced))
                if out is None:
                    cells.append(f"> {TIMEOUT:.0f} s")
                    continue
                t, rows = out
                if ref is None:
                    ref = rows
                elif rows is None or not np.array_equal(rows, ref):
                    raise SystemExit(
                        f"{backend}-{algorithm} disagrees on {name}"
                    )
                cells.append(f"{t * 1e3:.2f}")
            n_match = "?" if ref is None else str(len(ref))
            lines.append(
                "| "
                + " | ".join(
                    [
                        name,
                        str(system.natoms),
                        pname,
                        str(len(sub)),
                        "yes" if induced else "no",
                        n_match,
                        *cells,
                    ]
                )
                + " |"
            )
            print(lines[-1], flush=True)
    libs = ", ".join(
        f"{p} {version(p)}"
        for p in ("igraph", "rustworkx", "networkx", "rdkit")
        if p == "igraph" or p in have
    )
    print()
    print(
        f"Times in ms (median of up to {REPEAT} runs). "
        f"{platform.processor() or platform.machine()}, "
        f"Python {platform.python_version()}, {libs}."
    )
    print()
    print("\n".join(lines))


if __name__ == "__main__":
    main()
