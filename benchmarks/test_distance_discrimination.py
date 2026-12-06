# ruff: noqa: D100, D101, D102, D103, D104
"""Benchmark: how well the distance-aware keys tell similar structures apart?

Variants compared:

* ``hash`` — the topology-only key used for database dedup (internally WL);
* ``bliss`` / ``wl`` — topology-only canonical keys (``distance_digits=None``);
* ``bliss+d`` / ``wl+d`` — the distance-aware keys (``distance_digits=k``).

Four questions are reported:

1. **false merges** — do distinct geometries collapse onto the same key?
2. **false splits** — does irrelevant numerical noise split one geometry, and
   where is the bin edge of the rounding grid?
3. **symmetry breaking** — is a distorted but topologically symmetric
   structure still recognised as different?
4. **completeness** — a pair of non-isomorphic, 1-WL-equivalent graphs.

It also exports the similar structures to ``similar_structures.xyz`` (one
multi-frame file, written with ASE) so the merges can be inspected visually.

Run with ``pytest src/tests-benchmark/test_distance_discrimination.py -s``.
"""

import itertools
from pathlib import Path
from time import perf_counter

import numpy as np
from ase import Atoms
from ase.io import read, write
from scipy.optimize import least_squares

from graphatoms.system import SysGraph

BLISS = "bliss"
WL = "weisfeiler_lehman"
#: (label, method, distance aware?)
VARIANTS = (
    ("hash", "hash", False),
    ("bliss", BLISS, False),
    ("bliss+d", BLISS, True),
    ("wl", WL, False),
    ("wl+d", WL, True),
)


def digits_for(label: str, method: str, digits: int | None) -> int | None:
    """Digits actually passed to the key call for a given variant."""
    if method == "hash" or not label.endswith("+d"):
        return None
    return digits


def ring(lengths: np.ndarray) -> SysGraph:
    """A ring of carbon atoms with the given bond lengths."""
    n = len(lengths)
    theta = np.arange(n) * 2 * np.pi / n
    positions = (
        np.column_stack([np.cos(theta), np.sin(theta), np.zeros(n)]) * 1.4
    )
    pair = np.column_stack([np.arange(n), (np.arange(n) + 1) % n])
    return SysGraph.from_dict(
        dict(
            numbers=[6] * n,
            positions=positions,
            pair=pair,
            distance=lengths,
        )
    )


def from_edges(n: int, edges: list[tuple[int, int]], length: float) -> SysGraph:
    """A carbon graph with identical bond lengths (geometry carries no info)."""
    return SysGraph.from_dict(
        dict(
            numbers=[6] * n,
            positions=np.zeros((n, 3)),
            pair=edges,
            distance=np.full(len(edges), length, dtype="float32"),
        )
    )


def key(obj: SysGraph, method: str, digits: int | None) -> str:
    if method == "hash":
        return obj.hash
    return obj.get_canonical_key(method, distance_digits=digits)


# ---------------------------------------------------------------- graph family
def rook_graph() -> tuple[int, list[tuple[int, int]]]:
    """K4 square K4: vertices (r, c), same row or same column is a bond."""
    edges = []
    for r in range(4):
        for c in range(4):
            for c2 in range(c + 1, 4):
                edges.append((r * 4 + c, r * 4 + c2))
            for r2 in range(r + 1, 4):
                edges.append((r * 4 + c, r2 * 4 + c))
    return 16, edges


def shrikhande_graph() -> tuple[int, list[tuple[int, int]]]:
    """Cayley graph on Z4 x Z4 with the generators of SRG(16, 6, 2, 2)."""
    generators = [(0, 1), (0, 3), (1, 0), (3, 0), (1, 1), (3, 3)]
    edges = set()
    for r in range(4):
        for c in range(4):
            u = r * 4 + c
            for dr, dc in generators:
                v = ((r + dr) % 4) * 4 + (c + dc) % 4
                edges.add((min(u, v), max(u, v)))
    return 16, sorted(edges)


N_RANDOM = 32
DELTAS = (1e-4, 1e-3, 1e-2, 5e-2)
DIGITS = (2, 3)


def report_false_merges(rng: np.random.Generator) -> None:
    print("\n=== 1. false merges: 32 random similar structures (6-ring, C) ===")
    print(
        "   bond lengths = 1.4 + U(-delta, +delta); cell = distinct keys / 32"
    )
    header = "  ".join(f"{label:>9}" for label, _, _ in VARIANTS)
    print(f"  {'delta/A':>9} {'digits':>6}  {header}")
    for delta in DELTAS:
        variants = [
            ring(
                np.asarray(1.4 + rng.uniform(-delta, delta, 6), dtype="float32")
            )
            for _ in range(N_RANDOM)
        ]
        for digits in DIGITS:
            cells = []
            for label, method, _ in VARIANTS:
                use = digits_for(label, method, digits)
                keys = {key(obj, method, use) for obj in variants}
                cells.append(f"{len(keys)}/{N_RANDOM}")
            print(
                f"  {delta:9.0e} {digits:6d}  "
                + "  ".join(f"{c:>9}" for c in cells)
            )
    print("   hash / bliss / wl are distance blind by design: always 1/32")
    print("   bliss+d and wl+d are the same invariant, so they move together")


def report_false_splits() -> None:
    print(
        "\n=== 2. false splits: same geometry + irrelevant numerical noise ==="
    )
    print("   jitter = 1e-6 A per bond; DFT bond lengths are reproducible to")
    print("   about 1e-2 A, so this jitter must not change the key")
    base = ring(np.full(6, 1.4, dtype="float32"))
    jittered = ring(
        np.asarray(1.4 + 1e-6 * np.array([1, -1] * 3), dtype="float32")
    )
    print(f"  {'variant':>10} {'digits':>6} {'split':>7}")
    for label, method, _ in VARIANTS:
        for d in (2, 3):
            use = digits_for(label, method, d)
            if use is None and d != 2:
                continue
            split = key(base, method, use) != key(jittered, method, use)
            shown = use if use is not None else 0
            print(f"  {label:>10} {shown:6d} {str(split):>7}")

    print("\n   bin edge (digits=2 => grid 0.01 A), lengths 0.0002 A apart:")
    for value in (1.2349, 1.2351):
        obj = ring(np.full(6, value, dtype="float32"))
        print(
            f"     bond={value}  bliss+d={key(obj, BLISS, 2)[:12]}  "
            f"wl+d={key(obj, WL, 2)[:12]}"
        )
    print(
        "   -> both keys flip: a hard grid is an equivalence relation, but it"
    )
    print("      is not stable across its own bin edges")


def report_symmetry_breaking() -> None:
    print(
        "\n=== 3. symmetry breaking: distorted but topologically symmetric ==="
    )
    print("   all atoms are carbon with the same coordination, so the coloured")
    print("   6-ring has 12 automorphisms: only the bond lengths can separate")
    base = ring(np.full(6, 1.4, dtype="float32"))
    base_keys = {
        label: key(base, method, digits_for(label, method, 2))
        for label, method, _ in VARIANTS
    }
    print(f"  {'pattern':>22} " + "  ".join(f"{x[0]:>8}" for x in VARIANTS))
    patterns = {
        "one bond +0.1": [1.5, 1.4, 1.4, 1.4, 1.4, 1.4],
        "para pair +-0.1": [1.5, 1.4, 1.4, 1.3, 1.4, 1.4],
        "adjacent pair +0.1": [1.5, 1.5, 1.4, 1.4, 1.4, 1.4],
        "uniform +0.1 (all)": [1.5] * 6,
    }
    for name, lengths in patterns.items():
        obj = ring(np.asarray(lengths, dtype="float32"))
        cells = [
            str(
                key(obj, method, digits_for(label, method, 2))
                != base_keys[label]
            )
            for label, method, _ in VARIANTS
        ]
        print(f"  {name:>22} " + "  ".join(f"{c:>8}" for c in cells))
    print("   the distance blind columns stay False: the coloured graph is")
    print("   unchanged, so only a distance aware key can see the distortion")


def report_completeness() -> None:
    print(
        "\n=== 4. completeness: non-isomorphic but 1-WL equivalent graphs ==="
    )
    print("   4x4 rook's graph vs the Shrikhande graph: both SRG(16, 6, 2, 2)")
    n, rook_edges = rook_graph()
    _, shrikhande_edges = shrikhande_graph()
    assert len(rook_edges) == len(shrikhande_edges) == 48
    rook = from_edges(n, rook_edges, 1.4)
    shrikhande = from_edges(n, shrikhande_edges, 1.4)
    assert not rook.get_igraph().isomorphic(shrikhande.get_igraph()), (
        "the two graphs must be non-isomorphic"
    )
    print(
        f"   identical decoration: 16 atoms, {len(rook_edges)} bonds, "
        "all lengths 1.4"
    )
    print("   verified non-isomorphic with igraph.isomorphic")
    print(f"  {'variant':>10} {'digits':>6} {'verdict':>18}")
    for label, method, _ in VARIANTS:
        use = digits_for(label, method, 2)
        same = key(rook, method, use) == key(shrikhande, method, use)
        verdict = "MERGED (missed)" if same else "separated"
        shown = use if use is not None else 0
        print(f"  {label:>10} {shown:6d} {verdict:>18}")
    print(
        "   -> no distance can help a 1-WL key here: both graphs have the same"
    )
    print("      colour refinement profile.  bliss is a complete isomorphism")
    print("      invariant and separates them")


def report_timing() -> None:
    print("\n=== 5. cost per key, cold object (mean of 20 runs) ===")
    print("   a fresh object per run, so the cached properties are rebuilt")
    rng = np.random.default_rng(0)
    sizes = (6, 16, 200)
    print(f"  {'variant':>10} " + " ".join(f"{f'n={n}':>9}" for n in sizes))
    for label, method, _ in VARIANTS:
        use = digits_for(label, method, 2)
        cells = []
        for n in sizes:
            objs = [
                ring(
                    np.asarray(
                        1.4 + rng.uniform(-0.05, 0.05, n), dtype="float32"
                    )
                )
                for _ in range(20)
            ]
            start = perf_counter()
            for obj in objs:
                key(obj, method, use)
            cells.append((perf_counter() - start) / 20 * 1000)
        print(f"  {label:>10} " + " ".join(f"{c:9.3f}" for c in cells))
    print("   (ms per key; a fresh object also pays for the first validation)")


# ---------------------------------------------------------------- xyz export
#: The four distortion patterns of section 3, plus uniform stretch.
DISTORTIONS = {
    "one-bond": [1.5, 1.4, 1.4, 1.4, 1.4, 1.4],
    "para-pm": [1.5, 1.4, 1.4, 1.3, 1.4, 1.4],
    "adjacent": [1.5, 1.5, 1.4, 1.4, 1.4, 1.4],
    "uniform": [1.5] * 6,
}


def ring_positions(lengths: np.ndarray) -> np.ndarray:
    """A closed 2D polygon whose consecutive bond lengths match `lengths`.

    The regular-hexagon positions used elsewhere in this benchmark are
    nominal: they all have side 1.4 whatever `distance` says.  A useful xyz
    file needs coordinates that really carry the bond lengths, so solve for
    the turning angles that close the polygon.
    """
    n = len(lengths)

    def residues(turns: np.ndarray) -> np.ndarray:
        phi = np.concatenate([[0.0], np.cumsum(turns)])
        steps = lengths[:, None] * np.stack([np.cos(phi), np.sin(phi)], axis=1)
        return steps.sum(axis=0)

    solution = least_squares(
        residues,
        np.full(n - 1, 2 * np.pi / n),
        xtol=1e-15,
        ftol=1e-15,
        gtol=1e-15,
        max_nfev=2000,
    )
    phi = np.concatenate([[0.0], np.cumsum(solution.x)])
    steps = lengths[:, None] * np.stack([np.cos(phi), np.sin(phi)], axis=1)
    vertices = np.vstack([np.zeros(2), np.cumsum(steps, axis=0)[:-1]])
    vertices -= vertices.mean(axis=0)
    return np.column_stack([vertices, np.zeros(n)])


def graph_with_geometry(lengths: np.ndarray) -> SysGraph:
    """Ring whose `distance` is derived from its own coordinates."""
    lengths = np.asarray(lengths, dtype=float)
    positions = ring_positions(lengths)
    pair = np.column_stack([np.arange(6), (np.arange(6) + 1) % 6])
    bare = SysGraph.from_dict(
        dict(numbers=[6] * 6, positions=positions, pair=pair)
    )
    derived = bare.get_bond_distance_from_positions()
    # `pair` is canonicalized to sorted (min, max) rows, so `derived` is not
    # in ring order: compare the bond-length multisets instead.
    assert np.allclose(np.sort(derived), np.sort(lengths), atol=1e-4), (
        "the polygon closure did not reproduce the requested bond lengths"
    )
    return SysGraph.from_dict({**bare.to_dict(), "distance": derived})


def write_similar_structures_xyz(
    rows: list[dict] | None = None,
    path: Path | None = None,
    *,
    delta: float = 1e-2,
    digits: int = 2,
    rng: np.random.Generator | None = None,
) -> Path:
    """Export the similar structures to one multi-frame xyz file with ASE.

    Frames are sorted by ``(bliss key, wl key)``, so geometries that a key
    merges end up side by side, and every frame's comment line carries both
    keys plus a ``merged_with_prev`` flag.
    """
    if path is None:
        path = Path(__file__).with_name("similar_structures.xyz")
    if rows is None:
        if rng is None:
            rng = np.random.default_rng(7)
        rows = build_export_rows(delta=delta, digits=digits, rng=rng)
    rows.sort(key=lambda row: (row["bliss"], row["wl"], row["family"]))

    previous: tuple[str, str] | None = None
    for index, row in enumerate(rows):
        pair = (row["bliss"], row["wl"])
        merged = previous is not None and pair == previous
        lengths = ",".join(f"{x:.3f}" for x in row["lengths"])
        comment = (
            f"frame={index:02d} family={row['family']} "
            f"delta={row['delta']:.0e} lengths={lengths} "
            f"hash={row['hash'][:12]} bliss+d={row['bliss'][:12]} "
            f"wl+d={row['wl'][:12]} merged_with_prev={merged}"
        )
        write(
            path,
            Atoms(numbers=row["obj"].numbers, positions=row["obj"].positions),
            format="xyz",
            comment=comment,
            append=index > 0,
        )
        previous = pair
    return path


def build_export_rows(
    *, delta: float = 1e-2, digits: int = 2, rng: np.random.Generator
) -> list[dict]:
    """The structures that end up in the xyz file, with both keys."""
    specs: list[tuple[str, np.ndarray, float]] = [
        ("base", np.full(6, 1.4), 0.0)
    ]
    specs += [
        ("random", 1.4 + rng.uniform(-delta, delta, 6), delta)
        for _ in range(N_RANDOM)
    ]
    specs += [
        (name, np.asarray(lengths, dtype=float), 0.1)
        for name, lengths in DISTORTIONS.items()
    ]
    rows = []
    for family, lengths, dl in specs:
        obj = graph_with_geometry(lengths)
        rows.append(
            dict(
                family=family,
                lengths=np.round(np.asarray(lengths, dtype=float), 3),
                delta=dl,
                obj=obj,
                hash=obj.hash,
                bliss=obj.get_canonical_key(BLISS, distance_digits=digits),
                wl=obj.get_canonical_key(WL, distance_digits=digits),
            )
        )
    return rows


def report_signature_strength(rows: list[dict]) -> None:
    print("\n=== 7. signature strength: 1-hop signature vs 3-round WL ===")
    bliss = {row["bliss"] for row in rows}
    wl = {row["wl"] for row in rows}
    print(f"   structures        : {len(rows)}")
    print(f"   distinct bliss+d  : {len(bliss)}")
    print(f"   distinct wl+d     : {len(wl)}")
    split = [
        (rows[a], rows[b])
        for a, b in itertools.combinations(range(len(rows)), 2)
        if rows[a]["bliss"] == rows[b]["bliss"]
        and rows[a]["wl"] != rows[b]["wl"]
    ]
    print(f"   pairs merged by bliss+d but separated by wl+d: {len(split)}")
    for left, right in split[:2]:
        print(f"     A lengths={left['lengths'].tolist()}")
        print(f"     B lengths={right['lengths'].tolist()}")
    print("   Both keys quantize the same way, so a pair that shares the")
    print("   rounded bond lengths can still be separated by WL.  The bliss")
    print("   branch only adds a *1-hop* multiset signature (per-atom incident")
    print("   lengths), while wl+d iterates 3 rounds, so wl+d can be strictly")
    print("   stronger on multi-bond distortions")


def report_xyz_export(rows: list[dict]) -> None:
    path = write_similar_structures_xyz(rows=rows)
    frames: list[Atoms] = list(read(path, index=":"))  # type: ignore[arg-type]
    print("\n=== 6. xyz export (ase.io.write, one multi-frame file) ===")
    print(f"   file  : {path}")
    print(
        f"   frames: {len(frames)}  (1 base + {N_RANDOM} random + "
        f"{len(DISTORTIONS)} distortions)"
    )
    # the ASE xyz reader parses `key=value` from the comment line into info
    hashes = [str(frame.info["hash"]) for frame in frames]
    bliss = [str(frame.info["bliss+d"]) for frame in frames]
    wl = [str(frame.info["wl+d"]) for frame in frames]
    merged = [bool(frame.info["merged_with_prev"]) for frame in frames]
    assert all(hashes), "every frame must carry its keys in the comment line"
    print(f"   distinct hash   : {len(set(hashes))}/{len(frames)}")
    print(f"   distinct bliss+d: {len(set(bliss))}/{len(frames)}")
    print(f"   distinct wl+d   : {len(set(wl))}/{len(frames)}")
    print(f"   frames sharing the key of the previous frame: {sum(merged)}")
    print("   frames are sorted by (bliss+d, wl+d); open the file in any")
    print("   viewer and read the comment line of a frame to see its keys")


def test_distance_discrimination() -> None:
    rng = np.random.default_rng(42)
    report_false_merges(rng)
    report_false_splits()
    report_symmetry_breaking()
    report_completeness()
    report_timing()
    rows = build_export_rows(rng=np.random.default_rng(7))
    report_xyz_export(rows)
    report_signature_strength(rows)


if __name__ == "__main__":
    test_distance_discrimination()
