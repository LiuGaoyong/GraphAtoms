# Bond Perception, Canonical Keys & Subgraph Isomorphism

`graphatoms` turns atomic coordinates into canonical coloured graphs and
provides fast, exact subgraph matching across four interchangeable graph
backends.

## Bond Perception (`bond_list`)

`graphatoms.geometry.bond_list` supports two bond-perception strategies:

1. **`method="raw"` (default, fast C KD-tree)**:
    Connects pairs $(i, j)$ satisfying

    $$
    10^{-3}\,\text{Å} < d_{ij}^{\text{MIC}} < (r_i^{\text{cov}} + r_j^{\text{cov}}) \times \text{multiply\_factor} + \text{plus\_factor}
    $$

    with defaults `multiply_factor=1.0`, `plus_factor=0.3` Å, optional per-element
    `pair_overrides={(Z_a, Z_b): cutoff}`, and multithreaded C search via
    `workers=`. Passing `parse_bond_distance=True` to `SysGraph.from_ase(...)`
    records both bonds and shortest MIC bond lengths in a single neighbour pass.
    Rank-deficient periodic cells fall back automatically to
    `ase.neighborlist.primitive_neighbor_list`.
2. **`method="pymatgen"` (requires `graphatoms[hydra]`)**:
    Instantiates any `pymatgen.analysis.local_env.NearNeighbors` strategy (e.g.,
    `CrystalNN`, `VoronoiNN`, `JmolNN`, `MinimumDistanceNN`, `EconNN`) via a
    Hydra `_target_` config mapping.

## Graph Colouring & CSR Traversal

Atoms are coloured by **atomic number and coordination number combined**:

$$
c_i = 256 \, Z_i + \mathrm{CN}_i
$$

so a low-coordinated surface Pt atom never matches a fully coordinated bulk Pt
atom unless `only_number_color=True` is requested.

`BondGraph` maintains a compact `int32` symmetric CSR adjacency cache
(`get_neighbor_csr()`), supporting $O(\text{local})$ multi-hop neighbourhood
queries via `get_neighbors(i, hop=k, exclude_i=...)` (backed by
`k_hop_neighbors`) and direct CSR chordless cycle enumeration
(`get_chordless_cycles`, $C_3$–$C_6$).

## Canonical Keys & Hashes

`SysGraph.get_canonical_key(method, distance_digits=None)` provides four
graph digests:

| Method | Exactness | Complexity | Notes |
| --- | --- | --- | --- |
| `"bliss"` (default) | Exact isomorphism | Fast for small–medium graphs | Canonical igraph BLISS labelling; default database key |
| `"bliss_sparse"` | Exact isomorphism | $O(E \log E)$ | Hashes sorted canonical edge list instead of $O(N^2)$ upper-triangle bitmap; distinct digest domain from `"bliss"` |
| `"nauty"` | Exact isomorphism | Exact via nauty/Traces | Requires `pip install "graphatoms[nauty]"` |
| `"weisfeiler_lehman"` | Fast invariant hash | $O(E)$ | Zero `igraph` construction; delimiter-safe hashing prevents heteronuclear collisions |

- Pass `distance_digits=2` to include quantized bond lengths:
  `distance_mode="star"` (default) appends a permutation-invariant
  star-multiset signature (`get_distance_signature`), while
  `distance_mode="edge"` performs exact edge-weighted canonicalization via
  coloured bond-midpoint subdivision (distinguishing edge-length isomers that
  share identical vertex star multisets).
- `SysGraph.get_key_for_metadata(use_positions_uuid=False, method="auto", wl_threshold=2000)`
  automatically switches from `"bliss"` to `"wl"` above `wl_threshold` atoms
  for scalable KMC state indexing.

!!! warning "Do not mix canonical key domains in one database"
    `"bliss"`, `"bliss_sparse"`, `"nauty"`, and `"weisfeiler_lehman"` produce
    different digest strings. Keep one `key_method` consistent per database.

## Subgraph Isomorphism (`get_match_mode`)

`BondGraph.get_match_mode(pattern, ...)` / `subgraph_isomorphisms(...)` finds
every embedding of a pattern (such as an active-site `Cluster`) inside a target
`System`.

### Backends & Automatic Algorithm Selection

| `backend` | Install | Algorithm | Strengths |
| --- | --- | --- | --- |
| `igraph` (default) | Included | `lad`, `vf2`, or `auto` | `lad` excels on slabs with distinctive patterns; `vf2` excels on homogeneous high-multiplicity clusters |
| `rustworkx` | `graphatoms[rustworkx]` | VF2 (Rust) | Fastest on large slabs with low-multiplicity patterns |
| `rdkit` | Included | `GetSubstructMatches` | Releases the GIL; fastest on large uniform metal nanoparticles |
| `networkx` | `graphatoms[networkx]` | VF2 (pure Python) | Reference implementation |

All four backends return **identical rows in identical order**. `induced=True`
(default) enforces induced subgraphs (no extra bonds between matched atoms);
`induced=False` returns monomorphisms.

When `algorithm="auto"` is passed to the `igraph` backend,
`select_subgraph_algorithm(...)` automatically selects `"vf2"` for high
colour-multiplicity targets without anchor constraints and `"lad"` otherwise.
`MatchSignature.from_graph(g)` provides an $O(1)$ colour-multiset / degree
prefilter (`sig_target.can_match(sig_pattern)`) to reject impossible patterns
before launching subgraph search.

### Output Layouts & Local Subgraph Pruning

- **Default compact rows (`return_match_target=False`)**: `int32` array of
  shape `(N_match, N_pattern)` storing target atom indices — 640×–6,000× smaller
  than the legacy dense layout.
- **Sparse CSR (`return_match_target="sparse"`)**: zero-padding
  `(N_match, N_system)` CSR matrix storing 1-based pattern indices
  (`match_rows_to_sparse`).
- **Site deduplication & counting**: `unique_sites=True`
  (`deduplicate_match_sites`), `count_match_sites(rows, active_cols=...)`, and
  `only_count=True` (counts distinct unordered target-atom sets).
- **Local matching on large systems**: restrict the search to an induced local
  subgraph with `target_subset=...`, `candidate_targets=...`,
  `changed_atoms=..., nbr_hops=...`, or `must_intersect=...`. Exact colour,
  degree, and rarest-colour BFS pre-pruning run automatically before invoking
  the graph backend.
- **Batched multi-pattern matching (`CatalogMatcher`)**: pre-index a mapping or
  sequence of patterns once and query each target via
  `CatalogMatcher(patterns).match_target(system, ...)`, sharing target `igraph`
  preparation, `MatchSignature` prefiltering, automatic LAD/VF2 selection, and
  `must_intersect` scoping.
