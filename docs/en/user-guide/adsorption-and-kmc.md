# Adsorption Motifs, Site Cores & Incremental KMC Operators

High-throughput adsorption screening and on-the-fly kinetic Monte Carlo
(OTF-KMC) evaluate thousands of local surface updates on the same catalyst
substrate. `graphatoms` provides dedicated $O(\text{local})$ operators that
avoid rebuilding full-system bond graphs on every frame.

## Two-Level Local Adsorption Canonical Keys (`local_key`)

`graphatoms.system.local_key` is engineered as a **zero-heavy-dependency entry
point**: importing `local_adsorption_key` loads only `numpy` and
`ase.data.covalent_radii` (~55–60 ms, ~29 MB RSS — no Pydantic, pymatgen,
RDKit, `igraph`, `scipy`, or `arrayff` at import time).

### `SubstrateReference` Caching

For a clean catalyst slab or nanoparticle, precompute its substrate topology,
WL symmetry ranks, and lazy `MICKDTree` **once**:

```python
from ase.build import fcc111

from graphatoms import SubstrateReference

clean_slab = fcc111("Cu", size=(3, 3, 4), vacuum=10.0)
ref = SubstrateReference.from_substrate(clean_slab)
```

For each adsorbed configuration sharing that substrate,
`local_adsorption_key(atoms, is_adsorbate=n_sub, reference=ref, ...)` skips
substrate–substrate bond perception altogether and builds only the bipartite
local motif (adsorbate + contacting substrate atoms coloured by deterministic
3-hop clean-substrate WL digests + optional virtual H-bond vertices):

- **Methods**: `method="bliss"` (exact canonical BLISS digest, ~0.56 ms/frame),
  `method="wl"` (zero `igraph` construction, ~0.52 ms/frame), or
  `method="nauty"`.
- **Clean-substrate topology context**: `substrate_topology="none"` (default)
  omits substrate–substrate edges; `"binding"` adds static clean-substrate
  edges among binding atoms (distinguishing adjacent vs. separated
  co-adsorbates); `"shell"` adds the 1-hop clean-substrate shell around
  binding atoms (topologically separating fcc vs. hcp hollow sites while
  staying immune to substrate relaxation jitter). Pass
  `substrate_bonds="reference" | "actual"` to select clean vs. perceived
  substrate edges, or opt in to `topology_include_hbond_acceptors=True` so
  H-bond-only physisorbed motifs expand the substrate topology around H-bond
  acceptors (defaults to `False`, byte-compatible with `v4.2.1`).
- **Hydrogen-bond discrimination**: `include_hbonds=True` inserts virtual
  `H...X` ($X \in \{\mathrm{N}, \mathrm{O}, \mathrm{F}\}$) vertices with
  optional `hbond_min_angle` ($D\text{–}H\cdots A$ angle filter) and
  `distinguish_inter_adsorbate_hbond=True` to distinguish intra-, inter-adsorbate,
  and adsorbate–substrate H-bonds.
- **Substrate reconstruction detection**: pass `detect_reconstruction=True`
  (or call `detect_substrate_reconstruction(...)` directly) to obtain a
  `SubstrateReconstructionReport` and incorporate reconstructed substrate CN /
  edges into the motif key.
- **Rich inspection**: pass `return_details=True` to obtain a
  `LocalAdsorptionMotif` dataclass containing `key`, `binding_ads`,
  `binding_sub`, `hbond_pairs`, `n_ads_components`, and `is_desorbed`.
- **Full-system byte-identical fast path**:
  `rigid_substrate_bliss_key(atoms, reference=ref, distance_digits=1)` produces
  a key byte-identical to full `System.from_ase(...)` + `get_canonical_key` at
  **~27× speedup** (~1.2 ms/frame vs. ~33 ms/frame).
- **Marked-core orbit keys**: `marked_core_key(...)` hashes arbitrary site-core
  subsets on a substrate reference.

## Site-Core Enumeration & Symmetry Orbits

`System` enumerates candidate surface adsorption sites (top, bridge, 3-fold and
4-fold hollow chordless cycles) with automatic graph-symmetry reduction:

- **`System.get_site_cores(max_ncore=3, surface_only=True, reduce_method="bliss" | "wl", return_orbits=True)`**
  and **`get_site_core_idx(...)`** return compact `int32` index tuples without
  allocating dense `(S, N)` boolean matrices, while filtering out
  non-contractible periodic winding cycles, collinear cycles, and thin
  slab-spanning vertical cycles.
- `reduce_method="bliss"` (default) uses a single `automorphism_group()` call
  to group strictly isomorphic surface sites and return
  `(unique_cores, orbit_counts, orbit_groups)` degeneracies for KMC rate
  multiplicity (cleanly separating fcc vs. hcp and alloy sites).
- `reduce_method="wl"` combines sorted per-atom WL hashes with shared-neighbor
  multiplicities for fast zero-automorphism reduction.
- Pass `exclude_adsorbate_atoms=True` to mask pre-existing adsorbate atoms
  during co-adsorption site enumeration while preserving their
  symmetry-breaking colours, and `respect_tags=True` to fold per-atom tags
  into BLISS / WL site reduction.

## Incremental $O(\text{local})$ KMC Operators

Recomputing `System.from_ase(...)` on a 10,000-atom slab takes ~1.05 s. When
an elementary event moves only a few dozen atoms, `SysGraph` updates topology
incrementally in **~13 ms (~80× faster, bit-identical)**:

| Operator | Purpose |
| --- | --- |
| `SysGraph.update_local_geometry(new_positions, changed_indices, ...)` | Updates bonds, `coordination`, `distance`, and `is_outer` only inside the local neighbourhood around `changed_indices` |
| `SysGraph.add_adsorbate(adsorbate, ...)` | Appends adsorbate atoms and perceives only adsorbate + cross bonds |
| `SysGraph.remove_atoms(indices)` | Removes atoms/bonds and updates local coordination |
| `SysGraph.split_fragments()` | Splits disconnected molecular/surface components |
| `SysGraph.split_desorbed_gas()` | Separates desorbed gas-phase molecules from the surface slab |
| `Cluster.batch_from_select(system, cores, ...)` | Shares a single `MICKDTree` and CSR adjacency across dozens of site cores (~0.67 ms/core on 10,000 atoms) |

## Gas Anchor Candidates & Deprecated Adsorption Helpers

- **`Gas.get_anchor_candidates(mode="auto" | "com")`** identifies chemically
  meaningful anchoring atoms for monatomic, linear, planar, non-planar, and
  bidentate molecules.
- **Migration note**: `graphatoms.geometry.{find_sites_pymatgen, find_sites_acat, compute_site_frame, generate_adsorption_poses}`
  are deprecated shims retained for backward compatibility; new adsorption
  screening workflows should import them from `adsorption.geometry`.
