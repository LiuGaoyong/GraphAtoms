# Geometry, MIC, Surface Detection & ITLEE Equivalence

`graphatoms.geometry` collects the periodic spatial indexing, surface-atom
classification, tolerance-aware geometric equivalence, symmetry, and local SASA
primitives shared across catalysis workflows.

## Mixed-PBC MIC & `MICKDTree` (Dual-Backend)

Standard `ase.neighborlist` routines fall back to GIL-bound Python loops or
inaccurate fractional wrapping on mixed periodic boundary conditions (such as
2D slabs with `pbc=[True, True, False]` and tilted non-periodic cell vectors).

`graphatoms.geometry.neighbors` provides a unified ghost-image `KDTree` and
cached Minkowski-reduced MIC engine:

- **`MICKDTree` / `PeriodicImageTree`**: constructs a boundary-skin ghost shell
  in a Minkowski-reduced orthogonalized work cell (`_orthogonal_periodic_cell`),
  supporting both `query_points(...)` (shortest MIC pair) and
  `query_all_images(..., vector_convention=...)` (every periodic image within
  `cutoff`), with `_cell_matches_work` protection on `wrapped=True`.
- **`SpatialNeighborIndex`**: pairs a reusable `MICKDTree` with a symmetric
  CSR bond adjacency table (`query_ball`, `has_steric_clash`,
  `k_hop_neighbors`). Build once from any `SysGraph` with
  `sys.get_spatial_index(max_cutoff=6.0)`.
- **Free functions**: `displacements_mic`, `mic_pairs_within`,
  `mic_self_pairs_within`, `aabb_mic_candidates`, `complete_cell`,
  `lattice_shifts`, and `k_hop_neighbors`.

!!! tip "Automatic optional `arrayff>=0.4.0` acceleration"
    When `arrayff>=0.4.0` is installed, `graphatoms.geometry.neighbors`
    automatically delegates its MIC primitives and `MICKDTree` class directly
    to `arrayff.neighbors` (preserving exact class identity across `Adsorption`
    and `RxNetGen`). When `arrayff` is absent, older than `0.4.0`, or disabled
    via `GRAPHATOMS_USE_ARRAYFF=0`, `graphatoms` transparently falls back to
    its built-in implementation (`_neighbors_builtin.py`) with bit-equivalent
    results and lazy `scipy`/`ase` imports.

## Surface-Atom Detection (`is_outer` / `check_atoms_is_inner`)

Surface vs. bulk atoms are classified by sampling 1,000 inversion-symmetric
antipodal Fibonacci points (`antipodal_fibonacci_lattice`) on each atom's
covalent sphere and checking whether neighbouring covalent spheres (including
periodic self-images on compact primitive cells) completely cover the surface
shell:

- `check_atoms_is_inner(...)` streams atom blocks (`atom_block=256`,
  `dot_step=64`) using BLAS dot products, keeping peak `tracemalloc` memory
  below **2 MB** on medium systems and **20.4 MB** on 50,000-atom slabs.
- Pass `target_indices=...` to recompute only a local subset during incremental
  updates (`SysGraph.update_local_geometry`), and `workers=` for multithreaded
  BLAS-pinned execution.
- Single-atom reference `check_atom_is_inner(...)` uses
  `arrayff.neighbors.distance_pairs` when available and multi-image
  `MICKDTree.query_all_images(...)` otherwise, guaranteeing exact parity with
  `check_atoms_is_inner`.

## ITLEE Geometric Equivalence (Williams, 2024)

Graph isomorphism alone cannot distinguish geometric conformers or subtle
surface reconstructions. `graphatoms.geometry.itlee` implements **ITLEE**
(*Invariant and Tolerant Local Environment Equivalence*):

- **`itlee_equiv(ref, cur, delta, ...)`**: compares two equal-sized coloured
  point clouds under rigid rotation, translation, and atom permutation using a
  sorted inner-distance fingerprint prefilter, iterative anchor-guided
  backtracking (no recursion-depth limit above 1,000 atoms), and Kabsch /
  orthogonal Procrustes alignment.
- **`itlee_check_rows(ref, cur_batch, delta, workers=...)`**: batched SVD
  verification over candidate subgraph-isomorphism rows in bounded memory
  chunks.
- **Ambiguity bounds**: `max_safe_delta(...)` and `delta_from_energy_error(...)`
  quantify safe $L_2$ tolerances.
- **Periodic `Cluster` support**: `Cluster.is_equivalent(..., method="itlee")`
  and `get_match_mode(..., use_itlee=True)` automatically MIC-unwrap periodic
  candidates across cell boundaries before SVD comparison. Full periodic
  `System` objects reject ITLEE and should use `method="graph"`,
  `ase_equivalent`, or `pymatgen_equivalent`.

## Symmetry, Structure Matchers & Local SASA

- **Crystal symmetry (`graphatoms.geometry.symmetry`)**: `get_symmetry_dataset`
  and `get_equivalent_atoms` built on `spglib>=2`.
- **Structure comparison (`graphatoms.geometry.compare`)**: `ase_equivalent`
  (`SymmetryEquivalenceCheck`) and `pymatgen_equivalent` (`StructureMatcher`
  for periodic crystals, `HungarianOrderMatcher` for clusters/molecules).
- **PBC-aware SASA (`graphatoms.geometry.sasa`)**: `local_sasa` and
  `adsorption_contact_area` evaluate Shrake–Rupley solvent-accessible surface
  areas using real element van der Waals radii on an automatically sized
  multi-image MIC shell via direct C++ RDKit `RWMol` — supercell-invariant to
  $< 10^{-4}\,\text{Å}^2$ across $3\times 3$ vs. $5\times 5$ slabs.

## Array API Compatibility

`graphatoms.arrayapi.get_namespace` (returning `array_api_compat.numpy` by
default for standard Array API calls such as `xp.finfo(arr)`, `xp.clip`,
`xp.count_nonzero`, and `xp.unique_values`; pass `use_compat=False` for raw
`numpy`, while honoring custom `__array_namespace__` overrides on `np.ndarray`
subclasses), `graphatoms.geometry.mic` (`find_mic`, `wrap_positions`,
`translate_pretty`), and `graphatoms.utils.subgraph` (`subgraph`, `map_index`,
`index_to_mask`, `maybe_num_nodes`) use pure Python Array API operations so the
exact same code executes on NumPy, PyTorch (with autograd), JAX (with
`jax.grad`), and CuPy.
