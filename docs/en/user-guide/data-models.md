# Data Models & Multi-Format Interoperability

Every atomistic representation in `graphatoms` is an immutable, strictly
validated [Pydantic v2](https://docs.pydantic.dev/) model backed by
`numpydantic`. Arrays stored on models are copied and marked read-only at
validation time, preventing accidental in-place corruption across cached keys,
parallel workers, and databases.

## Mixin & Class Hierarchy

`SysGraph` composes four orthogonal mixins, and three concrete subclasses
specialise it for catalytic workflows:

```mermaid
classDiagram
    class OurBaseModel {
        +model_copy()
        +is_close()
        +get_pyarrow_schema()
        +to_dict() / from_dict()
        +write() / read()
    }
    class OurFrozenModel {
        +hash
    }
    class Box {
        +cell
        +pbc
        +is_periodic
        +ase_cell
        +pmg_lattice
    }
    class Matter {
        +numbers
        +natoms
        +formula
        +symbols
    }
    class Energetics {
        +energy
        +fmax
        +frequencies
        +check_minima()
        +check_ts()
    }
    class Structure {
        +positions
        +from_ase() / to_ase()
        +from_pymatgen() / to_pymatgen()
        +update_geometry()
        +update_energetics()
    }
    class BondGraph {
        +pair
        +shift
        +order
        +coordination
        +node_colors
        +get_match_mode()
        +get_neighbors()
    }
    class AtomTag {
        +is_adsorbate
        +is_outer
        +is_core
        +is_fix
    }
    class GasMixin {
        +sticking
        +is_gas
    }
    class SysGraph {
        +get_canonical_key()
        +is_equivalent()
        +update_local_geometry()
        +to_array_bundle()
    }
    class System {
        +get_site_core()
        +get_site_cores()
    }
    class Cluster {
        +from_select()
        +batch_from_select()
    }
    class Gas {
        +from_name()
        +get_anchor_candidates()
        +get_free_energy()
    }

    OurBaseModel <|-- OurFrozenModel
    OurFrozenModel <|-- Box
    OurFrozenModel <|-- Matter
    OurFrozenModel <|-- Energetics
    Box <|-- Structure
    Matter <|-- Structure
    Energetics <|-- Structure
    Structure <|-- BondGraph
    BondGraph <|-- SysGraph
    AtomTag <|-- SysGraph
    GasMixin <|-- SysGraph
    SysGraph <|-- System
    SysGraph <|-- Cluster
    SysGraph <|-- Gas
```

### Core Mixins

| Mixin | Fields & Derived Properties | Role |
| --- | --- | --- |
| `Box` | `cell`, `pbc`, `is_periodic`, `ase_cell`, `ase_pbc`, `pmg_lattice`, `cellpar`, `is_orthorhombic` | Periodic boundary conditions, including 2D slabs where the third cell row may be zero |
| `Matter` | `numbers`, `Z`, `natoms`, `formula`, `symbols`, `is_nonmetal` | Stoichiometry and elemental composition |
| `Energetics` | `energy`, `fmax`, `frequencies`, `check_minima()`, `check_ts()`, harmonic vibrational `H`/`S`/`G` | Potential energy, convergence diagnostics, and vibrational thermodynamics |
| `Structure` | `positions`, `R`, `area`, `from_ase()`, `to_ase()`, `from_pymatgen()`, `to_pymatgen()` | Cartesian coordinates plus ASE/pymatgen conversion |
| `BondGraph` | `pair`, `shift`, `order`, `coordination`, `P`, `CN`, `node_colors`, `get_igraph()`, `get_match_mode()` | Simple undirected coloured chemical graph and CSR adjacency |
| `AtomTag` | `is_adsorbate`, `is_outer`, `is_core`, `is_fix`, `idx_*`, `ncore`, `nmoved`, `nfix` | Boolean per-atom masks for surface, active site, adsorbate, and frozen layers |
| `GasMixin` | `sticking`, `is_gas` | Sticking coefficient for gas-phase species |

### Concrete Subclasses

- **`System`**: Full extended periodic slab, bulk crystal, or nanoparticle.
  Provides site-core enumeration (`get_site_core`, `get_site_cores`,
  `get_site_core_idx`) with WL/BLISS symmetry orbit reduction.
- **`Cluster`**: Movable + fixed local region carved from a `System` via
  `Cluster.from_select(...)` or `Cluster.batch_from_select(...)` (by hop count
  or MIC distance, with optional MIC unwrapping `unwrap_to_core=True` and
  `as_isolated_cluster=True`).
- **`Gas`**: Isolated (or periodic-box MIC-unwrapped) gas-phase molecule with
  point-group rotational symmetry detection, open-shell ground-state spin
  defaults, ideal-gas `get_enthalpy()`, `get_entropy()`, `get_free_energy()`
  (Truhlar entropy clamping with $G = H - T S$), `sticking >= 0.0`,
  `from_name()` / `new_from_smiles()`, and `get_anchor_candidates()`.

## Immutability, Equality & Copy Semantics

All `SysGraph` subclasses are frozen Pydantic models:

- Never mutate arrays or attributes in place. Use `model_copy(update={...})`,
  `update_geometry(...)`, `update_local_geometry(...)`, or
  `update_energetics(...)` to build new validated instances.
- **Exact `==` and symmetric `is_close()`**: `OurBaseModel.__eq__` performs
  exact, symmetric, transitive value comparisons (canonicalizing `-0.0 -> +0.0`
  so `a == b => hash(a) == hash(b)` always holds for frozen models). Use
  `a.is_close(b, rtol=1e-5, atol=1e-8)` for approximate floating-point
  comparisons across scalars, arrays, and nested models.
- `update_geometry(...)` drops stale `energy`, `fmax`, and `frequencies` by
  default (`exclude_energetics=True`) and clears derived caches (such as
  `__IGRAPH`, `__NEIGHBOR_CSR`, `area`, and cached BLISS keys).
- Custom multiple-inheritance mixins subclassing `System` preserve the full
  Pydantic model contract.

## Serialization, Interop & IPC Array Bundles

| Target | Methods | Notes |
| --- | --- | --- |
| **ASE `Atoms`** | `from_ase()` / `to_ase()` | Preserves per-axis `pbc`, `AtomTag` arrays, `coordination`, `distance`, `sticking`, and `FixAtoms` |
| **pymatgen** | `from_pymatgen()` / `to_pymatgen()` | Automatically selects `Structure` (periodic) or `Molecule` (isolated) |
| **RDKit** | `graphatoms.utils.rdutils` (`get_rdmol`, `rdmol2ase`, `smiles2rdmol`, `rdmol2smiles`) | Direct C++ `RWMol` + `Conformer` construction (no XYZ string overhead); supports `conformer_id` |
| **`igraph`** | `to_igraph()` / `from_igraph()` | Preserves positions, numbers, `is_fix`, `is_core`, and `is_adsorbate` |
| **Dict / JSON / YAML / TOML / NPZ** | `to_dict`, `to_str`, `to_bytes`, `write`, `read` | `.pkl`/`.pickle` requires explicit `allow_pickle=True` for safety |
| **PyArrow** | `OurBaseModel.get_pyarrow_schema()` | Generates typed PyArrow schemas for columnar workflows |
| **Shared-memory / IPC** | `to_array_bundle()` / `from_array_bundle()` | Separates contiguous NumPy arrays from lightweight metadata dicts for zero-copy POSIX SHM or worker-pool transport |

!!! tip "Slim warm pickles"
    `OurBaseModel.__getstate__` drops only non-field derived caches while
    preserving Pydantic v2 slots, and `SubstrateReference.__getstate__` drops
    its derived KD-tree cache — cutting warm pickle size for a 1,000-atom
    `System` from ~295 KB to ~77 KB (~0.08 ms).
