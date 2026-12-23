# Systems, Clusters & Gas Thermochemistry

## Building a Surface System & Enumerating Site-Core Orbits

```python
from ase.build import fcc111

from graphatoms import System

slab = fcc111("Pt", size=(3, 3, 4), vacuum=10.0)
sys_ = System.from_ase(
    slab,
    parse_bonds={"method": "raw"},
    parse_atoms_is_outer_or_not=True,
)

# Compact int32 site-core enumeration grouped by core size k with BLISS orbits
cores_by_k, counts_by_k, groups_by_k = sys_.get_site_cores(
    max_ncore=3,
    surface_only=True,
    reduce_method="bliss",
    return_orbits=True,
)
for k, cores in cores_by_k.items():
    for core, mult in zip(cores, counts_by_k[k], strict=True):
        print(f"{k}-fold site {core.tolist()} (multiplicity={int(mult)})")
```

## Batch Cluster Slicing with Shared Spatial Index

```python
import numpy as np
from ase.build import fcc111

from graphatoms import Cluster, System

slab = fcc111("Cu", size=(4, 4, 4), vacuum=10.0)
sys_ = System.from_ase(slab, parse_atoms_is_outer_or_not=True)

# Share a single MICKDTree and CSR bond adjacency across many cores
top_atoms = [[int(i)] for i in sys_.idx_outer[:4]]
clusters = Cluster.batch_from_select(
    sys_,
    top_atoms,
    method="distance",
    max_moved_threshold=3.0,
    env_threshold=5.5,
    unwrap_to_core=True,
    workers=2,
)
for cl in clusters:
    print(f"natoms={cl.natoms}, nmoved={cl.nmoved}, nfix={cl.nfix}")
```

## Incremental Local Updates & Desorbed-Gas Splitting

```python
import numpy as np
from ase.build import add_adsorbate, fcc111, molecule

from graphatoms import System

slab = fcc111("Pt", size=(3, 3, 3), vacuum=12.0)
sys_ = System.from_ase(slab, parse_atoms_is_outer_or_not=True)

# 1. Perturb one surface atom and update only its local neighbourhood
new_pos = sys_.positions.copy()
new_pos[sys_.idx_outer[0], 2] += 0.15
updated = sys_.update_local_geometry(
    new_pos,
    changed_indices=np.array([int(sys_.idx_outer[0])]),
)
assert updated.natoms == sys_.natoms

# 2. Lift an adsorbate into the vacuum and split off the desorbed gas
adsorbed = slab.copy()
co = molecule("CO")
add_adsorbate(adsorbed, co, height=6.0, position="ontop")
sys_desorb = System.from_ase(adsorbed, parse_atoms_is_outer_or_not=True)
surface_part, detached = sys_desorb.split_desorbed_gas()
print(
    "Remaining slab atoms:",
    surface_part.natoms,
    "Desorbed gases:",
    [gas.formula for _, gas in detached],
)
```

## Gas Molecule Construction, Anchor Candidates & Thermochemistry

```python
import numpy as np

from graphatoms import Gas

co2 = Gas.from_name("CO2", sticking=0.5)
co2 = co2.update_energetics(
    energy=-22.9,
    fmax=0.005,
    frequencies=np.array([667.0, 667.0, 1333.0, 2349.0]),
)

print("Formula:", co2.formula, "Geometry:", co2.geometry_type)
print("Rotational symmetry number:", co2.rotational_symmetry_number)
print("Anchor candidates:", co2.get_anchor_candidates())
print(
    f"H(298.15 K) = {co2.get_enthalpy(temp=298.15):.4f} eV, "
    f"G(298.15 K) = {co2.get_free_energy(temp=298.15):.4f} eV"
)
```
