# Subgraph Matching & Adsorption Motifs

## Subgraph Isomorphism with Local Pruning & ITLEE Filtering

```python
import numpy as np
from ase.build import fcc111

from graphatoms import Cluster, System
from graphatoms.system.bonds import count_match_sites
from graphatoms.system.subiso import MatchSignature

slab = fcc111("Pt", size=(4, 4, 4), vacuum=10.0)
sys_ = System.from_ase(slab, parse_atoms_is_outer_or_not=True)

# Carve a local surface-site pattern around atom 0
pattern = Cluster.from_select(
    sys_,
    core=np.array([int(sys_.idx_outer[0])]),
    method="hop",
    max_moved_threshold=1,
    env_threshold=1,
)

# O(1) colour/degree prefilter before graph matching
assert MatchSignature.from_graph(sys_).can_match(
    MatchSignature.from_graph(pattern)
)

# Compact int32 match rows using automatic algorithm selection
rows = sys_.get_match_mode(pattern, backend="igraph", algorithm="auto")
print(
    "Total embeddings:", len(rows), "Distinct sites:", count_match_sites(rows)
)

# Local matching intersecting a changed atom + ITLEE geometric verification
local_rows = sys_.get_match_mode(
    pattern,
    must_intersect=[int(sys_.idx_outer[0])],
    use_itlee=True,
    tolerance=0.1,
)
print("Local ITLEE-verified matches:", len(local_rows))
```

## Local Adsorption Motifs (`local_adsorption_key`) & Hydrogen Bonds

```python
from ase.build import add_adsorbate, fcc111, molecule

from graphatoms import (
    SubstrateReference,
    local_adsorption_key,
    rigid_substrate_bliss_key,
)

clean = fcc111("Cu", size=(3, 3, 4), vacuum=10.0)
ref = SubstrateReference.from_substrate(clean)

# Build two equivalent ontop placements of OH on clean Cu(111)
frames = []
for site in ("ontop", (clean.positions[-1, 0], clean.positions[-1, 1])):
    atoms = clean.copy()
    add_adsorbate(atoms, molecule("OH"), height=2.0, position=site)
    frames.append(atoms)

k0 = local_adsorption_key(
    frames[0],
    is_adsorbate=len(clean),
    reference=ref,
    method="bliss",
    include_hbonds=True,
    hbond_min_angle=120.0,
)
k1 = local_adsorption_key(
    frames[1],
    is_adsorbate=len(clean),
    reference=ref,
    method="bliss",
    include_hbonds=True,
    hbond_min_angle=120.0,
)
assert k0 == k1

# Fast full-system key with bond-length signature (~27x faster than full from_ase)
full_fast = rigid_substrate_bliss_key(
    frames[0],
    reference=ref,
    is_adsorbate=len(clean),
    distance_digits=1,
)
print("Local motif key:", k0)
print("Rigid-substrate BLISS key:", full_fast)
```

## PBC-Aware Contact Area (SASA) & Crystal Symmetry

```python
from ase.build import add_adsorbate, fcc111, molecule

from graphatoms.geometry import (
    adsorption_contact_area,
    get_equivalent_atoms,
    get_symmetry_dataset,
)

slab = fcc111("Pt", size=(3, 3, 4), vacuum=10.0)
ds = get_symmetry_dataset(slab)
eq = get_equivalent_atoms(slab)
print(
    "Space group:",
    ds.international if ds is not None else "N/A",
    "Unique orbits:",
    len(set(eq)),
)

co = molecule("CO")
adsorbed = slab.copy()
add_adsorbate(adsorbed, co, height=1.9, position="ontop")
contact = adsorption_contact_area(slab, adsorbed, co)
print(f"Adsorption contact area: {contact:.3f} A^2")
```
