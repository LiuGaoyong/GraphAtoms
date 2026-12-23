# Quick Start

This walkthrough demonstrates the core `graphatoms` workflow in one runnable
script: constructing a periodic surface `System`, carving a local `Cluster`,
computing gas thermochemistry with `Gas`, checking topological and geometric
equivalence, generating a local adsorption motif key, and persisting graphs in
a database.

## 1. Periodic Surface System & Local Cluster

```python
import numpy as np
from ase.build import fcc111

from graphatoms import Cluster, System

atoms = fcc111("Pt", size=(3, 3, 4), vacuum=10.0)
system = System.from_ase(
    atoms,
    parse_bonds={"method": "raw"},
    parse_atoms_is_outer_or_not=True,  # detect exposed surface atoms
)

print(
    "Formula:",
    system.formula,
    "Natoms:",
    system.natoms,
    "Nbonds:",
    system.nbonds,
)
print("Periodic:", system.is_periodic, "Surface atoms:", len(system.idx_outer))
print("BLISS key:", system.get_canonical_key("bliss"))

# Grow a local cluster around surface atom 0:
# atoms within 1 hop may move, atoms up to 2 additional hops form the fixed shell.
cluster = Cluster.from_select(
    system,
    core=np.array([0]),
    method="hop",
    max_moved_threshold=1,
    env_threshold=2,
)
print("Cluster core/moved/fixed:", cluster.ncore, cluster.nmoved, cluster.nfix)
```

## 2. Gas Molecule & Ideal-Gas Thermochemistry

```python
import numpy as np

from graphatoms import Gas

gas = Gas.from_name("CH4", sticking=1.0)
gas = gas.update_energetics(
    energy=-0.5,
    fmax=0.02,
    frequencies=np.array(
        [1300.0, 1300.0, 1300.0, 1500.0, 1500.0, 1500.0, 2900.0, 2900.0, 2900.0]
    ),
)

print(
    "Geometry:",
    gas.geometry_type,
    "Symmetry number:",
    gas.rotational_symmetry_number,
)
print("H(300 K):", round(gas.get_enthalpy(temp=300.0), 4), "eV")
print("G(300 K):", round(gas.get_free_energy(temp=300.0), 4), "eV")
```

## 3. Graph & ITLEE Equivalence Checks

```python
from ase.build import molecule

from graphatoms import System

h2o_a = System.from_ase(molecule("H2O"))
h2o_b = System.from_ase(molecule("H2O"))

# Coloured bond-graph isomorphism
assert h2o_a.is_equivalent(h2o_b, method="graph")

# Williams (2024) ITLEE geometric equivalence with L2 tolerance (Angstrom)
assert h2o_a.is_equivalent(
    h2o_b,
    method="itlee",
    tolerance=0.1,
    fields=("numbers", "is_fix"),
)
```

## 4. Fast Local Adsorption Motif Keys

```python
from ase.build import add_adsorbate, fcc111, molecule

from graphatoms import SubstrateReference, local_adsorption_key

slab = fcc111("Cu", size=(3, 3, 4), vacuum=10.0)
ref = SubstrateReference.from_substrate(slab)

adsorbed = slab.copy()
add_adsorbate(adsorbed, molecule("CO"), height=1.9, position="ontop")

key = local_adsorption_key(
    adsorbed,
    is_adsorbate=len(slab),
    reference=ref,
    method="bliss",
)
motif = local_adsorption_key(
    adsorbed,
    is_adsorbate=len(slab),
    reference=ref,
    return_details=True,
)
print("Local BLISS key:", key)
print(
    "Binding substrate atoms:",
    motif.binding_sub,
    "Desorbed:",
    motif.is_desorbed,
)
```

## 5. Persistent Database Storage

```python
from pathlib import Path
from tempfile import TemporaryDirectory

from graphatoms import System
from graphatoms.system.database import get_db

with TemporaryDirectory() as tmp:
    db = get_db(format="sqlite", path=Path(tmp) / "systems.db")
    db.add(system)
    key = db.key_of(system)

    # Native zero-Atoms-roundtrip SysGraph read
    restored = db.get_graph(key, cls=System)
    assert restored == system
```

Next, explore the [User Guide](../user-guide/data-models.md) for architectural
details or browse runnable cookbooks in [Examples](../examples/index.md).
