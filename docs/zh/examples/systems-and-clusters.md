# 体系、团簇与气相热力学

## 构建表面体系并枚举对称位点轨道

```python
from ase.build import fcc111

from graphatoms import System

slab = fcc111("Pt", size=(3, 3, 4), vacuum=10.0)
sys_ = System.from_ase(
    slab,
    parse_bonds={"method": "raw"},
    parse_atoms_is_outer_or_not=True,
)

# 按位点尺寸 k 分组返回紧凑 int32 位点核心及 BLISS 精确对称轨道简并度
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

## 共享空间索引批量切分局域团簇

```python
import numpy as np
from ase.build import fcc111

from graphatoms import Cluster, System

slab = fcc111("Cu", size=(4, 4, 4), vacuum=10.0)
sys_ = System.from_ase(slab, parse_atoms_is_outer_or_not=True)

# 在多个位点核心间共享同一棵 MICKDTree 与 CSR 邻接表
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

## 增量局域几何更新与脱附气相拆分

```python
import numpy as np
from ase.build import add_adsorbate, fcc111, molecule

from graphatoms import System

slab = fcc111("Pt", size=(3, 3, 3), vacuum=12.0)
sys_ = System.from_ase(slab, parse_atoms_is_outer_or_not=True)

# 1. 仅微扰单个表面原子并局部更新成键与 is_outer
new_pos = sys_.positions.copy()
new_pos[sys_.idx_outer[0], 2] += 0.15
updated = sys_.update_local_geometry(
    new_pos,
    changed_indices=np.array([int(sys_.idx_outer[0])]),
)
assert updated.natoms == sys_.natoms

# 2. 将吸附物抬离至真空层并自动拆分出脱附气相分子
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

## 气相分子构建、吸附锚点候选与热力学计算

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
