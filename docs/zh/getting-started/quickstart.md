# 快速上手

本指南通过一个完整可运行的工作流演示 `graphatoms` 的核心能力：构建周期表面 `System`、切分局部反应团簇 `Cluster`、计算 `Gas` 理想气体热力学、执行图同构与 ITLEE 等价判定、计算局域吸附基元规范键以及持久化存入数据库。

## 1. 周期表面体系与局部团簇切分

```python
import numpy as np
from ase.build import fcc111

from graphatoms import Cluster, System

atoms = fcc111("Pt", size=(3, 3, 4), vacuum=10.0)
system = System.from_ase(
    atoms,
    parse_bonds={"method": "raw"},
    parse_atoms_is_outer_or_not=True,  # 检测暴露表面原子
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

# 围绕表面原子 0 生长局部团簇：
# 1 跳以内原子可弛豫移动，外延至 2 跳作为固定环境层
cluster = Cluster.from_select(
    system,
    core=np.array([0]),
    method="hop",
    max_moved_threshold=1,
    env_threshold=2,
)
print("Cluster core/moved/fixed:", cluster.ncore, cluster.nmoved, cluster.nfix)
```

## 2. 气相分子与理想气体热力学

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

## 3. 图同构与 ITLEE 几何等价检验

```python
from ase.build import molecule

from graphatoms import System

h2o_a = System.from_ase(molecule("H2O"))
h2o_b = System.from_ase(molecule("H2O"))

# 着色化学键图同构判定
assert h2o_a.is_equivalent(h2o_b, method="graph")

# Williams (2024) ITLEE 几何容差等价判定（L2 容差，单位 Å）
assert h2o_a.is_equivalent(
    h2o_b,
    method="itlee",
    tolerance=0.1,
    fields=("numbers", "is_fix"),
)
```

## 4. 高速局域吸附基元规范键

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

## 5. 数据库持久化存储与原生图读取

```python
from pathlib import Path
from tempfile import TemporaryDirectory

from graphatoms import System
from graphatoms.system.database import get_db

with TemporaryDirectory() as tmp:
    db = get_db(format="sqlite", path=Path(tmp) / "systems.db")
    db.add(system)
    key = db.key_of(system)

    # 跳过 ASE Atoms 中转，直接还原为强类型 System 实例
    restored = db.get_graph(key, cls=System)
    assert restored == system
```

更多架构原理请阅读 [用户指南](../user-guide/data-models.md)，更多完整场景代码请参阅 [使用示例](../examples/index.md)。
