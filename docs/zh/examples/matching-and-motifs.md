# 子图匹配与吸附基元

## 局域剪枝子图同构与 ITLEE 几何验证

```python
import numpy as np
from ase.build import fcc111

from graphatoms import Cluster, System
from graphatoms.system.bonds import count_match_sites
from graphatoms.system.subiso import MatchSignature

slab = fcc111("Pt", size=(4, 4, 4), vacuum=10.0)
sys_ = System.from_ase(slab, parse_atoms_is_outer_or_not=True)

# 切分围绕表层原子 0 的局域位点模式
pattern = Cluster.from_select(
    sys_,
    core=np.array([int(sys_.idx_outer[0])]),
    method="hop",
    max_moved_threshold=1,
    env_threshold=1,
)

# 匹配前执行 O(1) 颜色多重集/度数快速预筛
assert MatchSignature.from_graph(sys_).can_match(
    MatchSignature.from_graph(pattern)
)

# 自适应算法选择并返回紧凑 int32 匹配行
rows = sys_.get_match_mode(pattern, backend="igraph", algorithm="auto")
print(
    "Total embeddings:", len(rows), "Distinct sites:", count_match_sites(rows)
)

# 仅搜索与变动原子相交的局域嵌入并叠加 ITLEE 几何容差验证
local_rows = sys_.get_match_mode(
    pattern,
    must_intersect=[int(sys_.idx_outer[0])],
    use_itlee=True,
    tolerance=0.1,
)
print("Local ITLEE-verified matches:", len(local_rows))
```

## 局域吸附基元键（`local_adsorption_key`）与氢键区分

```python
from ase.build import add_adsorbate, fcc111, molecule

from graphatoms import (
    SubstrateReference,
    local_adsorption_key,
    rigid_substrate_bliss_key,
)

clean = fcc111("Cu", size=(3, 3, 4), vacuum=10.0)
ref = SubstrateReference.from_substrate(clean)

# 在洁净 Cu(111) 上构造两处对称等价的 OH 顶位吸附构型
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

# 带键长签名的全系统快速 BLISS 键（较完整 from_ase 快 ~27x 且逐字节一致）
full_fast = rigid_substrate_bliss_key(
    frames[0],
    reference=ref,
    is_adsorbate=len(clean),
    distance_digits=1,
)
print("Local motif key:", k0)
print("Rigid-substrate BLISS key:", full_fast)
```

## 周期局域接触面积（SASA）与晶体对称性分析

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
