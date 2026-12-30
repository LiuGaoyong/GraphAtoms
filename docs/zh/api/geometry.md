# 几何与等价判定（`graphatoms.geometry`）

## 成键感知与表面原子检测

::: graphatoms.geometry.bond_list
    options:
      members:
        - bond_list

::: graphatoms.geometry.inner_outer
    options:
      members:
        - check_atoms_is_inner
        - check_atom_is_inner
        - atom_exposure_fraction

## 混合 PBC 空间索引与 MIC 近邻

::: graphatoms.geometry.neighbors
    options:
      members:
        - SpatialNeighborIndex
        - k_hop_neighbors

::: graphatoms.geometry._neighbors_builtin
    options:
      members:
        - MICKDTree
        - is_periodic
        - complete_cell
        - displacements_mic
        - lattice_shifts
        - cartesian_lattice_shifts
        - aabb_mic_candidates
        - mic_pairs_within
        - mic_self_pairs_within

## Array API 最小镜像约定

::: graphatoms.geometry.mic
    options:
      members:
        - wrap_positions
        - translate_pretty
        - naive_find_mic
        - general_find_mic
        - find_mic

## ITLEE 与外部结构等价

::: graphatoms.geometry.itlee
    options:
      members:
        - ITLEEResult
        - ITLEEReference
        - max_safe_delta
        - delta_from_energy_error
        - itlee_check_permutation
        - itlee_check_rows
        - itlee_equiv

::: graphatoms.geometry.compare
    options:
      members:
        - as_atoms
        - ase_equivalent
        - pymatgen_equivalent

## SASA、对称性、旋转与球面采样

::: graphatoms.geometry.sasa
    options:
      members:
        - local_sasa
        - adsorption_contact_area

::: graphatoms.geometry.symmetry
    options:
      members:
        - get_symmetry_dataset
        - get_equivalent_atoms
        - get_point_group_equivalent_atoms

::: graphatoms.geometry.rotation
    options:
      members:
        - rotate
        - kabsch

::: graphatoms.geometry.sample
    options:
      members:
        - antipodal_fibonacci_lattice
        - fibonacci_lattice
        - inverse_3d_sphere_surface_sampling

!!! note "已弃用的旧版吸附位点与构象接口"
    `graphatoms.geometry.sites`（`AdsorptionSite`、`find_sites_pymatgen`、`find_sites_acat`）与 `graphatoms.geometry.adsorption`（`SiteFrame`、`compute_site_frame`、`generate_adsorption_poses`）仅保留向后兼容封装，新代码请统一改从 `adsorption.geometry` 导入。
