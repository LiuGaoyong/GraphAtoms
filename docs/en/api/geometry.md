# Geometry & Equivalence (`graphatoms.geometry`)

## Bond Perception & Surface Detection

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

## Mixed-PBC Spatial Index & MIC Neighbors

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

## Array-API Minimum Image Convention

::: graphatoms.geometry.mic
    options:
      members:
        - wrap_positions
        - translate_pretty
        - naive_find_mic
        - general_find_mic
        - find_mic

## ITLEE & Structure Equivalence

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

## SASA, Symmetry, Rotation & Sampling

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

!!! note "Deprecated site-finding and pose helpers"
    `graphatoms.geometry.sites` (`AdsorptionSite`, `find_sites_pymatgen`,
    `find_sites_acat`) and `graphatoms.geometry.adsorption` (`SiteFrame`,
    `compute_site_frame`, `generate_adsorption_poses`) remain available for
    backward compatibility, but new code should import them from
    `adsorption.geometry`.
