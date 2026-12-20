"""Tests for v4.1.0 spatial index, local updates, SASA, adsorption & poses."""

from __future__ import annotations

import numpy as np
from ase.build import fcc111, molecule

from graphatoms.geometry import (
    SpatialNeighborIndex,
    adsorption_contact_area,
    compute_site_frame,
    generate_adsorption_poses,
    local_sasa,
)
from graphatoms.geometry.rotation import rotate
from graphatoms.geometry.sample import inverse_3d_sphere_surface_sampling
from graphatoms.system import Cluster, Gas, System


def test_spatial_index_batch_select_and_unwrap_to_core() -> None:
    """GA-05 & GA-11: SpatialNeighborIndex, batch select, unwrap_to_core."""
    slab = fcc111("Pt", size=(4, 4, 4), vacuum=10.0)
    sys_obj = System.from_ase(
        slab, parse_bonds={"method": "raw"}, parse_atoms_is_outer_or_not=True
    )
    sidx = sys_obj.get_spatial_index(cutoff=7.0)
    assert isinstance(sidx, SpatialNeighborIndex)
    assert sidx.natoms == sys_obj.natoms

    # Pick a corner top atom so cluster straddles the periodic boundary.
    top_z = slab.positions[:, 2].max()
    top_idxs = np.flatnonzero(slab.positions[:, 2] > top_z - 0.1)
    cores = [np.array([int(i)]) for i in top_idxs[:4]]

    batch_dist = Cluster.batch_from_select(
        sys_obj,
        cores,
        method="distance",
        max_moved_threshold=3.5,
        env_threshold=6.0,
        spatial_index=sidx,
    )
    for core, c_b in zip(cores, batch_dist, strict=True):
        c_s = Cluster.from_select(
            sys_obj,
            core,
            method="distance",
            max_moved_threshold=3.5,
            env_threshold=6.0,
        )
        assert c_b == c_s

    # Local k-hop BFS with 2*env < cell span unwraps continuously with no
    # wrap-around bonds.
    c_hop = Cluster.from_select(
        sys_obj,
        cores[0],
        method="hop",
        max_moved_threshold=1,
        env_threshold=1,
        unwrap_to_core=True,
        as_isolated_cluster=True,
    )
    assert not c_hop.is_periodic
    assert c_hop.cell is None
    # Unwrapped cluster must have continuous bond lengths (< 3.5 A).
    if c_hop.nbonds > 0:
        d_bonds = np.linalg.norm(
            c_hop.positions[c_hop.P[:, 0]] - c_hop.positions[c_hop.P[:, 1]],
            axis=1,
        )
        assert float(d_bonds.max()) < 3.5


def test_update_local_geometry_matches_full_from_ase() -> None:
    """GA-12: incremental local geometry update matches full `from_ase`."""
    slab = fcc111("Pt", size=(4, 4, 4), vacuum=10.0)
    sys0 = System.from_ase(
        slab,
        parse_bonds={"method": "raw"},
        parse_atoms_is_outer_or_not=True,
        parse_bond_distance=True,
    )
    new_pos = np.array(sys0.positions, copy=True)
    # Displace a surface atom significantly to break/form bonds.
    top_atom = int(np.argmax(new_pos[:, 2]))
    new_pos[top_atom] += np.array([0.8, -0.6, 1.4])

    sys_inc = sys0.update_local_geometry(
        new_pos, changed_indices=[top_atom], update_is_outer=True
    )
    moved_atoms = slab.copy()
    moved_atoms.positions = new_pos
    sys_full = System.from_ase(
        moved_atoms,
        parse_bonds={"method": "raw"},
        parse_atoms_is_outer_or_not=True,
        parse_bond_distance=True,
    )

    np.testing.assert_array_equal(sys_inc.P, sys_full.P)
    assert sys_inc.distance is not None and sys_full.distance is not None
    np.testing.assert_allclose(sys_inc.distance, sys_full.distance, atol=1e-5)
    np.testing.assert_array_equal(sys_inc.is_outer, sys_full.is_outer)


def test_adsorption_remove_and_split_desorbed_gas() -> None:
    """GA-06 & GA-17: mark_as_core=False, add_adsorbate, remove_atoms, split."""
    slab = fcc111("Pt", size=(3, 3, 3), vacuum=10.0)
    sys0 = System.from_ase(
        slab,
        parse_bonds={"method": "raw"},
        parse_atoms_is_outer_or_not=True,
    )
    sys0 = sys0.model_copy(
        update={
            "is_core": np.eye(1, len(sys0), 0, dtype=bool).ravel(),
            "is_adsorbate": np.zeros(len(sys0), dtype=bool),
        }
    )
    top_pt = sys0.positions[np.argmax(sys0.positions[:, 2])]
    co = Gas.from_molecule("CO", sticking=1.0)
    co_pos = co.positions - co.positions[0] + top_pt + np.array([0.0, 0.0, 1.9])

    adsorbed = sys0.add_adsorbate(co, positions=co_pos, local_update=True)
    # GA-06: newly adsorbed atoms must NOT be marked as core by default.
    assert adsorbed.is_core is not None
    assert int(adsorbed.is_core.sum()) == 1
    assert not np.any(adsorbed.is_core[-2:])
    assert adsorbed.is_adsorbate is not None
    assert bool(np.all(adsorbed.is_adsorbate[-2:]))

    # Compare bond list against full from_ase.
    full_ads = System.from_ase(
        adsorbed.to_ase(exclude_bond_attributes=True),
        parse_bonds={"method": "raw"},
        parse_atoms_is_outer_or_not=True,
    )
    np.testing.assert_array_equal(adsorbed.P, full_ads.P)

    # remove_atoms recovers original slab bonds and is_outer.
    restored = adsorbed.remove_atoms([len(sys0), len(sys0) + 1])
    np.testing.assert_array_equal(restored.P, sys0.P)
    np.testing.assert_array_equal(restored.is_outer, sys0.is_outer)

    # Desorb CO far into vacuum and extract with split_desorbed_gas.
    des_pos = np.array(adsorbed.positions, copy=True)
    des_pos[-2:, 2] += 6.0
    desorbed = adsorbed.update_local_geometry(
        des_pos, changed_indices=[len(sys0), len(sys0) + 1]
    )
    rem, gases = desorbed.split_desorbed_gas(require_adsorbate_tag=True)
    assert len(gases) == 1
    assert gases[0][1].formula == "CO"
    assert rem.natoms == sys0.natoms


def test_local_sasa_and_adsorption_contact_area_supercell_invariant() -> None:
    """GA-16: PBC-aware adsorption_contact_area is supercell-invariant."""
    co = Gas.from_molecule("CO", sticking=1.0)
    areas = []
    for rep in (3, 5):
        slab = fcc111("Pt", size=(rep, rep, 4), vacuum=12.0)
        sys_r = System.from_ase(slab, parse_bonds={"method": "raw"})
        top_pt = sys_r.positions[np.argmax(sys_r.positions[:, 2])]
        co_pos = (
            co.positions - co.positions[0] + top_pt + np.array([0.0, 0.0, 1.9])
        )
        sys_p = sys_r.add_adsorbate(co, positions=co_pos)
        ca = adsorption_contact_area(sys_r, sys_p, co, shell_cutoff=6.5)
        areas.append(ca)
    assert areas[0] > 5.0
    assert abs(areas[0] - areas[1]) < 1e-4

    # Non-periodic sanity check: local_sasa sum == Structure.area.
    mol_sasa = float(local_sasa(co, [0, 1], shell_cutoff=6.0).sum())
    assert abs(mol_sasa - co.area) < 1e-4


def test_site_frame_anchors_poses_and_deterministic_rng() -> None:
    """GA-18: site frame, planar/bidentate anchors, collision-free poses."""
    slab = fcc111("Pt", size=(3, 3, 4), vacuum=12.0)
    sys_obj = System.from_ase(
        slab, parse_bonds={"method": "raw"}, parse_atoms_is_outer_or_not=True
    )
    sidx = sys_obj.get_spatial_index(cutoff=6.0)
    top_z = slab.positions[:, 2].max()
    top_idxs = np.flatnonzero(slab.positions[:, 2] > top_z - 0.1)

    frame = compute_site_frame(sys_obj, [int(top_idxs[0])], spatial_index=sidx)
    assert np.isfinite(frame.normal).all()
    # Top surface normal must point in +z.
    assert float(frame.normal[2]) > 0.9

    for name in ("O", "CO", "CO2", "C2H4", "CH4"):
        g = Gas.from_molecule(name, sticking=1.0)
        anchors = g.get_anchor_candidates("auto")
        assert len(anchors) >= 1
        poses1 = generate_adsorption_poses(
            sys_obj,
            [int(top_idxs[0])],
            g,
            max_poses=4,
            spatial_index=sidx,
            rng=123,
        )
        poses2 = generate_adsorption_poses(
            sys_obj,
            [int(top_idxs[0])],
            g,
            max_poses=4,
            spatial_index=sidx,
            rng=123,
        )
        assert poses1.ndim == 3 and poses1.shape[1:] == (g.natoms, 3)
        assert len(poses1) >= 1
        np.testing.assert_allclose(poses1, poses2)
        for pose in poses1:
            assert not sidx.has_steric_clash(pose, g.numbers, scale=0.75)

    # Planar molecule (C2H4) must include flat () and bidentate C-C anchors.
    c2h4 = Gas.from_molecule("C2H4", sticking=1.0)
    c2h4_anc = c2h4.get_anchor_candidates("auto")
    assert () in c2h4_anc
    assert any(len(a) == 2 for a in c2h4_anc)

    # Deterministic rotate & sphere sampling.
    pts = molecule("CH4").positions
    r1 = rotate(pts, rng=42)
    r2 = rotate(pts, rng=42)
    np.testing.assert_allclose(r1, r2)
    s1 = inverse_3d_sphere_surface_sampling(16, rng=42)
    s2 = inverse_3d_sphere_surface_sampling(16, rng=42)
    np.testing.assert_allclose(s1, s2)
