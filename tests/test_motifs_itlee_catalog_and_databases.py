"""Tests for local motifs, ITLEE matching, catalog matching, and databases."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk, fcc111, molecule
from ase.cluster import Icosahedron
from scipy.spatial.transform import Rotation as Rot

import graphatoms
from graphatoms import (
    CatalogMatcher,
    Cluster,
    Gas,
    SubstrateReference,
    SysGraph,
    System,
    detect_substrate_reconstruction,
    local_adsorption_key,
    local_adsorption_keys,
)
from graphatoms.geometry import (
    SpatialNeighborIndex,
    atom_exposure_fraction,
    bond_list,
    check_atom_is_inner,
    check_atoms_is_inner,
    get_point_group_equivalent_atoms,
    itlee_check_permutation,
    itlee_check_rows,
    itlee_equiv,
)
from graphatoms.geometry.sasa import adsorption_contact_area, local_sasa
from graphatoms.system import match_local_itlee
from graphatoms.system.database import PackedH5DB, get_db
from graphatoms.system.itlee_match import match_itlee
from graphatoms.utils._arrayff import _reset_arrayff_cache


def test_lazy_version_and_atomtag_invariants() -> None:
    ver = graphatoms.__version__
    assert isinstance(ver, str) and len(ver) > 0
    # AtomTag invariants must remain strictly enforced.
    h2 = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]])
    with pytest.raises(ValueError, match="All atoms are fixed"):
        SysGraph.from_ase(h2, is_fix=np.array([True, True]))
    with pytest.raises(ValueError, match="Core atoms cannot be fixed"):
        SysGraph.from_ase(
            h2,
            is_core=np.array([True, False]),
            is_fix=np.array([True, False]),
        )


def test_substrate_ref_bundle_and_bottom_anchor_resilience() -> None:
    slab = fcc111("Pt", size=(3, 3, 4), vacuum=10.0)
    ref = SubstrateReference.from_substrate(slab)
    bundle = ref.to_array_bundle()
    assert isinstance(bundle["positions"], np.ndarray)
    restored = SubstrateReference.from_array_bundle(bundle)
    np.testing.assert_array_equal(restored.numbers, ref.numbers)
    np.testing.assert_allclose(restored.positions, ref.positions)
    np.testing.assert_array_equal(restored.cn0, ref.cn0)
    np.testing.assert_array_equal(restored.wl_rank, ref.wl_rank)
    assert restored.bond_rule_signature == ref.bond_rule_signature

    # Permute atoms, apply periodic shift, AND perturb top-layer surface atom
    # strongly; bottom-layer anchor must still resolve every atom onto a valid
    # symmetry-equivalent lattice site and capture the perturbed top atom.
    rng = np.random.default_rng(7)
    perm = rng.permutation(len(slab))
    moved = slab.copy()
    top_idx = int(np.argmax(moved.positions[:, 2]))
    moved.positions[top_idx] += np.array([0.35, -0.25, 0.45])
    moved.positions += np.array([1.2, 0.7, 0.0])
    moved.wrap()
    permuted = moved[perm]
    mapped = ref.map_indices(permuted.numbers, permuted.positions)
    assert len(set(mapped.tolist())) == len(slab)
    np.testing.assert_array_equal(ref.wl_rank[mapped], ref.wl_rank[perm])
    report_move = detect_substrate_reconstruction(
        permuted, ref, disp_threshold=0.3
    )
    assert report_move.reconstructed
    assert report_move.max_displacement >= 0.45

    # When lateral translational symmetry is broken by a bottom-layer dopant,
    # bottom-layer anchoring recovers the exact permutation even under strong
    # top-layer perturbation + periodic shift.
    doped = slab.copy()
    doped.numbers[0] = 79  # Au marker in bottom layer
    ref_doped = SubstrateReference.from_substrate(doped)
    moved_d = doped.copy()
    moved_d.positions[top_idx] += np.array([0.35, -0.25, 0.45])
    moved_d.positions += np.array([1.2, 0.7, 0.0])
    moved_d.wrap()
    permuted_d = moved_d[perm]
    mapped_d = ref_doped.map_indices(permuted_d.numbers, permuted_d.positions)
    np.testing.assert_array_equal(mapped_d, perm)


def test_local_key_inter_adsorbate_hbond_and_reconstruction() -> None:
    slab = fcc111("Pt", size=(3, 3, 3), vacuum=12.0)
    z_top = float(slab.positions[:, 2].max())
    n_sub = len(slab)

    # Two water-like polar OH adsorbates forming an inter-adsorbate H-bond.
    ads = Atoms(
        "OHOH",
        positions=[
            [slab.positions[-1, 0], slab.positions[-1, 1], z_top + 2.0],
            [slab.positions[-1, 0] + 0.98, slab.positions[-1, 1], z_top + 2.1],
            [slab.positions[-1, 0] + 2.65, slab.positions[-1, 1], z_top + 2.0],
            [slab.positions[-1, 0] + 3.40, slab.positions[-1, 1], z_top + 2.6],
        ],
    )
    frame = slab + ads
    ref = SubstrateReference.from_substrate(slab)

    motif_def = local_adsorption_key(
        frame, is_adsorbate=n_sub, reference=ref, return_details=True
    )
    motif_dist = local_adsorption_key(
        frame,
        is_adsorbate=n_sub,
        reference=ref,
        distinguish_inter_adsorbate_hbond=True,
        return_details=True,
    )
    assert len(motif_dist.inter_adsorbate_hbonds) == 1
    assert motif_dist.key != motif_def.key
    assert motif_dist.substrate_reconstructed is None

    # Reconstruction detection: pull one top substrate atom out by 1.2 A.
    recon_frame = frame.copy()
    recon_frame.positions[n_sub - 1, 2] += 1.2
    rep = detect_substrate_reconstruction(
        recon_frame, ref, is_adsorbate=n_sub, disp_threshold=0.5
    )
    assert rep.reconstructed is True
    assert (n_sub - 1) in rep.displaced_atoms
    assert len(rep.broken_bonds) > 0

    motif_clean = local_adsorption_key(
        frame,
        is_adsorbate=n_sub,
        reference=ref,
        detect_reconstruction=True,
        return_details=True,
    )
    motif_recon = local_adsorption_key(
        recon_frame,
        is_adsorbate=n_sub,
        reference=ref,
        detect_reconstruction=True,
        return_details=True,
    )
    assert motif_clean.substrate_reconstructed is False
    assert motif_recon.substrate_reconstructed is True
    assert motif_recon.key != motif_clean.key

    batch = local_adsorption_keys(
        [frame, recon_frame],
        is_adsorbate=n_sub,
        reference=ref,
        detect_reconstruction=True,
        return_details=True,
    )
    assert batch[0].key == motif_clean.key
    assert batch[1].key == motif_recon.key


def test_itlee_symmetric_pt55_planar_flip_alloy_colors_and_local() -> None:
    # 1) High-symmetry Pt55 icosahedron: triad + Hungarian solves in ms.
    pt55 = Icosahedron("Pt", noshells=3)
    assert len(pt55) == 55
    rng = np.random.default_rng(42)
    rot = Rot.from_euler("zyx", [0.43, 0.87, 1.29]).as_matrix()
    perm = rng.permutation(len(pt55))
    cur = (pt55.positions @ rot.T + np.array([3.0, -2.0, 1.5]))[perm]
    t0 = time.perf_counter()
    res = itlee_equiv(pt55.positions, cur, delta=0.1)
    dt = time.perf_counter() - t0
    assert res is not None
    assert res.is_valid
    assert res.rmsd < 1e-6
    assert dt < 2.0

    # 2) Planar site normal flip guard.
    tri_ref = np.array([[0.0, 0.0, 0.0], [2.5, 0.0, 0.0], [1.25, 2.165, 0.0]])
    rot_flip = np.diag([1.0, -1.0, -1.0])  # 180-deg flip about x
    tri_cur = tri_ref @ rot_flip.T
    assert (
        itlee_equiv(
            tri_ref,
            tri_cur,
            delta=0.1,
            normal_ref=[0.0, 0.0, 1.0],
            normal_cur=[0.0, 0.0, -1.0],
            max_normal_angle=60.0,
        )
        is not None
    )
    assert (
        itlee_check_permutation(
            tri_ref,
            tri_cur,
            [0, 1, 2],
            delta=0.1,
            normal_ref=[0.0, 0.0, 1.0],
            normal_cur=[0.0, 0.0, 1.0],
            max_normal_angle=60.0,
        )
        is None
    )
    valid_rows, _ = itlee_check_rows(
        tri_ref,
        np.stack([tri_ref, tri_cur], axis=0),
        delta=0.1,
        normal_ref=[0.0, 0.0, 1.0],
        normal_cur=np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]]),
        max_normal_angle=60.0,
    )
    assert valid_rows.tolist() == [True, False]

    # 3) Custom alloy colors in match_itlee (Pd shares color with Pt).
    slab_pt = System.from_ase(fcc111("Pt", size=(3, 3, 3), vacuum=10.0))
    cl_pt = Cluster.from_select(
        slab_pt, [len(slab_pt) - 1], max_moved_threshold=3.0, env_threshold=3.0
    )
    alloy_atoms = slab_pt.to_ase()
    alloy_atoms.numbers[len(alloy_atoms) - 1] = 46  # Pd at Pt site
    slab_alloy = System.from_ase(alloy_atoms)
    # Give Pd the same node_color as Pt surface atoms.
    custom_colors = slab_pt.node_colors.copy()
    m_alloy = match_itlee(
        cl_pt,
        slab_alloy,
        tolerance=0.2,
        target_colors=custom_colors,
    )
    assert isinstance(m_alloy, np.ndarray) and m_alloy.shape[0] > 0

    # 4) Graph-independent match_local_itlee on periodic slab.
    top_center = slab_pt.positions[-1]
    loc_hit = match_local_itlee(cl_pt, slab_pt, center=top_center, delta=0.15)
    assert loc_hit is not None
    matched_idx, loc_res = loc_hit
    assert len(matched_idx) == cl_pt.natoms
    assert loc_res.rmsd < 1e-5


def test_inner_outer_exposure_sasa_and_point_group() -> None:
    slab = fcc111("Pt", size=(3, 3, 4), vacuum=10.0)
    adj = bond_list(slab)
    sym = adj + adj.T
    exposed = atom_exposure_fraction(
        slab.numbers, slab.positions, sym, cell=slab.cell.array, pbc=slab.pbc
    )
    assert exposed.shape == (len(slab),)
    # Middle bulk layers have 0 exposure; outer layers have positive exposure.
    z = slab.positions[:, 2]
    z_mid = (z > z.min() + 0.5) & (z < z.max() - 0.5)
    assert np.all(exposed[z_mid] == 0.0)
    assert np.all(exposed[~z_mid] > 0.01)

    inner_vec = check_atoms_is_inner(
        slab.numbers, slab.positions, sym, cell=slab.cell.array, pbc=slab.pbc
    )
    for idx in (0, len(slab) // 2, len(slab) - 1):
        assert check_atom_is_inner(
            idx,
            slab.numbers,
            slab.positions,
            sym[[idx]],
            cell=slab.cell.array,
            pbc=slab.pbc,
        ) == bool(inner_vec[idx])

    # Spatial occlusion mode runs cleanly.
    inner_sp = check_atoms_is_inner(
        slab.numbers,
        slab.positions,
        sym,
        cell=slab.cell.array,
        pbc=slab.pbc,
        spatial_occlusion=True,
    )
    assert np.array_equal(inner_sp, inner_vec)

    # SASA spanning-tree unwrap for long alkane chain crossing PBC boundary.
    chain = Atoms(
        "C6",
        positions=[[0.5 + 1.5 * i, 5.0, 5.0] for i in range(6)],
        cell=[10.0, 10.0, 10.0],
        pbc=True,
    )
    chain_wrapped = chain.copy()
    chain_wrapped.positions[:, 0] += 5.0
    chain_wrapped.wrap()
    s1 = local_sasa(chain, np.arange(6), n_points=100)
    s2 = local_sasa(chain_wrapped, np.arange(6), n_points=100)
    np.testing.assert_allclose(s1, s2, atol=1e-4)

    # adsorption_contact_area return_breakdown & move_tol.
    co = molecule("CO")
    co.translate([slab.positions[-1, 0], slab.positions[-1, 1], z.max() + 2.0])
    prod = slab + co
    area, bd = adsorption_contact_area(
        slab, prod, co, n_points=100, move_tol=1e-3, return_breakdown=True
    )
    assert area > 0.0
    assert bd["contact_area"] == pytest.approx(
        0.5 * (bd["sasa_reactant"] + bd["sasa_gas"] - bd["sasa_product"])
    )

    # Point-group symmetry on Pt55 icosahedron (I_h -> exactly 4 orbits).
    pt55 = Icosahedron("Pt", noshells=3)
    orbits = get_point_group_equivalent_atoms(pt55, symprec=1e-2)
    counts = sorted(np.bincount(orbits).tolist())
    assert counts == [1, 12, 12, 30]


def test_sites_respect_tags_buried_cavity_and_mutations() -> None:
    # 1) Pre-covered BLISS sites with respect_tags=True.
    slab = System.from_ase(
        fcc111("Pt", size=(3, 3, 3), vacuum=10.0),
        parse_atoms_is_outer_or_not=True,
    )
    # Mark one top-layer atom as is_core -> breaks symmetry with respect_tags.
    core_mask = np.zeros(len(slab), dtype=bool)
    core_mask[-1] = True
    tagged = slab.model_copy(update={"is_core": core_mask})
    sites_untagged = tagged.get_site_core_idx(max_ncore=1, respect_tags=False)
    sites_tagged = tagged.get_site_core_idx(max_ncore=1, respect_tags=True)
    assert len(sites_tagged) > len(sites_untagged)

    # 2) Buried vacancy cavity inside 3x3x3 bulk Pt should not emit buried
    #    3-core surface hollow sites.
    b = bulk("Pt", "fcc", a=3.92, cubic=True).repeat((3, 3, 3))
    center_idx = int(
        np.argmin(
            np.linalg.norm(b.positions - b.positions.mean(axis=0), axis=1)
        )
    )
    del b[center_idx]
    b_sys = System.from_ase(b, parse_atoms_is_outer_or_not=True)
    cores_dict = b_sys.get_site_cores(max_ncore=3, surface_only=True)
    assert len(cores_dict[3]) == 0

    # 3) _update_local_geometry with spatial_index + exact delta_cn on Cluster.
    cl = Cluster.from_select(
        slab,
        [len(slab) - 1],
        method="hop",
        max_moved_threshold=1,
        env_threshold=2,
    )
    assert cl.coordination is not None
    orig_cn = cl.coordination.copy()
    sp_idx = SpatialNeighborIndex.from_sysgraph(cl, max_cutoff=6.0)
    pos2 = cl.positions.copy()
    pos2[0] += np.array([0.02, -0.01, 0.01])
    cl_u1 = cl.update_local_geometry(pos2, [0])
    cl_u2 = cl.update_local_geometry(pos2, [0], spatial_index=sp_idx)
    assert cl_u1.coordination is not None and cl_u2.coordination is not None
    np.testing.assert_array_equal(cl_u1.coordination, orig_cn)
    np.testing.assert_array_equal(cl_u2.coordination, orig_cn)

    # update_adsorption on Cluster preserves parent CN and adds new bonds.
    co = molecule("CO")
    co.translate(
        [cl.positions[0, 0], cl.positions[0, 1], cl.positions[0, 2] + 1.9]
    )
    cl_ads = cl.update_adsorption(co)
    assert cl_ads.coordination is not None
    # Unbound fixed/boundary atoms keep their exact parent coordination!
    assert int(cl_ads.coordination[0]) >= int(orig_cn[0])
    for i in range(len(cl)):
        assert int(cl_ads.coordination[i]) >= int(orig_cn[i])


def test_catalog_matcher_connected_and_disconnected_patterns() -> None:
    slab_atoms = fcc111("Pt", size=(3, 3, 3), vacuum=12.0)
    z_top = float(slab_atoms.positions[:, 2].max())
    # Add two separated CO molecules on top sites.
    co1 = Atoms(
        "CO",
        positions=[
            [
                slab_atoms.positions[-1, 0],
                slab_atoms.positions[-1, 1],
                z_top + 1.9,
            ],
            [
                slab_atoms.positions[-1, 0],
                slab_atoms.positions[-1, 1],
                z_top + 3.05,
            ],
        ],
    )
    co2 = Atoms(
        "CO",
        positions=[
            [
                slab_atoms.positions[-2, 0],
                slab_atoms.positions[-2, 1],
                z_top + 1.9,
            ],
            [
                slab_atoms.positions[-2, 0],
                slab_atoms.positions[-2, 1],
                z_top + 3.05,
            ],
        ],
    )
    sys = System.from_ase(slab_atoms + co1 + co2)
    c1_idx = len(slab_atoms)
    c2_idx = len(slab_atoms) + 2

    # Connected pattern: single Pt-CO cluster.
    pat_conn = Cluster.from_select(
        sys, [c1_idx], method="hop", max_moved_threshold=1, env_threshold=1
    )
    # Disconnected pattern: two C-O fragments without any bond between them.
    pat_disc_atoms = Atoms(
        "COCO",
        positions=sys.positions[[c1_idx, c1_idx + 1, c2_idx, c2_idx + 1]],
    )
    pat_disc = Cluster.from_ase(
        pat_disc_atoms,
        coordination=sys.CN[[c1_idx, c1_idx + 1, c2_idx, c2_idx + 1]],
        is_fix=np.array([False, False, False, False]),
    )
    assert not pat_disc.is_connected

    cat = CatalogMatcher({"conn": pat_conn, "disc": pat_disc})
    res_cat = cat.match_target(sys, must_intersect=[c1_idx])
    ref_conn = sys.get_match_mode(pat_conn, must_intersect=[c1_idx])
    ref_disc = sys.get_match_mode(pat_disc, must_intersect=[c1_idx])
    assert "conn" in res_cat and ref_conn is not None
    np.testing.assert_array_equal(res_cat["conn"], ref_conn)
    assert "disc" in res_cat and ref_disc is not None
    np.testing.assert_array_equal(res_cat["disc"], ref_disc)

    # Also test with ITLEE geometric verification.
    res_it = cat.match_target(
        sys, must_intersect=[c1_idx], use_itlee=True, tolerance=0.2
    )
    assert "conn" in res_it and "disc" in res_it


def test_energetics_low_freq_treatments_and_tst_prefactor() -> None:
    is_g = SysGraph.from_ase(
        Atoms("CO", positions=[[0, 0, 0], [1.15, 0, 0]]),
        energy=-10.0,
        fmax=0.001,
        frequencies=np.array([5.0, 25.0, 400.0, 2000.0]),
    )
    ts_g = SysGraph.from_ase(
        Atoms("CO", positions=[[0, 0, 0], [1.35, 0, 0]]),
        energy=-9.2,
        fmax=0.005,
        frequencies=np.array([-350.0, 15.0, 420.0, 1800.0]),
    )
    s_drop = is_g.get_entropy(fqmin=50.0, temp=300.0, low_freq_treatment="drop")
    s_clamp = is_g.get_entropy(
        fqmin=50.0, temp=300.0, low_freq_treatment="clamp"
    )
    s_grimme = is_g.get_entropy(
        fqmin=50.0, temp=300.0, low_freq_treatment="grimme"
    )
    # Clamping includes the two low modes -> larger entropy than dropping them.
    assert s_clamp > s_drop
    assert np.isfinite(s_grimme) and s_grimme > s_drop

    f_grimme = is_g.get_free_energy(
        fqmin=50.0, temp=300.0, low_freq_treatment="grimme"
    )
    assert np.isfinite(f_grimme)

    nu_eyring = is_g.harmonic_tst_prefactor(
        ts_g, temp=300.0, fqmin=50.0, low_freq_treatment="clamp", mode="eyring"
    )
    nu_vin = is_g.harmonic_tst_prefactor(
        ts_g,
        temp=300.0,
        fqmin=50.0,
        low_freq_treatment="clamp",
        mode="vineyard",
    )
    assert 1e9 < nu_eyring < 1e16
    assert 1e9 < nu_vin < 1e16


@pytest.mark.parametrize(
    "fmt",
    ["dict", "sqlite", "hdf5", "folder", "packed_h5"],
)
def test_databases_batch_delete_compact_query_and_mic_check_same(
    tmp_path: Path, fmt: str
) -> None:
    kwargs: dict = {"single_writer": True}
    if fmt == "folder":
        kwargs.update({"compress": True, "use_index": True})
        path = tmp_path / "dir_db"
    elif fmt == "sqlite":
        path = tmp_path / "test.db"
    elif fmt in ("hdf5", "packed_h5"):
        path = tmp_path / f"{fmt}.h5"
    else:
        path = None

    db = get_db(format=fmt, path=path, **kwargs)
    co = Gas.from_ase(
        molecule("CO"),
        energy=-14.5,
        fmax=0.002,
        frequencies=np.array([2100.0]),
        symmetry_number=1,
        spin=0.0,
    )
    h2o = Gas.from_ase(
        molecule("H2O"),
        energy=-12.1,
        fmax=0.003,
        frequencies=np.array([1600.0, 3600.0, 3700.0]),
    )
    slab = System.from_ase(
        fcc111("Cu", size=(2, 2, 2), vacuum=10.0),
        energy=-30.0,
        fmax=0.01,
        parse_atoms_is_outer_or_not=True,
    )
    n_added = db.add_many([co, h2o, slab])
    assert n_added == 3
    assert len(db) == 3

    # Periodic MIC _check_same accepts wrapped periodic image of slab.
    wrapped_slab = slab.model_copy(
        update={
            "positions": slab.positions + slab.ase_cell.array[0],
        }
    )
    assert (
        db.add(wrapped_slab, check_positions=True, check_threshold=0.05)
        is False
    )

    # Streaming iter_graphs + query.
    streamed = list(db.iter_graphs(batch_size=2))
    assert len(streamed) == 3

    q_energy = db.query(energy_min=-15.0, energy_max=-13.0)
    assert len(q_energy) == 1
    assert q_energy[0][1].formula == "CO"

    q_nat = db.query(natoms=3)
    assert len(q_nat) == 1
    assert q_nat[0][1].formula == "H2O"

    # Delete + compact + reload from disk.
    k_h2o = db.key_of(h2o)
    assert db.delete(k_h2o) == 1
    assert len(db) == 2
    assert k_h2o not in db
    db.compact()
    assert len(db) == 2
    db.close()

    if path is not None:
        db2 = get_db(format=fmt, path=path, **kwargs)
        assert len(db2) == 2
        g_co = db2.get_graph(db2.key_of(co), cls=Gas)
        assert g_co.energy == pytest.approx(-14.5)
        assert g_co.symmetry_number == 1
        assert g_co.spin == pytest.approx(0.0)
        g_slab = db2.get_graph(db2.key_of(slab), cls=System)
        assert g_slab.is_outer is not None
        np.testing.assert_array_equal(g_slab.is_outer, slab.is_outer)
        db2.close()

    if fmt == "packed_h5":
        assert isinstance(db, PackedH5DB)


def test_arrayff_and_builtin_backend_parity_clash_and_bonds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    slab = fcc111("Pt", size=(3, 3, 4), vacuum=10.0)
    probe_clash = np.array(
        [
            [
                slab.positions[-1, 0],
                slab.positions[-1, 1],
                slab.positions[-1, 2] + 0.5,
            ]
        ]
    )
    probe_clear = np.array(
        [
            [
                slab.positions[-1, 0],
                slab.positions[-1, 1],
                slab.positions[-1, 2] + 4.0,
            ]
        ]
    )

    results: list[tuple[np.ndarray, bool, bool]] = []
    for mode in ("auto", "0"):
        monkeypatch.setenv("GRAPHATOMS_USE_ARRAYFF", mode)
        _reset_arrayff_cache()
        adj = bond_list(slab).tocoo()
        edges = np.sort(np.column_stack([adj.row, adj.col]), axis=0)
        sp_idx = SpatialNeighborIndex(
            slab.positions,
            slab.numbers,
            cell=slab.cell.array,
            pbc=slab.pbc,
            cutoff=6.0,
        )
        c1 = sp_idx.has_steric_clash(probe_clash, [6], scale=0.75)
        c2 = sp_idx.has_steric_clash(probe_clear, [6], scale=0.75)
        results.append((edges, c1, c2))
    _reset_arrayff_cache()

    np.testing.assert_array_equal(results[0][0], results[1][0])
    assert results[0][1] is True and results[1][1] is True
    assert results[0][2] is False and results[1][2] is False
