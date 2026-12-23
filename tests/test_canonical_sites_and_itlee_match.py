"""Tests for canonical keys, surface sites, local keys, and ITLEE matching."""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk, fcc100, fcc111

from graphatoms import (
    Cluster,
    SubstrateReference,
    SysGraph,
    System,
    local_adsorption_key,
)
from graphatoms.geometry.itlee import ITLEEReference, delta_from_energy_error
from graphatoms.system._canonical import (
    canonical_key_from_arrays,
    distance_signature_from_arrays,
    wl_hashes_from_arrays,
)
from graphatoms.system._local_bonds import _bond_pairs_general
from graphatoms.system._match_utils import matchmode2nmatch
from graphatoms.utils.subgraph import map_index, subgraph


def test_sites_filter_periodic_winding_cycles_and_distinguish_fcc_hcp() -> None:
    # 3x3 Pt(100) has no 3-fold hollow sites; winding collinear 3-cycles must
    # be filtered out.
    s100 = System.from_ase(
        fcc100("Pt", (3, 3, 2), vacuum=10.0), parse_atoms_is_outer_or_not=True
    )
    cores100 = s100.get_site_cores(max_ncore=4)
    assert len(cores100[3]) == 0

    # 3x3x4 Pt(111) top layer: exactly 2 hollow classes (9 fcc + 9 hcp = 18),
    # no collinear winding 3-cycles, for both default ("bliss") and "wl".
    slab3 = fcc111("Pt", (3, 3, 4), vacuum=10.0)
    s3 = System.from_ase(slab3, parse_atoms_is_outer_or_not=True)
    top3 = slab3.positions[:, 2] > float(slab3.positions[:, 2].mean())
    for method in ("bliss", "wl"):
        cores, counts, _ = s3.get_site_cores(
            max_ncore=3,
            active=top3,
            reduce_method=method,
            return_orbits=True,
        )
        assert len(cores[3]) == 2
        assert sorted(counts[3].tolist()) == [9, 9]

    # 2-layer 3x3 Pt(111) slab must not return slab-spanning internal vertical
    # triangles connecting top and bottom faces.
    s2l = System.from_ase(
        fcc111("Pt", (3, 3, 2), vacuum=10.0), parse_atoms_is_outer_or_not=True
    )
    c2l = s2l.get_site_cores(max_ncore=3)
    z2l = s2l.positions[:, 2]
    for tri in c2l[3]:
        assert float(z2l[tri].max() - z2l[tri].min()) < 0.5

    # Empty sites matrix must have shape (0, natoms) and dtype bool.
    empty_mask = s3.get_site_core(max_ncore=0)
    assert empty_mask.shape == (0, len(s3))
    assert empty_mask.dtype == np.bool_


def test_wl_delimiter_prevents_heteronuclear_collisions() -> None:
    # H-Na heteronuclear dimer must NOT assign identical WL hashes to H and Na.
    h_hna = wl_hashes_from_arrays(
        np.array([1, 11]), np.array([[0, 1]]), hash_depth=3, atomcolor=[1, 11]
    )
    assert h_hna[0] != h_hna[1]

    # H-Na-Na vs H-H-Rg triangles must produce distinct WL hashes and keys.
    h_a = wl_hashes_from_arrays(
        np.array([1, 11, 11]),
        np.array([[0, 1], [1, 2], [0, 2]]),
        hash_depth=3,
        atomcolor=[1, 11, 11],
    )
    h_b = wl_hashes_from_arrays(
        np.array([1, 1, 111]),
        np.array([[0, 1], [1, 2], [0, 2]]),
        hash_depth=3,
        atomcolor=[1, 1, 111],
    )
    assert sorted(h_a) != sorted(h_b)

    tri_pos = np.array(
        [[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [0.75, 1.3, 0.0], [0.75, 0.4, 1.5]]
    )
    k_a = local_adsorption_key(
        Atoms(numbers=[1, 11, 11, 6], positions=tri_pos),
        is_adsorbate=[3],
        substrate_color="element",
        substrate_topology="binding",
        method="wl",
        parse_bonds={"method": "raw", "cfg": {"plus_factor": 1.0}},
    )
    k_b = local_adsorption_key(
        Atoms(numbers=[1, 1, 111, 6], positions=tri_pos),
        is_adsorbate=[3],
        substrate_color="element",
        substrate_topology="binding",
        method="wl",
        parse_bonds={"method": "raw", "cfg": {"plus_factor": 1.0}},
    )
    assert k_a != k_b


def test_bliss_int32_overflow_and_dist_sig_uint64() -> None:
    # distance_digits=9 produces edge colors > 2^31-1; must not overflow BLISS.
    k9 = canonical_key_from_arrays(
        np.array([6, 6]),
        np.array([[0, 1]]),
        method="bliss",
        distances=np.array([1.54]),
        distance_digits=9,
        distance_mode="edge",
    )
    assert isinstance(k9, str) and len(k9) == 32

    # distance_signature_from_arrays with >= 32,768 distinct colors must not
    # sign-extend lo_r on shift; also rejects mismatched distance length.
    n = 32_770
    nums = np.ones(n, dtype=np.int64)
    cn = np.arange(n, dtype=np.int64)
    pair = np.array([[32_768, 32_769]], dtype=np.int32)
    dist = np.array([1.5], dtype=np.float64)
    sig_fast = distance_signature_from_arrays(
        nums, cn, pair, dist, distance_digits=2
    )
    # Slow path (distance_digits=7 bypasses fast int path) must match pattern.
    sig_exact = distance_signature_from_arrays(
        nums, cn, pair, np.array([1.5]), distance_digits=7
    )
    assert isinstance(sig_fast, str) and isinstance(sig_exact, str)
    # Verify exact text equivalence against reference formula.
    from graphatoms.system._canonical import _hash_text

    lines = [f"{int(nums[idx])}-{int(cn[idx])}-#" for idx in range(n)]
    c_a = f"{int(nums[32_768])}-{int(cn[32_768])}-"
    c_b = f"{int(nums[32_769])}-{int(cn[32_769])}-"
    lo_c, hi_c = (c_a, c_b) if c_a <= c_b else (c_b, c_a)
    bond_txt = f"{lo_c}~{hi_c}:00001.50"
    lines[32_768] = f"{c_a}#{bond_txt}"
    lines[32_769] = f"{c_b}#{bond_txt}"
    assert sig_fast == _hash_text("\n".join(sorted(lines)))

    with pytest.raises(ValueError, match="distance length"):
        distance_signature_from_arrays(
            np.array([6, 6, 6]),
            np.array([1, 2, 1]),
            np.array([[0, 1], [1, 2]]),
            np.array([1.5]),
        )

    # Single-atom periodic cell self-loop raises RuntimeError on non-raw path.
    cu1 = bulk("Cu", "fcc", a=3.6)
    with pytest.raises(RuntimeError, match="self-loop"):
        _bond_pairs_general(
            cu1.numbers,
            cu1.positions,
            cu1.cell.array,
            cu1.pbc,
            parse_bonds={
                "method": "pymatgen",
                "cfg": {
                    "_target_": "pymatgen.analysis.local_env.MinimumDistanceNN"
                },
            },
        )


def test_substrate_ref_permutation_invariance_and_rotated_cell() -> None:
    # 1.42 A C-C chain: swapping adjacent C atoms 0 and 1 must map [1, 0, 2].
    pos = np.array([[0.0, 0.0, 0.0], [1.42, 0.0, 0.0], [2.4, 1.0, 0.0]])
    clean = Atoms("C3", positions=pos)
    ref = SubstrateReference.from_substrate(clean)
    swapped_pos = pos[[1, 0, 2]]
    mapped = ref.map_indices(np.array([6, 6, 6]), swapped_pos)
    np.testing.assert_array_equal(mapped, [1, 0, 2])

    # local_adsorption_key must be invariant to swapping those two C atoms.
    h_pos = np.array([[0.0, 0.0, 1.1]])
    a1 = Atoms("C3H", positions=np.vstack([pos, h_pos]))
    a2 = Atoms("C3H", positions=np.vstack([swapped_pos, h_pos]))
    assert local_adsorption_key(
        a1, is_adsorbate=[3], reference=ref
    ) == local_adsorption_key(a2, is_adsorbate=[3], reference=ref)

    # Rotated periodic slab (vacuum along Cartesian x): shifted & permuted.
    cell_rot = np.array([[0.0, 0.0, 6.0], [0.0, 6.0, 0.0], [20.0, 0.0, 0.0]])
    pbc_rot = np.array([True, True, False])
    p_rot = np.array(
        [
            [5.0, 0.0, 0.0],
            [5.0, 3.0, 0.0],
            [5.0, 0.0, 3.0],
            [5.0, 3.0, 3.0],
        ]
    )
    sub_rot = Atoms("Pt4", positions=p_rot, cell=cell_rot, pbc=pbc_rot)
    ref_rot = SubstrateReference.from_substrate(sub_rot)
    shifted = sub_rot.copy()
    shifted.positions[:, 2] = (shifted.positions[:, 2] + 3.0) % 6.0
    shifted.positions[:, 0] += 5.0
    perm = np.array([2, 3, 0, 1])
    m_rot = ref_rot.map_indices(shifted.numbers[perm], shifted.positions[perm])
    # After z + 3 mod 6, shifted[perm] aligns 1-to-1 with [0, 1, 2, 3].
    np.testing.assert_array_equal(m_rot, [0, 1, 2, 3])


def test_local_key_far_field_stability_and_distinct_substrates() -> None:
    # Far-field perturbation (beyond 3-hop WL radius under PBC) must not shift
    # local_adsorption_key.
    from graphatoms.geometry.neighbors import displacements_mic

    slab = fcc111("Pt", (8, 8, 3), vacuum=10.0)
    top_idx = int(np.argmax(slab.positions[:, 2]))
    co = Atoms(
        "CO",
        positions=[
            slab.positions[top_idx] + [0.0, 0.0, 1.9],
            slab.positions[top_idx] + [0.0, 0.0, 3.05],
        ],
    )
    ads1 = slab + co
    ads2 = ads1.copy()
    # Displace the bottom-layer atom farthest in MIC distance (> 4 hops away).
    bot = np.flatnonzero(
        slab.positions[:, 2] < float(slab.positions[:, 2].min()) + 0.5
    )
    mic_d = np.linalg.norm(
        displacements_mic(
            slab.positions[bot] - slab.positions[top_idx],
            slab.cell.array,
            slab.pbc,
        ),
        axis=1,
    )
    far = int(bot[int(np.argmax(mic_d))])
    ads2.positions[far, 2] -= 1.0
    k1 = local_adsorption_key(ads1, is_adsorbate=[len(slab), len(slab) + 1])
    k2 = local_adsorption_key(ads2, is_adsorbate=[len(slab), len(slab) + 1])
    assert k1 == k2

    # Distinct substrates C6 vs C3Si3 (both CN=2 at C) must NOT collide.
    ang = np.linspace(0.0, 2.0 * np.pi, 6, endpoint=False)
    r = 1.65
    ring = np.column_stack([r * np.cos(ang), r * np.sin(ang), np.zeros(6)])
    h_pt = np.array([[r, 0.0, 1.1]])
    a_c6 = Atoms(
        numbers=[6, 6, 6, 6, 6, 6, 1], positions=np.vstack([ring, h_pt])
    )
    a_c3si3 = Atoms(
        numbers=[6, 14, 6, 14, 6, 14, 1], positions=np.vstack([ring, h_pt])
    )
    assert local_adsorption_key(
        a_c6,
        is_adsorbate=[6],
        parse_bonds={"method": "raw", "cfg": {"plus_factor": 0.6}},
    ) != local_adsorption_key(
        a_c3si3,
        is_adsorbate=[6],
        parse_bonds={"method": "raw", "cfg": {"plus_factor": 0.6}},
    )


def test_itlee_match_2x2_disconnected_contracts_and_full_cluster() -> None:
    # 1) 2x2 alloy slab under 1e-6 perturbation keeps real surface site.
    slab2 = fcc111("Pt", (2, 2, 4), vacuum=10.0)
    slab2.numbers[12] = 78  # Pt
    slab2.numbers[13] = 46  # Pd
    slab2.numbers[14] = 79  # Au
    slab2.numbers[15] = 77  # Ir
    sys_clean = System.from_ase(slab2)
    pat = Cluster.from_select(
        sys_clean,
        [12, 13, 14],
        method="hop",
        max_moved_threshold=0,
        env_threshold=0,
    )
    pert = slab2.copy()
    pert.positions[13] += 1e-6 * pert.cell.array[0]
    sys_pert = System.from_ase(pert)
    m = sys_pert.get_match_mode(pat, use_itlee=True, tolerance=0.2)
    assert m is not None and isinstance(m, np.ndarray)
    matched_sets = {tuple(sorted(r.tolist())) for r in m}
    assert (12, 13, 14) in matched_sets

    # 2) Disconnected coadsorbates across L/2 boundary must still match.
    a_per = Atoms(
        "CONO",
        positions=[
            [0.0, 0.0, 0.0],
            [1.15, 0.0, 0.0],
            [8.0, 0.0, 0.0],
            [9.15, 0.0, 0.0],
        ],
        cell=[14.0, 14.0, 14.0],
        pbc=True,
    )
    sys_per = System.from_ase(a_per)
    pat_nonper = Cluster.from_ase(
        Atoms("CONO", positions=a_per.positions, pbc=False),
        is_fix=[False, False, False, False],
        coordination=sys_per.CN_MATRIX,
    )
    m_disc = sys_per.get_match_mode(pat_nonper, use_itlee=True, tolerance=0.5)
    assert m_disc is not None

    # 3) Full-coverage Cluster (CN_MATRIX == coordination) must be accepted.
    small = System.from_ase(fcc111("Pt", (2, 2, 2), vacuum=10.0))
    full_cl = Cluster.from_select(small, [0], env_threshold=15.0)
    assert small.get_match_mode(full_cl) is not None

    # 4) tolerance=None + return_metrics=True + must_intersect must return list
    #    (no AssertionError).
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        res_none = sys_clean.get_match_mode(
            pat,
            use_itlee=True,
            tolerance=None,
            return_metrics=True,
            must_intersect=[12],
        )
    assert isinstance(res_none, list) and len(res_none) > 0

    # 5) verify_exact=False: return_metrics=True must not drop exact-CN matches.
    tri_ref = System(
        numbers=np.array([78, 78, 78]),
        positions=np.array(
            [[0.0, 0.0, 0.0], [2.7, 0.0, 0.0], [1.35, 2.34, 0.0]]
        ),
        pair=np.array([[0, 1], [1, 2], [0, 2]]),
    )
    tri_dist = System(
        numbers=np.array([78, 78, 78]),
        positions=np.array([[0.0, 0.0, 0.0], [3.4, 0.0, 0.0], [1.7, 1.5, 0.0]]),
        pair=np.array([[0, 1], [1, 2], [0, 2]]),
    )
    cl_tri = Cluster.from_select(tri_ref, [0, 1, 2], env_threshold=10.0)
    m_no_met = tri_dist.get_match_mode(
        cl_tri,
        use_itlee=True,
        tolerance=0.05,
        verify_exact=False,
        return_metrics=False,
    )
    m_with_met = tri_dist.get_match_mode(
        cl_tri,
        use_itlee=True,
        tolerance=0.05,
        verify_exact=False,
        return_metrics=True,
    )
    assert isinstance(m_no_met, np.ndarray) and isinstance(m_with_met, list)
    assert len(m_no_met) == len(m_with_met)

    # 6) NaN tolerances must raise ValueError.
    with pytest.raises(ValueError, match="tolerance"):
        sys_clean.get_match_mode(pat, use_itlee=True, tolerance=float("nan"))
    with pytest.raises(ValueError, match="other_tolerance"):
        sys_clean.get_match_mode(
            pat, use_itlee=True, tolerance=0.5, other_tolerance=float("nan")
        )


def test_cluster_unwrap_perm_matchmode_itlee_ref_and_subgraph() -> None:
    # Permutation invariance of periodic cluster unwrapping (ITLEE equivalence).
    pos = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.5, 0.0, 0.0],
            [3.0, 0.0, 0.0],
            [6.5, 0.0, 0.0],
            [7.2, 0.0, 0.0],
        ]
    )
    c1 = Cluster.from_ase(
        Atoms("C3H2", positions=pos, cell=[10.0, 10.0, 10.0], pbc=True),
        is_fix=[False] * 5,
        coordination=[1, 2, 1, 1, 1],
    )
    perm = [2, 1, 0, 3, 4]
    c2 = Cluster.from_ase(
        Atoms("C3H2", positions=pos[perm], cell=[10.0, 10.0, 10.0], pbc=True),
        is_fix=[False] * 5,
        coordination=[1, 2, 1, 1, 1],
    )
    assert c1.is_equivalent(c2, method="itlee", tolerance=0.5)

    # matchmode2nmatch on overlapping bridges / 4-ring edges must count exact.
    assert matchmode2nmatch(np.array([[0, 1], [0, 2], [1, 2]])) == 3
    assert matchmode2nmatch(np.array([[0, 2], [0, 3], [1, 2], [1, 3]])) == 4

    # ITLEEReference copies input arrays so external edits do not corrupt cache.
    pts = np.array([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [0.0, 1.5, 0.0]])
    pts_orig = pts.copy()
    iref = ITLEEReference(pts)
    pts[0] = [100.0, 0.0, 0.0]
    assert iref.equiv(pts_orig, delta=0.1) is not None

    with pytest.raises(ValueError, match="lambda_max"):
        delta_from_energy_error(float("nan"), 0.1)
    with pytest.raises(ValueError, match="energy_error"):
        delta_from_energy_error(1.0, float("inf"))

    # subgraph with Python bool list acts as boolean mask, not int indices.
    edges = np.array([[0, 1, 2], [1, 2, 0]], dtype=np.int64)
    sub_e, _, _ = subgraph([True, False, True], edges)  # type: ignore[arg-type]
    np.testing.assert_array_equal(np.asarray(sub_e), np.array([[2], [0]]))

    # map_index avoids silent int8 overflow when mapped index >= 128.
    src_i8 = np.array([0], dtype=np.int8)
    idx_rev = np.arange(199, -1, -1, dtype=np.int64)
    mapped, _ = map_index(src_i8, idx_rev, inclusive=True)  # type: ignore[arg-type]
    assert int(np.asarray(mapped)[0]) == 199

    # BondGraph.get_neighbors treats bool mask properly and rejects bool scalar.
    chain = SysGraph(
        numbers=np.array([6, 6, 6, 6]),
        positions=np.array(
            [[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [3.0, 0.0, 0.0], [4.5, 0.0, 0.0]]
        ),
        pair=np.array([[0, 1], [1, 2], [2, 3]]),
    )
    nbrs = chain.get_neighbors(np.array([False, False, False, True]))
    np.testing.assert_array_equal(nbrs, np.array([2, 3]))
    with pytest.raises(TypeError, match="scalar bool"):
        chain.get_neighbors(True)
