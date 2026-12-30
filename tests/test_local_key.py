"""Tests for local_adsorption_key, SubstrateReference, and marked_core_key."""

from __future__ import annotations

import numpy as np
from ase import Atoms
from ase.build import bulk, fcc211
from ase.cluster import Octahedron

from graphatoms import (
    SubstrateReference,
    System,
    local_adsorption_key,
    marked_core_key,
)


def _cao_slab() -> Atoms:
    unit = bulk("CaO", "rocksalt", a=4.84, cubic=True)
    slab = unit.repeat((2, 2, 1))
    slab.cell[2, 2] = 20.0
    slab.pbc = (True, True, False)
    slab.positions[:, 2] += 5.0
    return slab


def test_local_key_renumbering_and_shift_invariance() -> None:
    slab = fcc211("Cu", size=(3, 2, 3), a=3.63, vacuum=8.0)
    n_sub = len(slab)
    ref = SubstrateReference.from_substrate(slab)

    comp = slab.copy()
    step_atom = int(np.argmax(comp.positions[:, 2]))
    pos = comp.positions[step_atom]
    co = Atoms(
        "CO",
        positions=[
            pos + np.array([0.0, 0.0, 1.85]),
            pos + np.array([0.0, 0.0, 3.00]),
        ],
    )
    comp += co
    comp.info["n_substrate"] = n_sub

    k_base = local_adsorption_key(comp, reference=ref)
    assert len(k_base) == 32

    rng = np.random.default_rng(20261209)
    p_sub = rng.permutation(n_sub)
    p_ads = n_sub + rng.permutation(2)
    shuffled = comp[np.concatenate([p_sub, p_ads])]
    shuffled.positions[:, 2] += 6.0
    shuffled.info["n_substrate"] = n_sub

    assert local_adsorption_key(shuffled, reference=ref) == k_base
    assert local_adsorption_key(comp, reference=None) == local_adsorption_key(
        shuffled, reference=None
    )


def test_local_key_immune_to_substrate_bond_cutoff_jitter() -> None:
    slab = _cao_slab()
    n_sub = len(slab)
    ref = SubstrateReference.from_substrate(slab)

    ca_idx = int(np.flatnonzero(slab.numbers == 20)[0])
    o_nbrs = [
        i
        for i in range(n_sub)
        if slab.numbers[i] == 8 and slab.get_distance(ca_idx, i, mic=True) < 2.6
    ]
    assert o_nbrs
    o_idx = o_nbrs[0]

    ca_pos = slab.positions[ca_idx].copy()
    ads = Atoms(
        "OH",
        positions=[
            ca_pos + np.array([0.0, 0.0, 2.25]),
            ca_pos + np.array([0.0, 0.7, 2.95]),
        ],
    )

    a1 = slab.copy()
    vec = a1.get_distance(ca_idx, o_idx, mic=True, vector=True)
    u = vec / np.linalg.norm(vec)
    a1.positions[o_idx] = a1.positions[ca_idx] + 2.718 * u
    s1 = a1 + ads
    s1.info["n_substrate"] = n_sub

    a2 = slab.copy()
    a2.positions[o_idx] = a2.positions[ca_idx] + 2.723 * u
    s2 = a2 + ads
    s2.info["n_substrate"] = n_sub

    k_full_1 = System.from_ase(
        Atoms(s1.numbers, s1.positions, cell=s1.cell, pbc=s1.pbc)
    ).get_canonical_key("bliss")
    k_full_2 = System.from_ase(
        Atoms(s2.numbers, s2.positions, cell=s2.cell, pbc=s2.pbc)
    ).get_canonical_key("bliss")
    assert k_full_1 != k_full_2

    assert local_adsorption_key(s1, reference=ref) == local_adsorption_key(
        s2, reference=ref
    )


def test_local_key_distinguishes_step_vs_terrace_and_hbonds() -> None:
    cluster = Octahedron("Cu", length=7)
    center = cluster.positions.mean(axis=0)
    n_sub = len(cluster)
    ref = SubstrateReference.from_substrate(cluster)

    vertex_cu = int(np.flatnonzero(ref.cn0 == ref.cn0.min())[0])
    cn9_atoms = np.flatnonzero(ref.cn0 == 9)
    cn9_wls = ref.wl_rank[cn9_atoms]
    uniq_wl = np.unique(cn9_wls)
    assert len(uniq_wl) >= 2
    facet_a = int(cn9_atoms[np.flatnonzero(cn9_wls == uniq_wl[0])[0]])
    facet_b = int(cn9_atoms[np.flatnonzero(cn9_wls == uniq_wl[1])[0]])

    def _atop_o(idx: int) -> Atoms:
        pos = cluster.positions[idx]
        outward = pos - center
        outward /= np.linalg.norm(outward)
        comp = cluster.copy() + Atoms("O", positions=[pos + 1.95 * outward])
        comp.info["n_substrate"] = n_sub
        return comp

    s_vert = _atop_o(vertex_cu)
    s_fac_a = _atop_o(facet_a)
    s_fac_b = _atop_o(facet_b)

    # Element-only collapses all 1-fold atop Cu-O motifs
    assert local_adsorption_key(
        s_vert, reference=ref, substrate_color="element"
    ) == local_adsorption_key(s_fac_a, reference=ref, substrate_color="element")
    # CN separates CN=6 vs CN=9, but collapses distinct CN=9 facet sites
    assert local_adsorption_key(
        s_vert, reference=ref, substrate_color="cn"
    ) != local_adsorption_key(s_fac_a, reference=ref, substrate_color="cn")
    assert local_adsorption_key(
        s_fac_a, reference=ref, substrate_color="cn"
    ) == local_adsorption_key(s_fac_b, reference=ref, substrate_color="cn")
    # 3-hop WL separates both CN=6 vs CN=9 and distinct CN=9 facet environments
    assert local_adsorption_key(
        s_fac_a, reference=ref, substrate_color="wl"
    ) != local_adsorption_key(s_fac_b, reference=ref, substrate_color="wl")

    # Dissociated formate with vs without interfacial O...H hydrogen bond
    base = _cao_slab()
    nb = len(base)
    ref_cao = SubstrateReference.from_substrate(base)
    o_indices = np.flatnonzero(base.numbers == 8)
    o_surf = int(o_indices[np.argmax(base.positions[o_indices, 2])])
    h_pos = base.positions[o_surf] + np.array([0.0, 0.0, 0.99])

    o2_hb = h_pos + np.array([0.0, 0.0, 1.62])
    c_hb = o2_hb + np.array([0.0, 0.0, 1.25])
    o1_hb = c_hb + np.array([1.05, 0.0, 0.65])
    hc_hb = c_hb + np.array([-0.95, 0.0, 0.55])
    s_hb = base.copy() + Atoms(
        "COOHH", positions=[c_hb, o1_hb, o2_hb, h_pos, hc_hb]
    )
    s_hb.info["n_substrate"] = nb

    shift = np.array([0.0, 0.0, 0.95])
    s_nohb = base.copy() + Atoms(
        "COOHH",
        positions=[
            c_hb + shift,
            o1_hb + shift,
            o2_hb + shift,
            h_pos,
            hc_hb + shift,
        ],
    )
    s_nohb.info["n_substrate"] = nb

    assert local_adsorption_key(
        s_hb, reference=ref_cao, include_hbonds=False
    ) == local_adsorption_key(s_nohb, reference=ref_cao, include_hbonds=False)
    assert local_adsorption_key(
        s_hb, reference=ref_cao, include_hbonds=True
    ) != local_adsorption_key(s_nohb, reference=ref_cao, include_hbonds=True)


def test_sysgraph_method_and_marked_core_orbits() -> None:
    cu231 = Octahedron("Cu", length=7)
    sys_cu = System.from_ase(cu231, parse_atoms_is_outer_or_not=True)
    bliss_cores = sys_cu.get_site_core(max_ncore=3, reduce_method="bliss")
    assert len(bliss_cores) == 28
    unique_orbits = {
        marked_core_key(cu231, np.flatnonzero(c)) for c in bliss_cores
    }
    assert len(unique_orbits) == 28

    o_pos = cu231.positions[0] + np.array([-1.8, 0.0, 0.0])
    comp = cu231.copy() + Atoms("O", positions=[o_pos])
    is_ads = np.zeros(len(comp), dtype=bool)
    is_ads[-1] = True
    sg = System.from_ase(comp, is_adsorbate=is_ads)
    assert sg.get_local_canonical_key(reference=cu231) == local_adsorption_key(
        comp, is_adsorbate=len(cu231), reference=cu231
    )


def test_torus_median_shift_handles_wrapped_translation_and_outliers() -> None:
    import time

    from ase.build import fcc111

    from graphatoms.system.local_key import (
        SubstrateReference,
        detect_substrate_reconstruction,
    )

    slab = fcc111("Pt", size=(4, 4, 3), vacuum=10.0)
    ref = SubstrateReference.from_substrate(slab)

    # A global translation across the PBC boundary hits the fast path and
    # reports zero reconstruction displacement.
    shifted = slab.copy()
    shifted.positions += np.array([4.3, 3.1, 0.0])
    shifted.wrap()
    t0 = time.perf_counter()
    mapped, _, _ = ref._map_indices_with_disp(
        shifted.numbers, shifted.positions
    )
    elapsed = time.perf_counter() - t0
    assert np.array_equal(mapped, np.arange(len(slab)))
    assert elapsed < 0.05
    rep = detect_substrate_reconstruction(shifted, ref)
    assert not rep.reconstructed
    assert rep.max_displacement < 1e-9

    # A single large outlier must not bias the shift for the other atoms.
    slab_dop = slab.copy()
    slab_dop.numbers[0] = 79
    ref_dop = SubstrateReference.from_substrate(slab_dop)
    perturbed = slab_dop.copy()
    perturbed.positions += np.array([4.3, 3.1, 0.0])
    perturbed.positions[0] += np.array([5.54, 0.0, -2.5])
    perturbed.wrap()
    rep_p = detect_substrate_reconstruction(
        perturbed, ref_dop, disp_threshold=0.5
    )
    assert rep_p.reconstructed
    assert rep_p.displaced_atoms == (0,)


def _hbond_only_water_on_oxide() -> Atoms:
    sub_ox = Atoms(
        "PtOPt",
        positions=[[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [4.0, 0.0, 0.0]],
        cell=[12.0, 12.0, 12.0],
        pbc=[True, True, False],
    )
    h2o = Atoms(
        "OH2",
        positions=[[2.0, 0.0, 2.75], [2.0, 0.0, 1.78], [2.8, 0.0, 3.15]],
    )
    return sub_ox + h2o


def test_hbond_acceptor_topology_seeding_is_opt_in() -> None:
    from graphatoms.system.local_key import local_adsorption_key

    comb = _hbond_only_water_on_oxide()
    m_none = local_adsorption_key(
        comb,
        is_adsorbate=3,
        substrate_topology="none",
        include_hbonds=True,
        return_details=True,
    )
    assert len(m_none.hbond_pairs) >= 1
    assert len(m_none.binding_sub) == 0
    assert not m_none.is_desorbed

    # Default: H-bond acceptors do not seed the topology (legacy bytes).
    from typing import Literal

    cases: tuple[tuple[Literal["cn", "wl"], str], ...] = (
        ("cn", "0f8bdcc49aad14ebf6ad477dbef7b260"),
        ("wl", "60bcb3197f40b8ec55dfeb27f811f21d"),
    )
    for color, legacy in cases:
        k_default = local_adsorption_key(
            comb,
            is_adsorbate=3,
            substrate_topology="shell",
            substrate_color=color,
            include_hbonds=True,
        )
        assert k_default == legacy

    # Opt-in: the shell expands around the H-bond acceptor.
    m_shell = local_adsorption_key(
        comb,
        is_adsorbate=3,
        substrate_topology="shell",
        topology_include_hbond_acceptors=True,
        include_hbonds=True,
        return_details=True,
    )
    assert m_none.key != m_shell.key


def test_substrate_topology_keys_match_legacy_bytes() -> None:
    from ase.build import add_adsorbate, fcc111, molecule

    from graphatoms.system.local_key import local_adsorption_key

    pt_co = fcc111("Pt", size=(3, 3, 3), vacuum=10.0)
    add_adsorbate(pt_co, molecule("CO"), 1.9, "fcc")
    pt_oh_o = fcc111("Pt", size=(3, 3, 3), vacuum=10.0)
    add_adsorbate(
        pt_oh_o, Atoms("OH", positions=[[0, 0, 0], [0, 0, 0.97]]), 2.0, "ontop"
    )
    add_adsorbate(pt_oh_o, Atoms("O", positions=[[0, 0, 0]]), 1.2, "fcc")
    for atoms, nads, legacy in (
        (pt_co, 2, "e67bd9ab3f898f1043087b363e05cfda"),
        (pt_oh_o, 3, "5e40a73062fb32c99c14e393474b53a8"),
    ):
        key = local_adsorption_key(
            atoms,
            is_adsorbate=nads,
            substrate_topology="shell",
            substrate_color="wl",
            include_hbonds=True,
        )
        assert key == legacy


def test_local_key_respects_prebuilt_substrate_bonds() -> None:
    from graphatoms.system import SysGraph
    from graphatoms.system.local_key import local_adsorption_key

    sg = SysGraph.from_ase(
        _hbond_only_water_on_oxide(), parse_bonds={"method": "raw"}
    )
    sg_no_sub_bond = sg.model_copy(
        update={"pair": sg.P[(sg.P[:, 0] >= 3) | (sg.P[:, 1] >= 3)]}
    )
    k_orig = local_adsorption_key(
        sg, is_adsorbate=3, substrate_color="cn", include_hbonds=True
    )
    k_custom = local_adsorption_key(
        sg_no_sub_bond,
        is_adsorbate=3,
        substrate_color="cn",
        include_hbonds=True,
    )
    assert k_orig != k_custom
