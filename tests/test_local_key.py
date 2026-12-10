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
        if slab.numbers[i] == 8
        and slab.get_distance(ca_idx, i, mic=True) < 2.6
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
