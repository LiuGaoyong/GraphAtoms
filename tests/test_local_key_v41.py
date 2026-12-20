"""Tests for v4.1.0 local_key performance, motifs, H-bonds, and rigid BLISS."""

from __future__ import annotations

import numpy as np
from ase import Atoms
from ase.build import fcc111, molecule

from graphatoms.geometry.bond_list import bond_list
from graphatoms.system import (
    LocalAdsorptionMotif,
    SubstrateReference,
    System,
    local_adsorption_key,
    local_adsorption_keys,
    rigid_substrate_bliss_key,
)


def _make_ch3oh_on_cu(z_offset: float = 2.0) -> tuple[Atoms, Atoms]:
    slab = fcc111("Cu", size=(4, 4, 4), vacuum=10.0)
    top_atom = slab.positions[np.argmax(slab.positions[:, 2])]
    mol = molecule("CH3OH")
    # Put O near the top Cu atom.
    o_idx = int(np.flatnonzero(mol.numbers == 8)[0])
    mol.positions -= mol.positions[o_idx]
    mol.positions += np.array(
        [top_atom[0], top_atom[1], top_atom[2] + z_offset]
    )
    return slab, slab + mol


def test_local_adsorption_key_fast_path_matches_sysgraph() -> None:
    """Fast no-substrate-bond path matches prebuilt SysGraph path."""
    slab, comp = _make_ch3oh_on_cu(z_offset=2.0)
    n_sub = len(slab)
    ref = SubstrateReference.from_substrate(slab)

    sys_comp = System.from_ase(comp, parse_bonds={"method": "raw"})
    k_fast = local_adsorption_key(comp, is_adsorbate=n_sub, reference=ref)
    k_sys = local_adsorption_key(sys_comp, is_adsorbate=n_sub, reference=ref)
    assert k_fast == k_sys

    # Also test integer index list & boolean mask inputs for is_adsorbate.
    ads_indices = list(range(n_sub, len(comp)))
    ads_mask = np.zeros(len(comp), dtype=bool)
    ads_mask[n_sub:] = True
    assert (
        local_adsorption_key(comp, is_adsorbate=ads_indices, reference=ref)
        == k_fast
    )
    assert (
        local_adsorption_key(comp, is_adsorbate=ads_mask, reference=ref)
        == k_fast
    )


def test_local_adsorption_motif_details_and_dissociation() -> None:
    """GA-F3: `return_details=True` returns LocalAdsorptionMotif metadata."""
    slab, comp = _make_ch3oh_on_cu(z_offset=1.95)
    n_sub = len(slab)
    ref = SubstrateReference.from_substrate(slab)

    motif = local_adsorption_key(
        comp, is_adsorbate=n_sub, reference=ref, return_details=True
    )
    assert isinstance(motif, LocalAdsorptionMotif)
    assert len(motif.key) == 32
    assert len(motif.binding_ads) >= 1
    assert len(motif.binding_sub) >= 1
    assert motif.n_ads_components == 1
    assert motif.is_desorbed is False

    # Move adsorbate far into vacuum -> desorbed.
    far = comp.copy()
    far.positions[n_sub:, 2] += 5.0
    m_far = local_adsorption_key(
        far, is_adsorbate=n_sub, reference=ref, return_details=True
    )
    assert m_far.is_desorbed is True
    assert m_far.binding_sub == ()
    assert m_far.n_ads_components == 1

    # Dissociate one H atom away from CH3OH -> 2 adsorbate components.
    diss = comp.copy()
    h_ads = next(i for i in range(n_sub, len(diss)) if diss.numbers[i] == 1)
    diss.positions[h_ads, 0] += 3.5
    m_diss = local_adsorption_key(
        diss, is_adsorbate=n_sub, reference=ref, return_details=True
    )
    assert m_diss.n_ads_components == 2


def test_hbond_min_angle_filter() -> None:
    """GA-F4: `hbond_min_angle` filters bent angles while keeping linear."""
    # Water donor (O0-H1) with acceptor O2 (substrate).
    # Linear: O0(0,0,0) - H1(1,0,0) ... O2(2.8,0,0) -> angle 180 deg.
    linear = Atoms(
        numbers=[8, 8, 1],
        positions=[[2.8, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
    )
    # Bent: O0(0,0,0) - H1(1,0,0) ... O2(1.0, 1.8, 0.0) -> angle 90 deg.
    bent = Atoms(
        numbers=[8, 8, 1],
        positions=[[1.0, 1.8, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
    )
    m_lin = local_adsorption_key(
        linear,
        is_adsorbate=1,
        include_hbonds=True,
        hbond_min_angle=120.0,
        return_details=True,
    )
    m_bent_no_ang = local_adsorption_key(
        bent,
        is_adsorbate=1,
        include_hbonds=True,
        hbond_min_angle=None,
        return_details=True,
    )
    m_bent_ang = local_adsorption_key(
        bent,
        is_adsorbate=1,
        include_hbonds=True,
        hbond_min_angle=120.0,
        return_details=True,
    )
    assert len(m_lin.hbond_pairs) == 1
    assert len(m_bent_no_ang.hbond_pairs) == 1
    assert len(m_bent_ang.hbond_pairs) == 0


def test_pair_overrides_in_bond_list_and_local_key() -> None:
    """GA-F4: `pair_overrides` overrides element-pair covalent cutoffs."""
    # Cu-O at 2.6 A: normally not bonded (r_Cu=1.32, r_O=0.66 -> 2.28 A).
    atoms = Atoms(numbers=[29, 8], positions=[[0.0, 0.0, 0.0], [2.6, 0.0, 0.0]])
    m_default = bond_list(atoms, method="raw")
    m_override = bond_list(
        atoms,
        method="raw",
        cfg={"pair_overrides": {(29, 8): 2.8}},  # type: ignore[arg-type]
    )
    assert m_default.nnz == 0
    assert m_override.nnz == 1

    motif_no = local_adsorption_key(atoms, is_adsorbate=1, return_details=True)
    motif_yes = local_adsorption_key(
        atoms,
        is_adsorbate=1,
        pair_overrides={(8, 29): 2.8},
        return_details=True,
    )
    assert motif_no.is_desorbed is True
    assert motif_yes.is_desorbed is False
    assert motif_yes.binding_sub == (0,)


def test_local_adsorption_keys_batch_and_wl_method() -> None:
    """GA-P2: batch `local_adsorption_keys` supports `wl` and details."""
    slab, comp = _make_ch3oh_on_cu(z_offset=1.95)
    ref = SubstrateReference.from_substrate(slab)
    frames = [comp.copy() for _ in range(5)]
    keys_bliss = local_adsorption_keys(
        frames, is_adsorbate=len(slab), reference=ref, method="bliss"
    )
    keys_wl = local_adsorption_keys(
        frames, is_adsorbate=len(slab), reference=ref, method="wl"
    )
    motifs = local_adsorption_keys(
        frames,
        is_adsorbate=len(slab),
        reference=ref,
        return_details=True,
    )
    assert len(set(keys_bliss)) == 1
    assert len(set(keys_wl)) == 1
    assert all(isinstance(m, LocalAdsorptionMotif) for m in motifs)
    assert motifs[0].key == keys_bliss[0]


def test_rigid_substrate_bliss_key_and_parse_bond_distance() -> None:
    """GA-P3 & GA-P4: byte-identical BLISS key with rigid substrate."""
    slab, comp = _make_ch3oh_on_cu(z_offset=1.95)
    n_sub = len(slab)
    ref = SubstrateReference.from_substrate(slab)

    sys_with_dist = System.from_ase(
        comp, parse_bonds={"method": "raw"}, parse_bond_distance=True
    )
    assert sys_with_dist.distance is not None
    expected_dist = sys_with_dist.get_bond_distance_from_positions()
    np.testing.assert_allclose(sys_with_dist.distance, expected_dist, atol=1e-5)

    for digits in (None, 1, 2):
        k_expected = sys_with_dist.get_canonical_key(
            "bliss", distance_digits=digits
        )
        k_fast = rigid_substrate_bliss_key(
            comp,
            reference=ref,
            is_adsorbate=n_sub,
            distance_digits=digits,
            method="bliss",
        )
        assert k_fast == k_expected
