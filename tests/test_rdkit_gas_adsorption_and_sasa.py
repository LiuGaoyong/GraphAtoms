"""Tests for RDKit SMILES, ideal-gas thermochemistry, adsorption, and SASA."""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from ase import Atoms
from ase.build import fcc110, fcc111, molecule
from pydantic import ValidationError

from graphatoms import Gas, System
from graphatoms.geometry.adsorption import (
    compute_site_frame,
    generate_adsorption_poses,
)
from graphatoms.geometry.sasa import adsorption_contact_area, local_sasa
from graphatoms.utils import rdutils


@pytest.mark.parametrize(
    "name", ["OH", "CH3", "NO", "NH2", "CH", "C2H5", "C2H3", "HCO"]
)
def test_radical_smiles_roundtrip_preserves_stoichiometry(name: str) -> None:
    g = Gas.from_molecule(name)
    smi = g.smiles
    rt = Gas.new_from_smiles(smi)
    np.testing.assert_array_equal(np.sort(rt.numbers), np.sort(g.numbers))


def test_organometallic_smiles_and_rdkit_adj_and_sdf_order() -> None:
    ptco = Atoms(
        "PtCO", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 1.9], [0.0, 0.0, 3.05]]
    )
    smi = rdutils.get_smiles(
        numbers=ptco.numbers,
        source=np.array([0, 1]),
        target=np.array([1, 2]),
        geometry=ptco.positions,
    )
    assert "H" not in smi

    adj = rdutils.get_adjacency_by_rdkit(
        numbers=np.array([8, 1, 1]),
        source=np.array([0, 0]),
        target=np.array([1, 2]),
        order=None,
        infer_order=False,
    )
    assert adj.nnz == 4

    with pytest.raises(ValueError, match="Invalid bond order"):
        rdutils.get_sdf_str(
            numbers=np.array([8, 1]),
            source=np.array([0]),
            target=np.array([1]),
            order=np.array([0]),
        )


def test_gas_periodic_wrapped_thermo_invariance() -> None:
    h2o = molecule("H2O")
    h2o.set_cell([15.0, 15.0, 15.0])
    h2o.pbc = True
    h2o.center()
    freqs = np.array([1595.0, 3657.0, 3756.0])

    g_center = Gas.from_ase(h2o).update_energetics(
        energy=-14.0, fmax=0.0, frequencies=freqs
    )
    wrapped = h2o.copy()
    wrapped.translate([0.0, 7.3, 0.0])
    wrapped.wrap()
    g_wrap = Gas.from_ase(wrapped).update_energetics(
        energy=-14.0, fmax=0.0, frequencies=freqs
    )
    assert g_center.geometry_type == g_wrap.geometry_type == "nonlinear"
    assert (
        g_center.rotational_symmetry_number
        == g_wrap.rotational_symmetry_number
        == 2
    )
    assert g_center.get_free_energy(temp=300.0) == pytest.approx(
        g_wrap.get_free_energy(temp=300.0), abs=1e-9
    )


def test_gas_ts_rot_trans_noise_and_truhlar_convention() -> None:
    h2co = molecule("H2CO")
    # Clean TS: 1 imaginary mode, 6 exact zeros, 5 real vibrations.
    f_clean = np.array(
        [
            -800.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            1100.0,
            1250.0,
            1500.0,
            1750.0,
            2800.0,
        ]
    )
    # Realistic Hessian with small positive rot/trans noise (+0.3, +1.2, +2.5).
    f_noisy = np.array(
        [
            -800.0,
            -2.0,
            -1.0,
            -0.5,
            0.3,
            1.2,
            2.5,
            1100.0,
            1250.0,
            1500.0,
            1750.0,
            2800.0,
        ]
    )
    g_clean = Gas.from_ase(h2co).update_energetics(
        energy=-20.0, fmax=0.0, frequencies=f_clean
    )
    g_noisy = Gas.from_ase(h2co).update_energetics(
        energy=-20.0, fmax=0.0, frequencies=f_noisy
    )
    assert g_noisy.get_free_energy(temp=300.0) == pytest.approx(
        g_clean.get_free_energy(temp=300.0), abs=1e-9
    )

    # Truhlar floor applies to entropy only, leaving ZPE/enthalpy unclamped.
    g_low = Gas.from_ase(molecule("H2O")).update_energetics(
        energy=-10.0, fmax=0.0, frequencies=np.array([20.0, 1600.0, 3600.0])
    )
    h10 = g_low.get_enthalpy(fqmin=10.0, temp=300.0)
    h100 = g_low.get_enthalpy(fqmin=100.0, temp=300.0)
    s10 = g_low.get_entropy(fqmin=10.0, temp=300.0)
    s100 = g_low.get_entropy(fqmin=100.0, temp=300.0)
    assert h10 == pytest.approx(h100, abs=1e-12)
    assert s10 > s100
    g100 = g_low.get_free_energy(fqmin=100.0, temp=300.0)
    assert g100 == pytest.approx(h100 - 300.0 * s100, abs=1e-12)


def test_gas_long_bent_chain_nonlinear_and_sticking_spin_validation() -> None:
    # H-(C#C)_8-OH: long linear backbone with bent terminal O-H (0.91 A off).
    coords = [[0.0, 0.0, -1.06]]
    nums = [1]
    z = 0.0
    for k in range(16):
        coords.append([0.0, 0.0, z])
        nums.append(6)
        z += 1.20 if k % 2 == 0 else 1.38
    coords.append([0.0, 0.0, z])
    nums.append(8)
    coords.append([0.91, 0.0, z + 0.32])
    nums.append(1)
    g_chain = Gas.from_ase(Atoms(numbers=nums, positions=coords))
    assert g_chain.geometry_type == "nonlinear"

    # sticking=0.0 is allowed consistently with type annotations.
    g0 = Gas.from_molecule("H2O", sticking=0.0)
    assert g0.sticking == 0.0

    # Non-half-integer spin is rejected.
    with pytest.raises(ValidationError, match="half-integer"):
        Gas.from_molecule("H2O", spin=0.3)

    # Catalytic open-shell ground-state spin defaults.
    assert Gas.from_ase(Atoms("O", positions=[[0, 0, 0]])).total_spin == 1.0
    assert Gas.from_ase(Atoms("N", positions=[[0, 0, 0]])).total_spin == 1.5
    assert Gas.from_ase(Atoms("C", positions=[[0, 0, 0]])).total_spin == 1.0
    assert Gas.from_molecule("NH").total_spin == 1.0


def test_adsorption_2x2_site_frame_self_clash_co2_and_multidentate() -> None:
    slab2 = fcc111("Pt", (2, 2, 4), vacuum=10.0)
    sys2 = System.from_ase(slab2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        f0 = compute_site_frame(sys2, [12, 13, 14])
    pert = slab2.copy()
    pert.positions[13] += 1e-6 * pert.cell.array[0]
    sys2_p = System.from_ase(pert)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        fp = compute_site_frame(sys2_p, [12, 13, 14])
    assert abs(fp.core_radius - f0.core_radius) < 1e-3
    assert fp.core_radius == pytest.approx(1.6003, abs=0.02)

    # Periodic self-clash filter rejects overlapping C4H2 images on 2x2 Pt(111).
    c4h2 = Gas.from_ase(
        Atoms(
            "HC4H",
            positions=[
                [0.0, 0.0, 0.0],
                [1.06, 0.0, 0.0],
                [2.26, 0.0, 0.0],
                [3.64, 0.0, 0.0],
                [4.84, 0.0, 0.0],
                [5.90, 0.0, 0.0],
            ],
        )
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        poses = generate_adsorption_poses(
            sys2, [12], c4h2, anchor_mode="com", n_azimuth=6
        )
    from graphatoms.geometry.neighbors import MICKDTree

    for pose in poses:
        tree = MICKDTree(
            pose, cell=sys2.ase_cell.array, pbc=sys2.ase_pbc, cutoff=2.0
        )
        si, sj, sd, sdisp = tree.query_all_images(pose, cutoff=2.0)
        is_img = np.linalg.norm(sdisp - (pose[sj] - pose[si]), axis=1) > 1e-4
        if np.any(is_img):
            assert float(np.min(sd[is_img])) >= 0.465

    # Center-anchored linear CO2 lies flat and sweeps multiple azimuths.
    slab3 = System.from_ase(fcc111("Pt", (3, 3, 4), vacuum=10.0))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        co2_poses = generate_adsorption_poses(
            slab3, [27], Gas.from_molecule("CO2"), anchor_mode=[0], n_azimuth=6
        )
    # CO2 has C2 symmetry (180 deg equivalent), so 6 steps -> 3 distinct poses.
    assert len(co2_poses) == 3

    # Tridentate [1, 2, 3] on NH3 keeps all three H atoms coplanar to normal.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        f3 = compute_site_frame(slab3, [27])
        nh3_poses = generate_adsorption_poses(
            slab3,
            [27],
            Gas.from_molecule("NH3"),
            anchor_mode=[1, 2, 3],
            n_azimuth=1,
        )
    assert len(nh3_poses) == 1
    proj_n = nh3_poses[0] @ f3.normal
    assert float(proj_n[1:].max() - proj_n[1:].min()) < 1e-10
    assert float(proj_n[0]) > float(proj_n[1:].max())


def test_sasa_coincident_atoms_unsorted_radii_relaxation_and_periodic_gas() -> (
    None
):
    # Distinct coincident atoms must not return NaN.
    coinc = Atoms("Pt2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    res = local_sasa(coinc, [0, 1])
    assert np.all(np.isfinite(res))

    # Unsorted adsorbate_indices must match sorted order with custom radii.
    slab = fcc111("Pt", (3, 3, 3), vacuum=10.0)
    coh = Atoms(
        "COH",
        positions=[[0.0, 0.0, 18.0], [0.0, 0.0, 19.2], [0.9, 0.0, 19.5]],
    )
    prod_ord = slab + coh
    r_slab = [1.75] * len(slab)
    radii_ord = [*r_slab, 1.0, 2.5, 1.0]
    area_ord = adsorption_contact_area(
        slab,
        prod_ord,
        coh,
        adsorbate_indices=[len(slab), len(slab) + 1, len(slab) + 2],
        radii=radii_ord,
    )
    # Permute adsorbate as [H, C, O] and pass matching adsorbate_indices.
    prod_perm = slab + coh[[2, 0, 1]]
    radii_perm = [*r_slab, 1.0, 1.0, 2.5]
    area_perm = adsorption_contact_area(
        slab,
        prod_perm,
        coh,
        adsorbate_indices=[len(slab) + 1, len(slab) + 2, len(slab)],
        radii=radii_perm,
    )
    assert area_perm == pytest.approx(area_ord, abs=1e-6)

    # Periodic small-box gas must not produce negative contact area.
    co_per = molecule("CO")
    co_per.set_cell([4.0, 4.0, 4.0])
    co_per.pbc = True
    co_placed = co_per.copy()
    co_placed.translate([0.0, 0.0, float(slab.positions[:, 2].max()) + 2.0])
    prod_co = slab.copy() + Atoms(co_placed.numbers, co_placed.positions)
    area_co = adsorption_contact_area(slab, prod_co, co_per)
    assert area_co > 0.0

    # Far-field substrate relaxation stays exact against full SASA difference.
    r110 = fcc110("Pt", (4, 4, 4), vacuum=10.0)
    p110 = r110.copy()
    p110.positions[0, 2] += 0.5  # relax a far-field substrate atom
    h_ads = Atoms(
        "H", positions=[[0.0, 0.0, float(p110.positions[:, 2].max()) + 1.5]]
    )
    p110 = p110 + h_ads
    exact = 0.5 * (
        float(local_sasa(r110, np.arange(len(r110))).sum())
        + float(local_sasa(h_ads, [0]).sum())
        - float(local_sasa(p110, np.arange(len(p110))).sum())
    )
    fast = adsorption_contact_area(r110, p110, h_ads)
    assert fast == pytest.approx(exact, abs=1e-4)


def test_contact_area_invariant_to_slab_shift_and_permutation() -> None:
    clean = fcc111("Cu", size=(3, 3, 2), vacuum=10.0)
    clean.pbc = (True, True, False)
    o_at = Atoms(
        "O", positions=[clean.positions[-1] + np.array([0.0, 0.0, 1.8])]
    )
    ads_base = clean.copy() + o_at
    ca_base = adsorption_contact_area(clean, ads_base, o_at)

    ads_shift = ads_base.copy()
    ads_shift.positions += np.array([0.4, -0.3, 0.1])
    ads_shift.wrap()
    assert adsorption_contact_area(clean, ads_shift, o_at) == pytest.approx(
        ca_base, abs=1e-6
    )

    perm = np.arange(len(clean))
    perm[:4] = perm[:4][::-1]
    ads_perm = ads_base[[*list(perm), len(clean)]]
    assert adsorption_contact_area(clean, ads_perm, o_at) == pytest.approx(
        ca_base, abs=1e-6
    )
