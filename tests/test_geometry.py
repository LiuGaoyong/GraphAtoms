import pytest
from ase.build import bulk, molecule
from ase.cluster import Octahedron
from omegaconf import DictConfig, OmegaConf

from graphatoms.geometry import bond_list, check_atom_is_inner


def test_inner_octahedron() -> None:
    atoms = Octahedron("Cu", 3, 1)
    m = bond_list(atoms)
    m = (m + m.T).tocsr()  # symmetric view: all neighbours of each atom
    result = [
        check_atom_is_inner(
            index=i,
            numbers=atoms.numbers,
            geometry=atoms.positions,
            adjacency_array=m[[i]],
        )
        for i in range(len(atoms))
    ]
    # Only the centre atom of the 13-atom octahedron is buried.
    assert result == [i == 9 for i in range(len(atoms))]


@pytest.mark.parametrize(
    "method, name",
    [
        ("raw", ""),
        ("pymatgen", "JmolNN"),
        ("pymatgen", "MinimumDistanceNN"),
        ("pymatgen", "VoronoiNN"),
        ("pymatgen", "IsayevNN"),
        ("pymatgen", "OpenBabelNN"),
        ("pymatgen", "CovalentBondNN"),
        ("pymatgen", "MinimumOKeeffeNN"),
        ("pymatgen", "MinimumVIRENN"),
        ("pymatgen", "BrunnerNNReciprocal"),
        ("pymatgen", "BrunnerNNRelative"),
        ("pymatgen", "BrunnerNNReal"),
        ("pymatgen", "EconNN"),
    ],
)
def test_bond_list(method: str, name: str) -> None:
    if method == "pymatgen":
        cfg = {"_target_": f"pymatgen.core.local_env.{name:s}"}
    elif method == "raw":
        cfg = {"plus_factor": 0.3, "multiply_factor": 1.0}
    else:
        raise ValueError(method)
    print()
    pbc = bulk("Cu", "fcc", cubic=True)
    mol, pbc0 = molecule("H2O"), bulk("Cu")
    nn = str(cfg.get("_target_", "")).split(".")[-1]
    for atoms in (mol, pbc0, pbc):
        if not atoms.pbc.any():
            is_periodic = False
            if nn in (
                "VoronoiNN",
                "IsayevNN",
                "CrystalNN",
                "MinimumVIRENN",
                "BrunnerNNReal",
                "BrunnerNNRelative",
                "BrunnerNNReciprocal",
            ):
                continue
        else:
            is_periodic = True
            if nn in (
                "CovalentBondNN",
                "OpenBabelNN",
            ):
                continue
        print("====================================================")
        dct = {"method": method, "is_periodic": is_periodic, "cfg": cfg}
        print(OmegaConf.to_yaml(DictConfig(dct)))
        try:
            print(bond_list(atoms, method, DictConfig(cfg)))
        except Exception as e:
            if "openbabel" in str(cfg).lower():
                print(e)
                continue
            else:
                raise e
        print("====================================================")


def test_linear_molecule_centres_are_outer_with_resolution_floor() -> None:
    import numpy as np

    from graphatoms.geometry import atom_exposure_fraction
    from graphatoms.geometry.inner_outer import _LINEAR_EXPOSURE_FLOOR
    from graphatoms.system import System
    from graphatoms.system._tags import _build_symmetric_csr

    assert pytest.approx(1e-3) == _LINEAR_EXPOSURE_FLOOR
    for name in ("CO2", "HCN", "C2H2"):
        sys_mol = System.from_ase(
            molecule(name),
            parse_bonds={"method": "raw"},
            parse_atoms_is_outer_or_not=True,
        )
        assert sys_mol.is_outer is not None
        assert bool(np.all(sys_mol.is_outer))

    co2 = System.from_ase(molecule("CO2"), parse_bonds={"method": "raw"})
    exposure = atom_exposure_fraction(
        numbers=co2.numbers,
        geometry=co2.positions,
        adjacency_csr_symmetric=_build_symmetric_csr(co2.P, co2.natoms),
    )
    centre = int(np.flatnonzero(co2.numbers == 6)[0])
    assert exposure[centre] == pytest.approx(_LINEAR_EXPOSURE_FLOOR)

    # Periodic bulk atoms remain inner.
    cu_bulk = bulk("Cu", "fcc", a=3.6, cubic=True).repeat((2, 2, 2))
    sys_bulk = System.from_ase(
        cu_bulk,
        parse_bonds={"method": "raw"},
        parse_atoms_is_outer_or_not=True,
    )
    assert sys_bulk.is_outer is not None
    assert not bool(np.any(sys_bulk.is_outer))
