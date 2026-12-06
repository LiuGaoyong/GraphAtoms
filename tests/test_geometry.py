import pytest
from ase.build import bulk, molecule
from ase.cluster import Octahedron
from omegaconf import DictConfig, OmegaConf

from graphatoms.geometry import bond_list, check_atom_is_inner


def test_inner_octahedron() -> None:  # noqa: D103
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
def test_bond_list(method: str, name: str) -> None:  # noqa: D103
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
