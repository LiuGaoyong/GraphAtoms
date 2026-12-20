"""Optional extras (``hdf5``, ``hydra``, ``nauty``) fail cleanly when absent."""

import subprocess
import sys

import pytest
from ase.build import molecule
from omegaconf import OmegaConf

from graphatoms.system import SysGraph
from graphatoms.system.database import get_db
from graphatoms.utils.parser import hydra_parse


def test_package_imports_without_optional_deps() -> None:
    # Importing the package must not need the optional extras. A fresh
    # interpreter keeps this from disturbing modules other tests hold.
    code = (
        "import sys\n"
        "for m in ('h5py', 'hydra', 'hydra.utils', 'pynauty'):\n"
        "    sys.modules[m] = None\n"
        "import graphatoms\n"
        "import graphatoms.system.database\n"
        "import graphatoms.geometry.bond_list\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_hdf5_without_h5py(monkeypatch, tmp_path) -> None:
    monkeypatch.setitem(sys.modules, "h5py", None)
    with pytest.raises(ImportError, match=r"graphatoms\[hdf5\]"):
        get_db("hdf5", tmp_path / "x.h5")


def test_hydra_parse_without_hydra(monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "hydra.utils", None)
    cfg = OmegaConf.create({"_target_": "builtins.dict"})
    with pytest.raises(ImportError, match=r"graphatoms\[hydra\]"):
        hydra_parse(cfg, dict)


def test_nauty_without_pynauty(monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "pynauty", None)
    g = SysGraph.from_ase(molecule("H2O"))
    assert isinstance(g.get_canonical_key("bliss"), str)
    with pytest.raises(ImportError, match=r"graphatoms\[nauty\]"):
        g.get_canonical_key("nauty")
