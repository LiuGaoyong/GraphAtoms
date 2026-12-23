"""Optional extras (``arrayff``, ``hdf5``, ``hydra``, ``nauty``) tests."""

import subprocess
import sys

import pytest
from ase.build import molecule
from omegaconf import OmegaConf

from graphatoms.utils._arrayff import _reset_arrayff_cache
from graphatoms.parallel import parallel_map
from graphatoms.system import SysGraph
from graphatoms.system.database import get_db
from graphatoms.utils.parser import hydra_parse


def test_package_imports_and_runs_without_optional_deps() -> None:
    # Importing and running core MIC/parallel features must not need any
    # optional extras (including arrayff). A fresh interpreter keeps this
    # isolated from modules held by other tests.
    code = (
        "import sys, tempfile\n"
        "for m in ('arrayff', 'arrayff.neighbors', 'arrayff.parallel', "
        "'h5py', 'hydra', 'hydra.utils', 'pynauty'):\n"
        "    sys.modules[m] = None\n"
        "from ase.build import fcc111\n"
        "import graphatoms\n"
        "from graphatoms import Cluster, System, local_adsorption_keys\n"
        "from graphatoms.utils._arrayff import (\n"
        "    active_neighbors_backend, active_parallel_backend\n"
        ")\n"
        "from graphatoms.geometry import (\n"
        "    bond_list, check_atom_is_inner, check_atoms_is_inner\n"
        ")\n"
        "from graphatoms.geometry.neighbors import MICKDTree\n"
        "from graphatoms.system.database import get_db\n"
        "assert active_neighbors_backend() == 'builtin'\n"
        "assert active_parallel_backend() == 'builtin'\n"
        "slab = fcc111('Cu', size=(2, 2, 3), vacuum=8.0)\n"
        "sys_ = System.from_ase(slab, parse_atoms_is_outer_or_not=True)\n"
        "adj = bond_list(slab)\n"
        "sym = (adj + adj.T).tocsr()\n"
        "per = check_atom_is_inner(\n"
        "    0, slab.numbers, slab.positions, sym[[0]], slab.cell\n"
        ")\n"
        "vec = bool(check_atoms_is_inner(\n"
        "    slab.numbers, slab.positions, sym, slab.cell\n"
        ")[0])\n"
        "assert per == vec\n"
        "tree = MICKDTree(\n"
        "    slab.positions, cell=slab.cell.array, pbc=slab.pbc, cutoff=4.0\n"
        ")\n"
        "assert tree.query_points(slab.positions[:2], cutoff=3.5)[0].size > 0\n"
        "keys = local_adsorption_keys(\n"
        "    [slab, slab.copy()], reference=slab,\n"
        "    is_adsorbate=len(slab), workers=2, backend='thread'\n"
        ")\n"
        "assert len(keys) == 2\n"
        "clusters = Cluster.batch_from_select(\n"
        "    sys_, [[0], [1]], method='distance',\n"
        "    env_threshold=4.0, workers=2\n"
        ")\n"
        "assert len(clusters) == 2\n"
        "with tempfile.TemporaryDirectory() as td:\n"
        "    db = get_db(format='folder', path=td)\n"
        "    assert db.add_many([sys_], workers=2) == 1\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_distributed_parallel_without_arrayff(monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "arrayff", None)
    monkeypatch.setitem(sys.modules, "arrayff.parallel", None)
    _reset_arrayff_cache()
    try:
        for backend in ("ray", "dask", "dask-mpi", "mpi"):
            with pytest.raises(ImportError, match=r"graphatoms\[arrayff\]"):
                parallel_map(abs, [-1, 2], workers=2, backend=backend)
    finally:
        _reset_arrayff_cache()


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
