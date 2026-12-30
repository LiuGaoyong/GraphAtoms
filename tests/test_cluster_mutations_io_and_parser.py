"""Tests for Cluster selection, graph mutations, IO round-trips, and parser."""

from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms
from ase.build import fcc111, molecule
from ase.calculators.singlepoint import SinglePointCalculator
from ase.constraints import FixAtoms

from graphatoms import Cluster, Gas, SysGraph, System
from graphatoms.system.atoms import Structure
from graphatoms.utils.parser import hydra_parse


def test_cluster_select_unsorted_movefixtag_and_isolated_wrap_bonds() -> None:
    sys_slab = System.from_ase(
        fcc111("Pt", (3, 3, 3), vacuum=10.0),
        parse_bonds={"method": "raw"},
        parse_bond_distance=True,
    )
    # Unsorted sub_idxs with Python list movefixtag must align tags accurately.
    cl = Cluster.select(
        sys_slab,
        sub_idxs=np.array([5, 2, 0]),
        movefixtag=[0, 1, -1],  # type: ignore[arg-type]
    )
    # Sorted indices [0, 2, 5]: atom 5 -> core (idx 2), atom 0 -> fix (idx 0).
    assert cl.is_core is not None and cl.is_fix is not None
    np.testing.assert_array_equal(cl.is_core, [False, False, True])
    np.testing.assert_array_equal(cl.is_fix, [True, False, False])

    # as_isolated_cluster=True must strip periodic wrap-around super-long bonds.
    iso = Cluster.from_select(sys_slab, [0], as_isolated_cluster=True)
    assert not iso.is_periodic
    if iso.pair is not None and iso.P.size:
        euclid = np.linalg.norm(
            iso.positions[iso.P[:, 0]] - iso.positions[iso.P[:, 1]], axis=1
        )
        assert float(euclid.max()) < 3.5
        if iso.distance is not None:
            np.testing.assert_allclose(euclid, iso.distance, atol=1e-4)


def test_mutations_cn_is_outer_adsorption_zero_fix_and_gas_reset() -> None:
    slab = System.from_ase(
        fcc111("Pt", (4, 4, 3), vacuum=10.0),
        parse_atoms_is_outer_or_not=True,
    )
    # 1) _remove_atoms must decrement CN by exact broken bond count, keeping
    #    external parent CN on boundary unfixed atoms and updating fixed atoms.
    cl = Cluster.from_select(
        slab, [47], method="hop", max_moved_threshold=1, env_threshold=1
    )
    assert cl.coordination is not None
    orig_cn = cl.coordination.copy()
    adj_to_0 = set(cl.get_neighbors(0, exclude_i=True).tolist())
    cl_rem = cl.remove_atoms([0])
    assert cl_rem.coordination is not None
    for old_i in range(1, len(cl)):
        expected_cn = int(orig_cn[old_i]) - (1 if old_i in adj_to_0 else 0)
        assert int(cl_rem.coordination[old_i - 1]) == expected_cn

    # 2) _update_geometry must refresh is_outer when layers pull apart.
    stretched = slab.positions.copy()
    stretched[:, 2] *= 5.0
    u_slab = slab.update_geometry(stretched)
    assert u_slab.is_outer is not None
    assert int(np.sum(~u_slab.is_outer)) == 0

    # 3) _update_adsorption(..., parse_bonds=None) must preserve existing bonds.
    co = molecule("CO")
    co.translate([0.0, 0.0, float(slab.positions[:, 2].max()) + 2.0])
    u_ads = slab.update_adsorption(co, parse_bonds=None)
    assert u_ads.nbonds == slab.nbonds
    assert u_ads.is_outer is not None and int(np.sum(~u_ads.is_outer)) == int(
        np.sum(~slab.is_outer)  # type: ignore[operator]
    )

    # 4) Zero-fixed Cluster (nfix == 0) must support all update operations.
    cl_nofix = Cluster.from_select(
        slab, [47], max_moved_threshold=4.0, env_threshold=4.0
    )
    assert cl_nofix.nfix == 0
    cl_nofix.update_geometry(cl_nofix.positions + 0.01)
    cl_nofix.update_local_geometry(cl_nofix.positions + 0.01, [0])
    cl_nofix.update_adsorption(co)

    # 5) Gas add/remove atoms must clear stale symmetry_number and spin.
    o2 = Gas.from_molecule("O2", symmetry_number=2, spin=1.0)
    ho2 = o2.update_adsorption(Atoms("H", positions=[[0.0, 0.0, 2.0]]))
    assert ho2.symmetry_number is None and ho2.spin is None
    o_atom = o2.remove_atoms([0])
    assert o_atom.symmetry_number is None and o_atom.spin is None


def test_io_roundtrips_cluster_ase_parse_bonds_igraph_and_dict() -> None:
    slab = System.from_ase(fcc111("Pt", (3, 3, 3), vacuum=10.0))
    # 1) nfix == 0 Cluster round-trips through ASE.
    cl0 = Cluster.from_select(
        slab, [26], max_moved_threshold=4.0, env_threshold=4.0
    )
    assert cl0.nfix == 0
    rt_cl0 = Cluster.from_ase(cl0.to_ase())
    assert rt_cl0.nfix == 0 and len(rt_cl0) == len(cl0)

    # 2) Moving atoms after to_ase() and passing explicit parse_bonds recomputes
    #    bonds instead of reusing stale atoms.info['pair'].
    h2 = System.from_ase(molecule("H2"))
    assert h2.nbonds == 1
    a_h2 = h2.to_ase()
    a_h2.positions[1, 2] += 10.0
    h2_far = System.from_ase(a_h2, parse_bonds={"method": "raw"})
    assert h2_far.nbonds == 0

    # 3) Gas round-trips through igraph; single-atom pair=None round-trips eq.
    g = Gas.from_molecule("O2", sticking=0.5, symmetry_number=2, spin=1.0)
    g_rt = Gas.from_igraph(g.to_igraph())
    assert g_rt.sticking == 0.5
    assert g_rt.symmetry_number == 2
    assert g_rt.spin == 1.0

    he = SysGraph(numbers=np.array([2]), positions=np.array([[0.0, 0.0, 0.0]]))
    he_rt = SysGraph.from_igraph(he.to_igraph())
    assert he_rt.pair is None and he == he_rt

    # 4) Scalar pbc=True in from_dict fast path and slow path pair preservation.
    s_scalar = System.from_dict(
        {
            "numbers": np.array([1, 1]),
            "positions": np.array([[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]]),
            "cell": np.eye(3) * 10.0,
            "pbc": True,
        },
        parse_bonds={"method": "raw"},
    )
    assert s_scalar.nbonds == 1

    s_kw = System.from_dict(
        {
            "numbers": np.array([1, 1]),
            "positions": np.array([[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]]),
        },
        parse_bonds={
            "method": "pymatgen",
            "cfg": {"_target_": "pymatgen.analysis.local_env.JmolNN"},
        },
        pair=None,
    )
    assert s_kw.nbonds == 1


def test_energetics_nan_fixatoms_fmax_smarts_frozen_cache_and_parser() -> None:
    # 1) NaN frequencies / energy rejected by check_ts & check_minima.
    s_nan_ts = Structure(
        numbers=np.array([6, 6]),
        positions=np.array([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0]]),
        energy=-1.0,
        fmax=0.01,
        frequencies=np.array([-100.0, 50.0, np.nan]),
    )
    assert not s_nan_ts.check_ts()
    s_nan_e = Structure(
        numbers=np.array([6]),
        positions=np.array([[0.0, 0.0, 0.0]]),
        energy=float("nan"),
        fmax=0.0,
    )
    assert not s_nan_e.check_minima()

    # 2) Structure._ase2dct zeroes forces on FixAtoms when computing fmax.
    atoms_fix = Atoms("Pt2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 2.7]])
    atoms_fix.set_constraint(FixAtoms(indices=[0]))
    atoms_fix.calc = SinglePointCalculator(
        atoms_fix,
        energy=-5.0,
        forces=np.array([[10.0, 0.0, 0.0], [0.01, 0.0, 0.0]]),
    )
    st_fix = Structure.from_ase(atoms_fix)
    assert st_fix.fmax == pytest.approx(0.01, abs=1e-9)

    # 3) SysGraph.smarts is permutation-invariant for equal-size fragments.
    co_n2 = Atoms(
        "CON2",
        positions=[
            [0.0, 0.0, 0.0],
            [1.15, 0.0, 0.0],
            [6.0, 0.0, 0.0],
            [7.1, 0.0, 0.0],
        ],
    )
    n2_co = co_n2[[2, 3, 0, 1]]
    g1 = SysGraph.from_ase(co_n2, is_adsorbate=[True] * 4)
    g2 = SysGraph.from_ase(n2_co, is_adsorbate=[True] * 4)
    assert g1.smarts == g2.smarts

    # 4) Frozen cached_property views are read-only & get_igraph is isolated.
    g_ro = System.from_ase(
        fcc111("Pt", (2, 2, 3), vacuum=10.0), parse_atoms_is_outer_or_not=True
    )
    for arr in (
        g_ro.ase_pbc,
        g_ro.FQ,
        g_ro.CN_MATRIX,
        g_ro.node_colors,
        g_ro.idx_outer,
        g_ro._itlee_positions,
    ):
        assert not arr.flags.writeable
    ig_copy = g_ro.get_igraph()
    orig_ec = ig_copy.ecount()
    ig_copy.delete_edges(None)
    assert g_ro.get_igraph().ecount() == orig_ec

    # 5) hydra_parse rejects disallowed execution targets (top & nested),
    #    while allowing legitimate scientific factory callables/classmethods.
    with pytest.raises(TypeError, match="disallowed"):
        hydra_parse({"_target_": "builtins.eval", "source": "1+1"}, object)
    with pytest.raises(TypeError, match="disallowed"):
        hydra_parse(
            {
                "_target_": "builtins.dict",
                "x": {"_target_": "os.system", "command": "echo nope"},
            },
            dict,
        )
    with pytest.raises(TypeError, match="disallowed"):
        hydra_parse(
            {"_target_": "subprocess.Popen", "args": ["echo", "nope"]},
            object,
        )
    parsed_sys = hydra_parse(
        {
            "_target_": "graphatoms.system.System.from_ase",
            "atoms": {"_target_": "ase.build.molecule", "name": "H2"},
        },
        System,
    )
    assert isinstance(parsed_sys, System) and parsed_sys.natoms == 2
    parsed_atoms = hydra_parse(
        {"_target_": "ase.build.molecule", "name": "H2O"},
        Atoms,
    )
    assert isinstance(parsed_atoms, Atoms) and len(parsed_atoms) == 3


def test_zero_bond_system_marks_all_atoms_outer() -> None:
    lone = System.from_ase(
        Atoms("Ar", positions=[[0.0, 0.0, 0.0]]),
        parse_atoms_is_outer_or_not=True,
    )
    assert lone.pair is None
    assert lone.is_outer is not None and bool(np.all(lone.is_outer))


def test_cluster_updates_preserve_external_coordination() -> None:
    slab111 = System.from_ase(fcc111("Pt", size=(3, 3, 3), vacuum=10.0))
    cl = Cluster.from_select(
        slab111, [len(slab111) - 1], max_moved_threshold=3.5, env_threshold=4.5
    )
    assert cl.coordination is not None
    cl_upd = cl.update_geometry(cl.positions + 1e-4)
    assert cl_upd.coordination is not None
    assert np.array_equal(cl_upd.coordination, cl.coordination)
    co = molecule("CO")
    co.translate(cl.positions[0] + np.array([0.0, 0.0, 8.0]))
    cl_ads_fb = cl.update_adsorption(co, local_update=False)
    assert cl_ads_fb.coordination is not None
    assert np.array_equal(cl_ads_fb.coordination[: len(cl)], cl.coordination)


def test_update_geometry_rejects_negative_coordination() -> None:
    slab111 = System.from_ase(fcc111("Pt", size=(3, 3, 3), vacuum=10.0))
    cl = Cluster.from_select(
        slab111, [len(slab111) - 1], max_moved_threshold=3.5, env_threshold=4.5
    )
    # Stored coordination smaller than the internal bond count is
    # inconsistent; breaking bonds must raise instead of clamping to 0.
    broken = cl.model_copy(
        update={"coordination": np.zeros(len(cl), dtype=np.uint8)}
    )
    center = cl.positions.mean(axis=0)
    with pytest.raises(ValueError, match="negative"):
        broken.update_geometry(center + 3.0 * (cl.positions - center))


def test_gas_is_outer_stays_false_through_mutations() -> None:
    g_o2 = Gas.from_molecule("O2").model_copy(
        update={"is_outer": np.zeros(2, dtype=bool)}
    )
    g_moved = g_o2.update_geometry(g_o2.positions + 0.01)
    assert g_moved.is_outer is not None and not bool(np.any(g_moved.is_outer))
    g_added = g_o2.update_adsorption(Atoms("H", positions=[[0.0, 0.0, 2.0]]))
    assert g_added.is_outer is not None and not bool(np.any(g_added.is_outer))
    g_rem = g_added.remove_atoms([2])
    assert g_rem.is_outer is not None and not bool(np.any(g_rem.is_outer))


def test_local_update_without_bond_parsing_refreshes_is_outer() -> None:
    slab = System.from_ase(
        fcc111("Pt", size=(3, 3, 4), vacuum=10.0),
        parse_atoms_is_outer_or_not=True,
    )
    stale = slab.model_copy(update={"is_outer": np.zeros(len(slab), bool)})
    pos = slab.positions.copy()
    pos[0, 2] += 0.05
    upd = stale.update_local_geometry(pos, [0], parse_bonds=None)
    assert upd.is_outer is not None
    # Positions moved, so the stale all-False mask must be recomputed.
    assert bool(np.any(upd.is_outer))
    kept = stale.update_local_geometry(
        pos, [0], parse_bonds=None, update_is_outer=False
    )
    assert kept.is_outer is not None and not bool(np.any(kept.is_outer))
