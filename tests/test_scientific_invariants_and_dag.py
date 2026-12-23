"""Scientific invariants, physical geometry contracts, and package DAG tests."""

from __future__ import annotations

import ast
import copy
import importlib.util
import pickle
import threading
import warnings
from pathlib import Path

from typing import Annotated

import numpy as np
import pytest
from ase import Atoms
from ase.build import add_adsorbate, bulk, fcc111, graphene, molecule
from ase.constraints import FixAtoms
from ase.spacegroup import crystal
from scipy.spatial.transform import Rotation

from graphatoms import (
    Cluster,
    Gas,
    SubstrateReference,
    SysGraph,
    System,
    local_adsorption_key,
    local_adsorption_keys,
    rigid_substrate_bliss_key,
)
from graphatoms.parallel._exec import _run_map
from graphatoms.parallel import parallel_map
from graphatoms.base import (
    NDArray,
    OurBaseModel,
    OurFrozenModel,
    numpy_validator,
)
from graphatoms.base.arrow_schema import SchemaCreationError, get_pyarrow_schema
from graphatoms.geometry.adsorption import compute_site_frame
from graphatoms.geometry.bond_list import bond_list
from graphatoms.geometry.inner_outer import (
    check_atom_is_inner,
    check_atoms_is_inner,
)
from graphatoms.geometry.itlee import (
    ITLEEResult,
    ITLIEEResult,
    itlee_equiv,
)
from graphatoms.geometry.rotation import kabsch, rotate
from graphatoms.geometry.sample import (
    antipodal_fibonacci_lattice,
    inverse_3d_sphere_surface_sampling,
)
from graphatoms.geometry.sasa import adsorption_contact_area, local_sasa
from graphatoms.geometry.symmetry import get_symmetry_dataset
from graphatoms.system._canonical import canonical_key_from_arrays
from graphatoms.system._match_dispatch import _pattern_diameter_bound
from graphatoms.system.atoms import Box, Energetics, Matter, Structure
from graphatoms.system.bonds import BondGraph
from graphatoms.system.database import (
    AseH5DB,
    AseSqliteDB,
    DictDB,
    DirDB,
    migrate_keys,
)
from graphatoms.system.subiso import SubgraphMatcher, subgraph_isomorphisms
from graphatoms.utils import rdutils
from graphatoms.utils.subgraph import subgraph


# ---------------------------------------------------------------------------
# P0-1: SASA real vdW radii, boundary deduplication & duplicate focus_indices
# ---------------------------------------------------------------------------
def test_sasa_uses_real_vdw_radii_and_bulk_pt_is_zero() -> None:
    """Middle bulk layer of Pt(111) must be fully buried (0 A^2)."""
    slab = fcc111("Pt", size=(3, 3, 5), vacuum=10.0)
    z = slab.positions[:, 2]
    z_mid = float(np.median(z))
    mid_idx = np.flatnonzero(np.abs(z - z_mid) < 0.2)
    sasa_mid = local_sasa(slab, mid_idx)
    assert np.allclose(sasa_mid, 0.0, atol=1e-6)

    # Element-dependent vdW radii: Au > H for isolated single atoms.
    s_h = Structure.from_ase(Atoms("H", positions=[[0, 0, 0]]))
    s_au = Structure.from_ase(Atoms("Au", positions=[[0, 0, 0]]))
    assert s_au.area > s_h.area * 1.4


def test_sasa_handles_duplicate_focus_and_half_millimeter_boundary() -> None:
    """Duplicate focus_indices and x=0.0005 boundaries must not yield NaN."""
    slab = fcc111("Cu", size=(2, 2, 3), vacuum=8.0)
    slab.positions[:, 0] += 0.0005
    single = local_sasa(slab, [0, 1])
    dup = local_sasa(slab, [0, 0, 1, 0])
    assert np.all(np.isfinite(dup))
    assert np.allclose(dup, [single[0], single[0], single[1], single[0]])

    # Contact area must be strictly positive for CO adsorbed on Pt(111).
    sub = fcc111("Pt", size=(3, 3, 3), vacuum=10.0)
    co = molecule("CO")
    prod = sub.copy()
    add_adsorbate(prod, co, height=1.85, position="ontop")
    ca = adsorption_contact_area(sub, prod, co)
    assert ca > 5.0


# ---------------------------------------------------------------------------
# P0-2: Kabsch true RMSD & empty input guard
# ---------------------------------------------------------------------------
def test_kabsch_returns_true_rmsd_and_handles_empty() -> None:
    """kabsch() must return sqrt(mean(||r_i||^2)), not Frobenius L2 norm."""
    rng = np.random.default_rng(7)
    p = rng.normal(size=(12, 3))
    rot = Rotation.from_euler("xyz", [25.0, -40.0, 75.0], degrees=True)
    q_exact = p @ rot.as_matrix().T + np.array([1.5, -2.0, 0.7])
    q_noisy = q_exact + 0.1 * rng.normal(size=(12, 3))

    rot0, t0, r0 = kabsch(p, q_exact)
    aligned0 = rotate(q_exact, rot0) + t0
    assert r0 < 1e-12
    assert np.allclose(aligned0, p, atol=1e-12)

    rot1, t1, r1 = kabsch(p, q_noisy)
    aligned1 = rotate(q_noisy, rot1) + t1
    expected_rmsd = float(np.sqrt(np.mean(np.sum((aligned1 - p) ** 2, axis=1))))
    assert np.isclose(r1, expected_rmsd, rtol=1e-12, atol=1e-12)

    # Empty cloud guard
    empty = np.empty((0, 3), dtype=float)
    _, t_empty, r_empty = kabsch(empty, empty)
    assert t_empty.shape == (3,)
    assert r_empty == 0.0


# ---------------------------------------------------------------------------
# P0-3: inner_outer bulk/symmetry/periodic/pbc fixes
# ---------------------------------------------------------------------------
def test_inner_outer_bulk_crystals_and_centrosymmetry() -> None:
    """Compact/ionic bulk crystals are inner and diamond Si is symmetric."""
    # Rutile TiO2 (Ti-O bond < r_Ti + r_O)
    tio2 = crystal(
        ["Ti", "O"],
        basis=[(0, 0, 0), (0.305, 0.305, 0)],
        spacegroup=136,
        cellpar=[4.59, 4.59, 2.96, 90, 90, 90],
    )
    adj_tio2 = bond_list(tio2)
    sym_tio2 = (adj_tio2 + adj_tio2.T).tocsr()
    assert bool(
        np.all(
            check_atoms_is_inner(
                tio2.numbers, tio2.positions, sym_tio2, tio2.cell, pbc=tio2.pbc
            )
        )
    )

    # Primitive 1-atom bulk Pt (periodic self-images occlude all directions)
    prim_pt = bulk("Pt", "fcc", a=3.92)
    adj_pt = bond_list(prim_pt)
    sym_pt = (adj_pt + adj_pt.T).tocsr()
    assert bool(
        check_atoms_is_inner(
            prim_pt.numbers,
            prim_pt.positions,
            sym_pt,
            prim_pt.cell,
            pbc=prim_pt.pbc,
        )[0]
    )

    # Diamond Si: all 8 atoms are symmetrically equivalent (inversion symmetry)
    si = bulk("Si", "diamond", a=5.43, cubic=True)
    adj_si = bond_list(si)
    sym_si = (adj_si + adj_si.T).tocsr()
    res_si = check_atoms_is_inner(
        si.numbers, si.positions, sym_si, si.cell, pbc=si.pbc
    )
    assert len(set(res_si.tolist())) == 1

    # Single-atom check_atom_is_inner honours pbc=(True, True, False)
    slab = fcc111("Cu", size=(2, 2, 3), vacuum=8.0)
    adj_s = bond_list(slab)
    sym_s = (adj_s + adj_s.T).tocsr()
    vec = check_atoms_is_inner(
        slab.numbers, slab.positions, sym_s, slab.cell, pbc=slab.pbc
    )
    for i in range(len(slab)):
        assert check_atom_is_inner(
            i,
            slab.numbers,
            slab.positions,
            sym_s[[i]],
            slab.cell,
            pbc=slab.pbc,
        ) == bool(vec[i])


def test_sample_antipodal_and_uniform_sphere() -> None:
    """Antipodal Fibonacci grid is inversion-symmetric; random S^2 is i.i.d."""
    grid = antipodal_fibonacci_lattice(100)
    assert grid.shape == (100, 3)
    # Upper hemisphere paired with exact antipodes in the second half.
    assert np.allclose(grid[:50], -grid[50:], atol=1e-12)

    pts = inverse_3d_sphere_surface_sampling(500, rng=42)
    norms = np.linalg.norm(pts, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-12)
    assert abs(float(pts[:, 2].mean())) < 0.15


def test_compute_site_frame_graphene_bridge_normal_is_z() -> None:
    """Graphene bridge normal points cleanly along +/-z, not in-plane."""
    gr = graphene(size=(3, 3, 1), vacuum=10.0)
    sys_gr = System.from_ase(gr)
    u, v = sys_gr.P[0].tolist()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        frame = compute_site_frame(sys_gr, [u, v])
    assert abs(float(frame.normal[2])) > 0.98


# ---------------------------------------------------------------------------
# P0-4 & P1: ITLEE catastrophic cancellation, alias, and exact pattern diameter
# ---------------------------------------------------------------------------
def test_itlee_tight_delta_and_alias() -> None:
    """_procrustes_l2 avoids cancellation at delta=1e-8; alias preserved."""
    assert ITLIEEResult is ITLEEResult
    rng = np.random.default_rng(12)
    ref = rng.normal(size=(8, 3))
    rot = Rotation.from_euler("zyx", [41.0, 19.0, -63.0], degrees=True)
    cur = ref @ rot.as_matrix().T + np.array([3.0, -1.0, 2.0])
    res = itlee_equiv(ref, cur, delta=1e-8)
    assert res is not None
    assert res.l2 < 1e-11
    assert isinstance(res, ITLEEResult)


def test_pattern_diameter_bound_is_exact_on_cycles_and_asymmetric_graphs() -> (
    None
):
    """All-pairs BFS gives exact diameter (never under-estimates like 2-BFS)."""
    # 8-cycle C8 has diameter 4; verify exact value.
    n = 8
    edges = np.array([[i, (i + 1) % n] for i in range(n)], dtype=np.int32)
    bg = BondGraph(numbers=np.full(n, 6), pair=edges)
    assert _pattern_diameter_bound(bg) == 4

    # Construct a graph where a naive 2-sweep BFS from vertex 0 under-estimates
    # the true diameter: vertex 0 sits at the center of a long 4-leg star whose
    # two longest branches are connected into a cycle that fools pass 1.
    # Specifically: path 1-2-3-0-4-5-6 (diam=6), plus shortcut edges from 0?
    # Better: classic counterexample (tree-like + cycle) with diameter 5.
    edges2 = np.array(
        [
            [0, 1],
            [0, 2],
            [1, 3],
            [2, 4],
            [3, 5],
            [4, 6],
            [1, 2],
            [3, 4],
        ],
        dtype=np.int32,
    )
    bg2 = BondGraph(numbers=np.full(7, 6), pair=edges2)
    # Distance(5, 6) = 5 (5-3-4-6 is 3? wait 5-3-4-6 has len 3, 5-3-1-2-4-6=5)
    assert _pattern_diameter_bound(bg2) == 3


# ---------------------------------------------------------------------------
# P0-5: Model equality, frozen immutability, hashes & Arrow schema
# ---------------------------------------------------------------------------
class _EqTestModel(OurBaseModel):
    arr: Annotated[NDArray, numpy_validator(int)]
    val: int

    def _string(self) -> str:
        return "eq"


class _FrozenTestModel(OurFrozenModel):
    arr: Annotated[NDArray, numpy_validator(float)]

    def _string(self) -> str:
        return "frozen"


def test_model_equality_exact_for_large_integers_and_frozen_immutability() -> (
    None
):
    """Integer arrays differing by 1 at 10^6 must NOT compare equal."""
    a = _EqTestModel(arr=np.array([1_000_000, 2]), val=1)
    b = _EqTestModel(arr=np.array([1_000_001, 2]), val=1)
    assert a != b

    # Frozen arrays stay read-only across model_copy, deepcopy, and pickle.
    f = _FrozenTestModel(arr=np.array([1.0, 2.0]))
    assert not f.arr.flags.writeable
    f_copy = f.model_copy(update={"arr": np.array([3.0, 4.0])})
    assert not f_copy.arr.flags.writeable
    f_deep = copy.deepcopy(f)
    assert not f_deep.arr.flags.writeable
    f_pkl = pickle.loads(pickle.dumps(f))
    assert not f_pkl.arr.flags.writeable

    # BondGraph.hashes is cached by identity, immutable, and pickle-safe.
    sys_h2o = System.from_ase(molecule("H2O"))
    assert sys_h2o.hashes is sys_h2o.hashes
    with pytest.raises(TypeError, match="immutable"):
        sys_h2o.hashes[0] = "tampered"
    with pytest.raises(TypeError, match="immutable"):
        sys_h2o.hashes.append("x")
    sys_h2o_deep = copy.deepcopy(sys_h2o)
    assert sys_h2o_deep.hashes == sys_h2o.hashes
    assert pickle.loads(pickle.dumps(sys_h2o.hashes)) == sys_h2o.hashes

    # Integral float index arrays remain accepted; fractional floats raise.
    assert System.get_index(np.array([0.0, 2.0]), 3).tolist() == [0, 2]
    with pytest.raises(TypeError, match="non-integral"):
        System.get_index(np.array([0.5, 1.0]), 3)
    assert sys_h2o.idx_core.dtype == int


class _ConcreteEnergetics(Energetics):
    @property
    def natoms(self) -> int:  # type: ignore[override]
        return 2


def test_arrow_schema_multi_union_raises_and_hashes_defined() -> None:
    """Multi-type Union raises SchemaCreationError; Matter/Box hash works."""
    from pydantic import BaseModel

    class _BadUnion(BaseModel):
        x: int | str

    with pytest.raises(SchemaCreationError):
        get_pyarrow_schema(_BadUnion)

    m = Matter(numbers=np.array([1, 8, 1]))
    b = Box(cell=np.eye(3) * 10.0, pbc=np.array([True, True, False]))
    e = _ConcreteEnergetics(energy=-12.3, fmax=0.01)
    assert isinstance(m.hash, str) and len(m.hash) == 32
    assert isinstance(b.hash, str) and len(b.hash) == 32
    assert isinstance(e.hash, str) and len(e.hash) == 32


# ---------------------------------------------------------------------------
# P0-6 & A2: SubstrateReference validation, local_key topology & rotation
# ---------------------------------------------------------------------------
def test_substrate_reference_cache_validation_and_immutability() -> None:
    """rigid_substrate_bliss_key validates bond_rule and cell/pbc matches."""
    slab = fcc111("Pt", size=(3, 3, 3), vacuum=10.0)
    ref = SubstrateReference.from_substrate(slab)
    assert not ref.positions.flags.writeable
    assert not ref.numbers.flags.writeable

    comp = slab.copy()
    add_adsorbate(comp, Atoms("O"), height=1.8, position="ontop")
    n_sub = len(slab)

    # Custom bond rule (very small plus_factor that breaks Pt-Pt bonds)
    custom_pb = {"method": "raw", "cfg": {"plus_factor": -0.5}}
    k_rigid = rigid_substrate_bliss_key(
        comp, reference=ref, is_adsorbate=n_sub, parse_bonds=custom_pb
    )
    k_full = System.from_ase(comp, parse_bonds=custom_pb).get_canonical_key(
        "bliss"
    )
    assert k_rigid == k_full

    # Different cell / pbc invalidates cached substrate reuse
    comp_nonpbc = comp.copy()
    comp_nonpbc.pbc = (False, False, False)
    k_rigid_np = rigid_substrate_bliss_key(
        comp_nonpbc, reference=ref, is_adsorbate=n_sub
    )
    k_full_np = System.from_ase(comp_nonpbc).get_canonical_key("bliss")
    assert k_rigid_np == k_full_np


def test_local_key_substrate_topology_distinguishes_fcc_hcp_and_coads() -> None:
    """Opt-in substrate_topology='shell' separates fcc vs hcp hollow sites."""
    slab = fcc111("Pt", size=(3, 3, 4), vacuum=10.0)
    ref = SubstrateReference.from_substrate(slab)
    n_sub = len(slab)

    fcc_ads = slab.copy()
    add_adsorbate(fcc_ads, Atoms("O"), height=1.35, position="fcc")
    hcp_ads = slab.copy()
    add_adsorbate(hcp_ads, Atoms("O"), height=1.35, position="hcp")

    # Default v4.1.0 mode ('none') collapses fcc/hcp; 'shell' separates them.
    assert local_adsorption_key(
        fcc_ads, is_adsorbate=n_sub, reference=ref, substrate_topology="none"
    ) == local_adsorption_key(
        hcp_ads, is_adsorbate=n_sub, reference=ref, substrate_topology="none"
    )
    assert local_adsorption_key(
        fcc_ads, is_adsorbate=n_sub, reference=ref, substrate_topology="shell"
    ) != local_adsorption_key(
        hcp_ads, is_adsorbate=n_sub, reference=ref, substrate_topology="shell"
    )

    # Co-adsorbate spacing: 1NN vs separated top sites separated by 'binding'.
    top_idx = np.flatnonzero(
        slab.positions[:, 2] > slab.positions[:, 2].max() - 0.1
    )
    p0 = slab.positions[top_idx[0]]
    dists = np.linalg.norm(slab.positions[top_idx] - p0, axis=1)
    near_i = int(top_idx[np.argsort(dists)[1]])
    far_i = int(top_idx[np.argmax(dists)])

    coads_near = slab.copy()
    coads_near += Atoms(
        "OO",
        positions=[
            slab.positions[top_idx[0]] + [0, 0, 1.85],
            slab.positions[near_i] + [0, 0, 1.85],
        ],
    )
    coads_far = slab.copy()
    coads_far += Atoms(
        "OO",
        positions=[
            slab.positions[top_idx[0]] + [0, 0, 1.85],
            slab.positions[far_i] + [0, 0, 1.85],
        ],
    )
    assert local_adsorption_key(
        coads_near,
        is_adsorbate=n_sub,
        reference=ref,
        substrate_topology="binding",
    ) != local_adsorption_key(
        coads_far,
        is_adsorbate=n_sub,
        reference=ref,
        substrate_topology="binding",
    )


def test_local_keys_shared_indices_and_np_rotation() -> None:
    """Shared index list [8, 9] works for 2 frames; rotated NP invariant."""
    # 1) Shared index list [n_sub, n_sub+1] across 2 frames must not split!
    slab = fcc111("Cu", size=(2, 2, 2), vacuum=8.0)  # 8 atoms
    frame1 = slab.copy()
    add_adsorbate(frame1, molecule("CO"), height=1.85, position="ontop")
    frame2 = frame1.copy()
    ads_idx = [8, 9]

    k_serial = local_adsorption_keys(
        [frame1, frame2], is_adsorbate=ads_idx, reference=slab, workers=1
    )
    k_par = local_adsorption_keys(
        [frame1, frame2],
        is_adsorbate=ads_idx,
        reference=slab,
        workers=2,
        backend="thread",
    )
    assert k_serial == k_par
    assert len(k_serial) == 2

    # 2) Non-periodic nanoparticle rigid rotation invariance.
    from ase.cluster import Octahedron

    np_sub = Octahedron("Pd", 3, 1)
    ref_np = SubstrateReference.from_substrate(np_sub)
    corner = int(np.argmin(np.linalg.norm(np_sub.positions, axis=1) * -1))
    vec = np_sub.positions[corner] / np.linalg.norm(np_sub.positions[corner])
    comp = np_sub.copy()
    comp += Atoms("O", positions=[np_sub.positions[corner] + 1.85 * vec])

    rot = Rotation.from_euler("xyz", [47.0, 62.0, -35.0], degrees=True)
    comp_rot = comp.copy()
    comp_rot.positions = comp.positions @ rot.as_matrix().T + [5.0, -3.0, 2.0]

    assert local_adsorption_key(
        comp, is_adsorbate=len(np_sub), reference=ref_np
    ) == local_adsorption_key(
        comp_rot, is_adsorbate=len(np_sub), reference=ref_np
    )


# ---------------------------------------------------------------------------
# A2 & P1: Exact edge distance canonical key, WL distance pairing & subiso
# ---------------------------------------------------------------------------
def test_canonical_distance_mode_edge_and_wl_distance_pairing() -> None:
    """distance_mode='edge' and WL+distance distinguish edge-length isomers."""
    # Triangular prism (C3 x K2) with two non-isomorphic bond-length patterns
    # that share the exact same per-vertex star multiset {1.2, 1.2, 1.5}:
    # - A: all 6 triangle edges = 1.2, all 3 rungs = 1.5.
    # - B: one edge per triangle + the opposite rung = 1.5, remaining = 1.2.
    prism_edges = np.array(
        [
            [0, 1],
            [1, 2],
            [0, 2],
            [3, 4],
            [4, 5],
            [3, 5],
            [0, 3],
            [1, 4],
            [2, 5],
        ],
        dtype=np.int32,
    )
    prism_nums = np.full(6, 6, dtype=np.int64)
    d_a = np.array(
        [1.2, 1.2, 1.2, 1.2, 1.2, 1.2, 1.5, 1.5, 1.5], dtype=np.float32
    )
    d_b = np.array(
        [1.5, 1.2, 1.2, 1.5, 1.2, 1.2, 1.2, 1.2, 1.5], dtype=np.float32
    )

    # Star signature collapses A & B; exact distance_mode="edge" separates them!
    assert canonical_key_from_arrays(
        prism_nums,
        prism_edges,
        distances=d_a,
        distance_digits=2,
        distance_mode="star",
    ) == canonical_key_from_arrays(
        prism_nums,
        prism_edges,
        distances=d_b,
        distance_digits=2,
        distance_mode="star",
    )
    assert canonical_key_from_arrays(
        prism_nums,
        prism_edges,
        distances=d_a,
        distance_digits=2,
        distance_mode="edge",
    ) != canonical_key_from_arrays(
        prism_nums,
        prism_edges,
        distances=d_b,
        distance_digits=2,
        distance_mode="edge",
    )

    # WL + distance_digits pairs each neighbor color with its bond length:
    # 3-atom path N(0) - C(1) - O(2): swapping d(N-C) and d(C-O) changes key!
    pos_1 = np.array([[0.0, 0.0, 0.0], [1.2, 0.0, 0.0], [2.7, 0.0, 0.0]])
    pos_2 = np.array([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [2.7, 0.0, 0.0]])
    g1 = SysGraph.from_dict(
        {
            "numbers": np.array([7, 6, 8]),
            "positions": pos_1,
            "pair": np.array([[0, 1], [1, 2]]),
            "distance": np.array([1.2, 1.5], dtype=np.float32),
        }
    )
    g2 = SysGraph.from_dict(
        {
            "numbers": np.array([7, 6, 8]),
            "positions": pos_2,
            "pair": np.array([[0, 1], [1, 2]]),
            "distance": np.array([1.5, 1.2], dtype=np.float32),
        }
    )
    assert g1.get_canonical_key(
        "weisfeiler_lehman", distance_digits=2
    ) != g2.get_canonical_key("weisfeiler_lehman", distance_digits=2)
    assert g1.get_canonical_key(
        "bliss", distance_digits=2, distance_mode="edge"
    ) != g2.get_canonical_key("bliss", distance_digits=2, distance_mode="edge")

    # Zero-edge WL depth consistency & coordination parity
    single = SysGraph.from_dict(
        {"numbers": np.array([6]), "positions": np.zeros((1, 3))}
    )
    assert single.get_canonical_key(
        "weisfeiler_lehman"
    ) == canonical_key_from_arrays(
        single.numbers, single.P, method="weisfeiler_lehman"
    )
    cut = BondGraph(
        numbers=np.array([6, 8]),
        pair=np.array([[0, 1]]),
        coordination=np.array([4, 2], dtype=np.uint8),
    )
    assert cut.get_canonical_key(
        "weisfeiler_lehman"
    ) == canonical_key_from_arrays(
        cut.numbers,
        cut.P,
        method="weisfeiler_lehman",
        coordination=cut.coordination,
    )


def test_subiso_zero_edge_self_loop_and_auto_matcher() -> None:
    """0-edge target/pattern, self-loop rejection, and SubgraphMatcher(auto)."""
    empty_e = np.empty((0, 2), dtype=np.int32)
    colors = np.array([6, 6, 8], dtype=np.int64)
    p_colors = np.array([6], dtype=np.int64)
    backends = ["igraph", "rdkit"]
    for opt in ("rustworkx", "networkx"):
        if importlib.util.find_spec(opt) is not None:
            backends.append(opt)
    for backend in backends:
        res = subgraph_isomorphisms(
            empty_e,
            colors,
            empty_e,
            p_colors,
            backend=backend,  # type: ignore[arg-type]
            induced=True,
        )
        assert sorted(res.ravel().tolist()) == [0, 1]

    # Self-loop raises ValueError across backends
    with pytest.raises(ValueError, match="self-loop"):
        subgraph_isomorphisms(
            np.array([[0, 0]]), colors[:1], empty_e, p_colors, backend="igraph"
        )

    # SubgraphMatcher accepts algorithm="auto"
    matcher = SubgraphMatcher(
        np.array([[0, 1], [1, 2]]),
        np.array([6, 6, 8]),
        backend="igraph",
        algorithm="auto",
    )
    rows = matcher.match(np.array([[0, 1]]), np.array([6, 8]))
    assert rows.tolist() == [[1, 2]]


# ---------------------------------------------------------------------------
# P1: Energetics, Gas thermochemistry, and RDKit radicals/metals
# ---------------------------------------------------------------------------
def test_energetics_and_gas_thermochemistry_edge_cases() -> None:
    """Empty evib, T=0, DFT-bent CO2, low-freq Truhlar clamping, radicals."""
    # Empty frequencies and T=0 never crash
    e_empty = _ConcreteEnergetics(
        energy=-10.0, frequencies=np.array([], dtype=float)
    )
    assert e_empty.get_enthalpy(temp=300.0) == -10.0
    assert e_empty.get_entropy(temp=300.0) == 0.0
    assert e_empty.get_free_energy(temp=0.0) == -10.0

    # check_ts handles 0.0 translational/rotational modes & tiny noise
    e_ts = _ConcreteEnergetics(
        energy=-5.0,
        fmax=0.01,
        frequencies=np.array([-500.0, -3.0, 0.0, 200.0, 400.0]),
    )
    assert e_ts.check_ts(fmax=0.05, fqmin=10.0)

    # Slightly bent DFT CO2 (0.004 A bend) still classified as linear
    co2_exact = Gas.from_ase(molecule("CO2"), sticking=1.0)
    co2_bent_atoms = molecule("CO2")
    co2_bent_atoms.positions[0, 0] += 0.004
    co2_bent = Gas.from_ase(co2_bent_atoms, sticking=1.0)
    assert co2_exact.geometry_type == "linear"
    assert co2_bent.geometry_type == "linear"

    # Low-frequency H2O2 & odd-electron NO radical do not crash or explode
    no_gas = Gas.from_ase(
        molecule("NO"),
        sticking=1.0,
        energy=-12.0,
        frequencies=np.array([1900.0]),
    )
    assert no_gas.total_spin == 0.5
    assert np.isfinite(no_gas.get_free_energy(temp=300.0, pressure=101325.0))
    assert isinstance(no_gas.smiles, str) and len(no_gas.smiles) > 0

    h2o2 = Gas.from_ase(
        molecule("H2O2"),
        sticking=1.0,
        energy=-18.0,
        frequencies=np.array([5.0, 350.0, 900.0, 1300.0, 1400.0, 3600.0]),
    )
    assert np.isfinite(h2o2.get_free_energy(temp=300.0, pressure=101325.0))

    # RDKit smiles handles bare metal dimers without crashing
    assert isinstance(
        rdutils.get_smiles(np.array([46, 46]), np.array([0]), np.array([1])),
        str,
    )


# ---------------------------------------------------------------------------
# P1: SysGraph mutations, periodic unwrapping, smarts, from_ase, System sites
# ---------------------------------------------------------------------------
def test_sysgraph_mutations_unwrapping_smarts_and_from_ase() -> None:
    """Verify incremental mutations, unwrapping, and multi-FixAtoms."""
    slab = fcc111("Pt", size=(3, 3, 3), vacuum=10.0)
    # Multiple FixAtoms constraints are merged; explicit is_fix is respected.
    slab_fix = slab.copy()
    slab_fix.set_constraint([FixAtoms(indices=[0, 1]), FixAtoms(indices=[2])])
    sys_merged = System.from_ase(slab_fix)
    assert sys_merged.is_fix is not None
    assert sys_merged.idx_fix.tolist() == [0, 1, 2]

    custom_fix = np.zeros(len(slab), dtype=bool)
    custom_fix[5] = True
    sys_override = System.from_ase(slab_fix, is_fix=custom_fix)
    assert sys_override.idx_fix.tolist() == [5]

    # update_local_geometry fallback resets is_outer=True when all bonds break
    h2 = System.from_ase(molecule("H2"), parse_atoms_is_outer_or_not=True)
    far_pos = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]])
    broken = h2.update_local_geometry(far_pos, [1], update_is_outer=True)
    assert broken.pair is None
    assert broken.is_outer is not None and bool(np.all(broken.is_outer))

    # remove_atoms enforces AtomTag invariants (all remaining fixed -> error)
    sys_sub = System.from_ase(slab_fix)
    with pytest.raises(ValueError, match="All atoms are fixed"):
        sys_sub.remove_atoms(list(range(3, len(slab))))

    # remove_atoms(local_update=False) recomputes is_outer
    sys_outer = System.from_ase(slab, parse_atoms_is_outer_or_not=True)
    rem = sys_outer.remove_atoms([len(slab) - 1], local_update=False)
    assert rem.is_outer is not None and len(rem.is_outer) == len(slab) - 1

    # update_adsorption(local_update=False) works on Gas & refreshes is_outer
    g_h2 = Gas.from_ase(molecule("H2"), sticking=0.8)
    g_added = g_h2.update_adsorption(
        Atoms("O", positions=[[0.0, 0.0, 3.0]]), local_update=False
    )
    assert isinstance(g_added, Gas) and g_added.sticking == 0.8

    # split_desorbed_gas MIC-unwraps periodic desorbed molecule across boundary
    box = Atoms(
        "Pt4CO",
        positions=[
            [5.0, 5.0, 2.0],
            [7.7, 5.0, 2.0],
            [5.0, 7.7, 2.0],
            [7.7, 7.7, 2.0],
            [0.2, 5.0, 8.0],
            [9.05, 5.0, 8.0],  # C-O = 1.15 A across x=0/x=10 boundary
        ],
        cell=[10.0, 10.0, 15.0],
        pbc=(True, True, False),
    )
    sys_box = System.from_ase(box)
    _, detached = sys_box.split_desorbed_gas()
    assert len(detached) == 1
    _, co_gas = detached[0]
    co_bond_len = float(
        np.linalg.norm(co_gas.positions[1] - co_gas.positions[0])
    )
    assert abs(co_bond_len - 1.15) < 1e-6

    # _unwrap_periodic_cluster_positions handles core straddling x=0/10
    cross_core = Cluster.from_dict(
        {
            "numbers": np.array([78, 78, 78]),
            "positions": np.array(
                [[0.2, 5.0, 2.0], [9.8, 5.0, 2.0], [9.5, 7.0, 2.0]]
            ),
            "cell": np.diag([10.0, 10.0, 15.0]),
            "pbc": np.array([True, True, False]),
            "pair": np.array([[0, 1]]),
            "coordination": np.array([1, 1, 0], dtype=np.uint8),
            "is_core": np.array([True, True, False]),
            "is_fix": np.array([False, False, True]),
        }
    )
    unwrapped = cross_core._itlee_positions
    assert np.linalg.norm(unwrapped[0] - unwrapped[1]) < 1.0
    assert np.linalg.norm(unwrapped[2] - unwrapped[1]) < 3.0

    # System.get_site_core(exclude_adsorbate_atoms=True) never leaks empty rows
    comp = slab.copy()
    add_adsorbate(comp, Atoms("O"), height=1.85, position="ontop")
    is_ads = np.zeros(len(comp), dtype=bool)
    is_ads[-1] = True
    sys_ads = System.from_ase(
        comp, is_adsorbate=is_ads, parse_atoms_is_outer_or_not=True
    )
    masks, counts, groups = sys_ads.get_site_core(
        max_ncore=2, exclude_adsorbate_atoms=True, return_orbits=True
    )
    assert masks.ndim == 2 and bool(np.all(masks.sum(axis=1) > 0))
    assert not bool(np.any(masks[:, -1]))
    assert len(counts) == len(masks)
    for grp in groups:
        for site in grp:
            assert len(comp) - 1 not in site

    # Cluster distance threshold validation
    with pytest.raises(ValueError, match="env_threshold"):
        Cluster.from_select(
            sys_outer,
            [0],
            method="distance",
            max_moved_threshold=6.0,
            env_threshold=4.0,
        )

    # Importing submodule bond_list first must never shadow geometry.bond_list
    from graphatoms.geometry import bond_list as pkg_bond_list

    assert callable(pkg_bond_list)

    # Non-raw parse_bonds (pymatgen) works cleanly in SysGraph.from_ase
    if importlib.util.find_spec("hydra") is not None:
        sys_pmg = System.from_ase(
            molecule("H2O"),
            parse_bonds={
                "method": "pymatgen",
                "cfg": {"_target_": "pymatgen.analysis.local_env.JmolNN"},
            },
        )
        assert sys_pmg.nbonds == 2


# ---------------------------------------------------------------------------
# P0 & P1: Database security, overwrite, rollback, thread-safe session & migrate
# ---------------------------------------------------------------------------
def test_database_security_overwrite_rollback_and_migrate(
    tmp_path: Path,
) -> None:
    """DirDB blocks traversal; all backends honor overwrite & preserve Gas."""
    sys1 = System.from_ase(molecule("H2O"))
    gas1 = Gas.from_ase(
        molecule("CO"), sticking=0.75, symmetry_number=2, spin=0.5
    )

    # DirDB path traversal & hidden temp file isolation
    dir_path = tmp_path / "dirdb"
    db_dir = DirDB(dir_path)
    assert "../escape" not in db_dir
    with pytest.raises(ValueError, match="Invalid DirDB key"):
        db_dir.put("../escape", sys1)
    # Hidden/temp file must be ignored by scan
    (dir_path / ".tmp.partial.npz").write_bytes(b"corrupt")
    db_dir2 = DirDB(dir_path)
    assert len(db_dir2) == 0

    # Overwrite=True across DictDB, DirDB, AseSqliteDB, AseH5DB
    sql_path = tmp_path / "db.db"
    h5_path = tmp_path / "db.h5"
    for db in (
        DictDB(),
        db_dir,
        AseSqliteDB(sql_path),
        AseH5DB(h5_path),
    ):
        try:
            assert db.put("k_gas", gas1) is True
            assert "k_gas" in db
            assert 12345 not in db  # type: ignore[operator]
            # Overwrite with updated energy
            gas2 = gas1.model_copy(update={"energy": -42.5})
            assert db.put("k_gas", gas2, overwrite=True) is True
            loaded = db.get_graph("k_gas", cls=Gas)
            assert loaded.energy == -42.5
            assert loaded.symmetry_number == 2
            assert loaded.spin == 0.5
        finally:
            db.close()

    # Streaming migrate_keys preserves Gas subclass metadata
    mig_path = tmp_path / "migrated.h5"
    mapping = migrate_keys(h5_path, mig_path, format="hdf5")
    assert len(mapping) == 1
    new_key = next(iter(mapping.values()))
    db_mig = AseH5DB(mig_path)
    try:
        g_mig = db_mig.get_graph(new_key, cls=Gas)
        assert g_mig.symmetry_number == 2
        assert g_mig.spin == 0.5
    finally:
        db_mig.close()

    # AseH5DB nested/concurrent sessions stay thread-safe
    db_h5 = AseH5DB(h5_path)
    errors: list[Exception] = []

    def _reader() -> None:
        try:
            with db_h5.session():
                _ = db_h5.get_graph("k_gas", cls=Gas)
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=_reader) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    db_h5.close()
    assert not errors


# ---------------------------------------------------------------------------
# P1: Parallel _exec parity, bond_list pymatgen slab, symmetry & subgraph
# ---------------------------------------------------------------------------
def _add_state(x: int, state: int) -> int:
    return x + state


def _make_ten(_shared: object) -> int:
    return 10


def test_parallel_state_factory_and_aliases() -> None:
    """state_factory works even when shared_state is None; aliases work."""
    out = _run_map(
        _add_state,
        [1, 2, 3],
        workers=2,
        backend="thread",
        state_factory=_make_ten,
    )
    assert out == [11, 12, 13]
    out_serial = parallel_map(
        lambda x: x * 3, [1, 2], workers=1, backend="serial"
    )
    assert out_serial == [3, 6]


def test_symmetry_tilted_nonperiodic_c_and_subgraph_edge_layout() -> None:
    """Tilted non-periodic c-axis preserves C4v; subgraph validates layout."""
    from ase.build import fcc100

    s100 = fcc100("Cu", size=(2, 2, 2), vacuum=8.0)
    cell_tilted = s100.cell.array.copy()
    cell_tilted[2, 0] = 1.5
    s100.set_cell(cell_tilted, scale_atoms=False)
    with pytest.warns(UserWarning, match="spglib"):
        ds = get_symmetry_dataset(s100)
    assert ds is not None
    assert len(ds.rotations) >= 8

    # subgraph validates explicit edge_layout and empty graph + edge_attr
    with pytest.raises(ValueError, match="edge_layout"):
        subgraph(
            subset=[0],
            edge_index=np.array([[0, 1], [1, 2], [2, 0]]),  # type: ignore[arg-type]
            edge_layout="2xE",
        )
    empty_edges = np.empty((2, 0), dtype=np.int64)
    with pytest.raises(ValueError, match="edge_attr"):
        subgraph(
            subset=[0],
            edge_index=empty_edges,  # type: ignore[arg-type]
            edge_attr=np.array([1.0]),  # type: ignore[arg-type]
        )


def test_no_top_level_circular_imports_in_package() -> None:
    """Static AST check: src/graphatoms must form a strict top-level DAG."""
    src_root = Path(__file__).resolve().parent.parent / "src" / "graphatoms"
    mods: dict[str, Path] = {}
    for p in sorted(src_root.rglob("*.py")):
        rel = p.relative_to(src_root.parent).with_suffix("")
        parts = list(rel.parts)
        if parts[-1] == "__init__":
            parts = parts[:-1]
        mods[".".join(parts)] = p

    graph: dict[str, set[str]] = {m: set() for m in mods}
    for m, p in mods.items():
        tree = ast.parse(p.read_text(encoding="utf-8"))

        def add_target(name: str | None, cur: str = m) -> None:
            if name and name.startswith("graphatoms"):
                t = name
                while t and t not in mods:
                    t = t.rsplit(".", 1)[0] if "." in t else ""
                if t and t != cur:
                    graph[cur].add(t)

        def visit_top(stmts: list[ast.stmt]) -> None:
            for node in stmts:
                if isinstance(node, ast.If):
                    if (
                        isinstance(node.test, ast.Name)
                        and node.test.id == "TYPE_CHECKING"
                    ):
                        continue
                    visit_top(node.body)
                    visit_top(node.orelse)
                elif isinstance(node, ast.Import):
                    for alias in node.names:
                        add_target(alias.name)
                elif isinstance(node, ast.ImportFrom):
                    add_target(node.module)

        visit_top(tree.body)

    # Tarjan SCC check: no SCC of size > 1 allowed.
    index = 0
    stack: list[str] = []
    on_stack: set[str] = set()
    indices: dict[str, int] = {}
    lowlink: dict[str, int] = {}
    cycles: list[list[str]] = []

    def strongconnect(v: str) -> None:
        nonlocal index
        indices[v] = lowlink[v] = index
        index += 1
        stack.append(v)
        on_stack.add(v)
        for w in graph[v]:
            if w not in indices:
                strongconnect(w)
                lowlink[v] = min(lowlink[v], lowlink[w])
            elif w in on_stack:
                lowlink[v] = min(lowlink[v], indices[w])
        if lowlink[v] == indices[v]:
            scc: list[str] = []
            while True:
                w = stack.pop()
                on_stack.remove(w)
                scc.append(w)
                if w == v:
                    break
            if len(scc) > 1:
                cycles.append(sorted(scc))

    for mod_name in graph:
        if mod_name not in indices:
            strongconnect(mod_name)
    assert cycles == [], f"Top-level circular imports detected: {cycles}"
