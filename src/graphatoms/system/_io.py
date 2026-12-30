"""Conversion and IO helpers (dict, ASE, igraph) for :class:`SysGraph`."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import numpy as np
from ase import Atoms
from scipy import sparse as sp

from graphatoms.geometry.bond_list import _bond_pairs_raw, bond_list
from graphatoms.geometry.inner_outer import check_atoms_is_inner
from graphatoms.system._tags import (
    _DEFAULT_PARSE_BONDS,
    AtomTag,
    _build_symmetric_csr,
)
from graphatoms.system.atoms import Box, Matter, Structure
from graphatoms.system.bonds import _iter_edges

if TYPE_CHECKING:
    from igraph import Graph as IGraph

    from graphatoms.system.graph import SysGraph


def _sysgraph_from_dict[SysT: "SysGraph"](
    cls: type[SysT],
    data: Mapping[str, Any],
    *,
    parse_bonds: Mapping[str, Any] | None = None,
    parse_atoms_is_outer_or_not: bool = False,
    parse_bond_distance: bool = False,
    **kwargs: Any,
) -> SysT:
    """Validate and construct a :class:`SysGraph` from a mapping."""
    if parse_bonds is not None and len(parse_bonds) == 0:
        parse_bonds = None
    if parse_atoms_is_outer_or_not and parse_bonds is None:
        raise ValueError(
            "parse_bonds must be provided "
            "when parse_atoms_is_outer_or_not is True"
        )
    merged: dict[str, Any] = {**data, **kwargs}
    if isinstance(merged.get("pbc"), (bool, np.bool_)):
        merged["pbc"] = np.full(3, bool(merged["pbc"]), dtype=bool)
    # Fast single-validation path for raw bond inference.
    if (
        merged.get("pair") is None
        and parse_bonds is not None
        and parse_bonds.get("method", "raw") == "raw"
        and not parse_bonds.get("infer_order", False)
        and "numbers" in merged
        and "positions" in merged
    ):
        nums_raw = np.asarray(merged["numbers"])
        pos_raw = np.asarray(merged["positions"], dtype=float)
        if (
            nums_raw.ndim == 1
            and pos_raw.ndim == 2
            and pos_raw.shape == (len(nums_raw), 3)
        ):
            raw_cell = merged.get("cell")
            raw_pbc = merged.get("pbc")
            cell_arr = (
                np.zeros((3, 3), dtype=float)
                if raw_cell is None
                else np.asarray(raw_cell, dtype=float)
            )
            if raw_pbc is None:
                pbc_arr = np.zeros(3, dtype=bool)
            elif isinstance(raw_pbc, (bool, np.bool_)):
                pbc_arr = np.full(3, bool(raw_pbc), dtype=bool)
            else:
                pbc_arr = np.asarray(raw_pbc, dtype=bool).reshape(3)
            if cell_arr.shape == (3, 3):
                if parse_bond_distance:
                    pair_arr, dist_arr = _bond_pairs_raw(
                        nums_raw,
                        pos_raw,
                        cell_arr,
                        pbc_arr,
                        cfg=parse_bonds.get("cfg"),
                        workers=int(parse_bonds.get("workers", 1)),
                        return_distances=True,
                    )
                else:
                    pair_arr = _bond_pairs_raw(
                        nums_raw,
                        pos_raw,
                        cell_arr,
                        pbc_arr,
                        cfg=parse_bonds.get("cfg"),
                        workers=int(parse_bonds.get("workers", 1)),
                        return_distances=False,
                    )
                    dist_arr = None
                if pair_arr.size:
                    if np.any(pair_arr[:, 0] == pair_arr[:, 1]):
                        raise RuntimeError(
                            "The `pair` should not contain self-loop bonds. "
                            "It is typically caused by the structure is "
                            "periodic and contains too less atoms "
                            "(bulk? surface? etc). "
                        )
                    merged["pair"] = pair_arr
                    if parse_bond_distance and dist_arr is not None:
                        merged["distance"] = dist_arr
                if parse_atoms_is_outer_or_not:
                    if merged.get("pair") is None:
                        merged["is_outer"] = np.ones(len(nums_raw), dtype=bool)
                    else:
                        sym = _build_symmetric_csr(pair_arr, len(nums_raw))
                        has_vec = np.linalg.norm(cell_arr, axis=1) > 1e-6
                        is_per = bool(np.any(has_vec & pbc_arr))
                        merged["is_outer"] = np.logical_not(
                            check_atoms_is_inner(
                                numbers=nums_raw,
                                geometry=pos_raw,
                                adjacency_csr_symmetric=sym,
                                cell=cell_arr if is_per else None,
                                pbc=pbc_arr if is_per else None,
                            )
                        )
                return cls.model_validate(merged)

    obj = cls.model_validate(merged)
    dct: dict[str, Any] = obj.to_dict()
    ndata = len(dct)

    if obj.pair is None and parse_bonds is not None:
        atoms = Atoms(
            numbers=obj.numbers,
            positions=obj.positions,
            pbc=obj.ase_pbc,
            cell=obj.ase_cell,
        )
        m = sp.coo_matrix(bond_list(atoms=atoms, **parse_bonds))
        pair = np.column_stack(m.coords) if m.nnz else np.empty((0, 2), int)
        if pair.size:
            if np.any(pair[:, 0] == pair[:, 1]):
                raise RuntimeError(
                    "The `pair` should not contain self-loop bonds. It "
                    "is typically caused by the structure is periodic "
                    "and contains too less atoms (bulk? surface? etc). "
                )
            dct["pair"] = pair
            order = np.asarray(m.data, dtype=int)
            if not np.all(order == 1):
                dct["order"] = order
    else:
        pair = obj.P
    if len(dct) != ndata:
        # Preserve newly parsed bond attributes (pair/order) even if kwargs
        # explicitly passed pair=None.
        clean_kw = {
            k: v
            for k, v in kwargs.items()
            if not (v is None and k in dct and dct[k] is not None)
        }
        obj = cls.model_validate({**dct, **clean_kw})
    if parse_bond_distance and obj.pair is not None and obj.distance is None:
        obj = obj.model_copy(
            update={"distance": obj.get_bond_distance_from_positions()}
        )
    if parse_atoms_is_outer_or_not:
        if obj.pair is None or not obj.P.size:
            is_outer = np.ones(obj.natoms, dtype=bool)
        else:
            sym = _build_symmetric_csr(obj.P, obj.natoms)
            is_outer = np.logical_not(
                check_atoms_is_inner(
                    numbers=obj.numbers,
                    geometry=obj.positions,
                    adjacency_csr_symmetric=sym,
                    cell=obj.ase_cell if obj.is_periodic else None,
                    pbc=obj.ase_pbc if obj.is_periodic else None,
                )
            )
        obj = obj.model_copy(update={"is_outer": is_outer})
    return obj


def _sysgraph_from_ase[SysT: "SysGraph"](
    cls: type[SysT],
    atoms: Atoms,
    *,
    parse_bonds: Mapping[str, Any] | None = _DEFAULT_PARSE_BONDS,
    parse_atoms_is_outer_or_not: bool = False,
    **kwargs: Any,
) -> SysT:
    """Build a :class:`SysGraph` from an ``ase.Atoms`` instance."""
    from ase.constraints import FixAtoms

    if "is_fix" not in kwargs:
        fix_mask: np.ndarray | None = None
        n_atoms = len(atoms)
        for constraint in atoms.constraints:
            if isinstance(constraint, FixAtoms):
                if fix_mask is None:
                    fix_mask = np.zeros(n_atoms, dtype=bool)
                idx_fix = np.asarray(constraint.index, dtype=np.intp).ravel()
                if idx_fix.size:
                    fix_mask[idx_fix] = True
        if fix_mask is not None:
            kwargs["is_fix"] = fix_mask
    dct = Structure._ase2dct(atoms=atoms, **kwargs)
    # When the caller explicitly passes a new parse_bonds spec (rather than the
    # default singleton), drop any stale pair/distance/order carried in
    # atoms.info from an earlier to_ase() so bonds are recomputed for the
    # current coordinates.
    if (
        parse_bonds is not None
        and parse_bonds is not _DEFAULT_PARSE_BONDS
        and "pair" not in kwargs
    ):
        dct.pop("pair", None)
        dct.pop("distance", None)
        dct.pop("order", None)
    return cls.from_dict(
        dct,
        parse_atoms_is_outer_or_not=parse_atoms_is_outer_or_not,
        parse_bonds=parse_bonds,
        **kwargs,
    )


def _sysgraph_to_ase(
    obj: SysGraph,
    *,
    exclude_energetics: bool = False,
    exclude_bond_attributes: bool = False,
    exclude_bond_attibutes: bool = False,
) -> Atoms:
    """Convert a :class:`SysGraph` into an ``ase.Atoms`` instance."""
    drop_bonds = bool(exclude_bond_attributes or exclude_bond_attibutes)
    # Only exclude is_fix from atoms.info when encoded via FixAtoms constraint;
    # keep all-False is_fix (nfix == 0, e.g. Cluster) in atoms.info so
    # Cluster.from_ase(cl.to_ase()) round-trips cleanly.
    has_fix_constraint = obj.is_fix is not None and obj.nfix != 0
    excl_fields: set[str] = (
        {"positions"}
        | Box.__pydantic_fields__.keys()
        | Matter.__pydantic_fields__.keys()
    )
    if has_fix_constraint:
        excl_fields.add("is_fix")
    atoms = Atoms(
        numbers=obj.numbers,
        positions=obj.positions,
        pbc=obj.ase_pbc,
        cell=obj.ase_cell,
        info=obj.to_dict(
            exclude_none=True,
            exclude_computed_fields=True,
            exclude_bond_attributes=drop_bonds,
            exclude_energetics=exclude_energetics,
            exclude=excl_fields,
            numpy_ndarray_compatible=True,
            numpy_convert_to_list=False,
        ),
    )
    if has_fix_constraint:
        from ase.constraints import FixAtoms

        atoms.set_constraint(FixAtoms(mask=obj.is_fix))
    return atoms


def _sysgraph_from_igraph[SysT: "SysGraph"](
    cls: type[SysT], graph: IGraph, **kwargs: Any
) -> SysT:
    """Reconstruct a :class:`SysGraph` from an ``igraph.Graph``."""
    dct: dict[str, Any] = {
        k: graph[k] for k in cls.__pydantic_fields__ if k in graph.attributes()
    }
    v_attrs = list(graph.vs.attributes())
    r_keys = [f"positions_{k}" for k in "xyz"]
    missing = [k for k in ["numbers", *r_keys] if k not in v_attrs]
    if missing:
        raise ValueError(
            f"The igraph vertices lack the attributes {missing}; got {v_attrs}."
        )
    dct["numbers"] = np.asarray(graph.vs["numbers"])
    dct["positions"] = np.column_stack(
        [np.asarray(graph.vs[k]) for k in r_keys]
    )
    per_atom = set(AtomTag.__pydantic_fields__) | {"coordination"}
    for k in set(v_attrs) & per_atom:
        vals = graph.vs[k]
        arr = np.asarray(vals)
        if arr.size:
            dct[k] = arr
    pair = np.asarray(graph.get_edgelist(), dtype=int).reshape(-1, 2)
    e_attrs = set(graph.es.attributes())
    attrs: dict[str, np.ndarray] = {}
    for k in e_attrs & {"order", "distance"}:
        vals = graph.es[k]
        arr = np.asarray(vals)
        if arr.size == 0:
            continue
        if arr.dtype == object:
            if not any(v is not None for v in vals):
                continue
        elif np.issubdtype(arr.dtype, np.floating) and np.all(np.isnan(arr)):
            continue
        attrs[k] = arr
    has_pair = graph["_has_pair"] if "_has_pair" in graph.attributes() else True
    if not has_pair and len(pair) == 0:
        dct["pair"] = None
    else:
        dct["pair"] = pair
    dct.update(attrs)
    return cls.from_dict(dct, **kwargs)


def _sysgraph_to_igraph(obj: SysGraph) -> IGraph:
    """Export a :class:`SysGraph` to an ``igraph.Graph``."""
    from igraph import Graph as IGraph

    G = IGraph(n=obj.natoms, edges=_iter_edges(obj.P), directed=False)
    G["_has_pair"] = obj.pair is not None
    G.vs["numbers"] = np.asarray(obj.numbers)
    for i, k in enumerate("xyz"):
        G.vs[f"positions_{k}"] = obj.positions[:, i]
    if obj.coordination is not None:
        G.vs["coordination"] = np.asarray(obj.coordination)
    for k in AtomTag.__pydantic_fields__:
        v = getattr(obj, k)
        if v is not None:
            G.vs[k] = np.asarray(v)
    G.es["source"] = np.asarray(obj.source)
    G.es["target"] = np.asarray(obj.target)
    if obj.distance is not None:
        G.es["distance"] = np.asarray(obj.distance)
    skip_graph_attrs = {
        "numbers",
        "positions",
        "coordination",
        "pair",
        "distance",
        "order",
    } | set(AtomTag.__pydantic_fields__.keys())
    for k in type(obj).__pydantic_fields__:
        if k in skip_graph_attrs:
            continue
        v = getattr(obj, k)
        if v is not None:
            G[k] = v
    return G
