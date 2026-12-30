"""Incremental geometry, adsorption, removal, and desorption helpers."""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import numpy as np
from ase import Atoms
from ase.data import covalent_radii as COV_R
from numpy.typing import ArrayLike

from graphatoms.geometry.bond_list import (
    _apply_pair_overrides,
    _bond_pairs_raw,
    _normalize_pair_overrides,
)
from graphatoms.geometry.inner_outer import check_atoms_is_inner
from graphatoms.geometry.neighbors import (
    SpatialNeighborIndex,
    aabb_mic_candidates,
    displacements_mic,
    mic_pairs_within,
)
from graphatoms.system._tags import (
    _DEFAULT_PARSE_BONDS,
    AtomTag,
    _build_symmetric_csr,
)
from graphatoms.system.atoms import Energetics

if TYPE_CHECKING:
    from graphatoms.system.gas import Gas
    from graphatoms.system.graph import SysGraph


def _safe_uint8_cn(pair: np.ndarray | None, n: int) -> np.ndarray:
    """Compute per-atom coordination numbers and guard ``uint8`` overflow."""
    if pair is None or not pair.size:
        return np.zeros(n, dtype=np.uint8)
    cn = np.bincount(pair.ravel(), minlength=n)
    if cn.size and int(cn.max()) > 255:
        raise ValueError(
            f"Coordination number {int(cn.max())} exceeds uint8 limit (255)."
        )
    return cn.astype(np.uint8)


def _compute_full_is_outer(obj: SysGraph) -> np.ndarray:
    """Compute full ``is_outer`` array (all True when there are no bonds)."""
    if obj.pair is None or not obj.P.size:
        return np.ones(obj.natoms, dtype=bool)
    sym = _build_symmetric_csr(obj.P, obj.natoms)
    return np.logical_not(
        check_atoms_is_inner(
            numbers=obj.numbers,
            geometry=obj.positions,
            adjacency_csr_symmetric=sym,
            cell=obj.ase_cell if obj.is_periodic else None,
            pbc=obj.ase_pbc if obj.is_periodic else None,
        )
    )


def _update_local_geometry[SysT: "SysGraph"](
    obj: SysT,
    new_positions: np.ndarray,
    changed_indices: ArrayLike,
    *,
    parse_bonds: Mapping[str, Any] | None = _DEFAULT_PARSE_BONDS,
    update_is_outer: bool = True,
    exclude_energetics: bool = True,
    deep: bool = False,
    spatial_index: SpatialNeighborIndex | None = None,
) -> SysT:
    """Incrementally update bonds, ``coordination`` and ``is_outer``."""
    n = obj.natoms
    new_pos = np.array(new_positions, dtype=float, copy=True)
    if new_pos.shape != (n, 3):
        raise ValueError(
            f"new_positions must have shape ({n}, 3), got {new_pos.shape}."
        )
    chg = obj.get_index(changed_indices, n)
    if chg.size == 0:
        upd: dict[str, Any] = {"positions": new_pos}
        if exclude_energetics:
            upd |= dict.fromkeys(Energetics.__pydantic_fields__)
        return obj.model_copy(update=upd, deep=deep)

    is_raw = (
        parse_bonds is not None
        and parse_bonds.get("method", "raw") == "raw"
        and not parse_bonds.get("infer_order", False)
    )
    if obj.pair is None or not is_raw or len(chg) * 4 >= n or n <= 32:
        updated = obj.update_geometry(
            new_pos,
            parse_bonds=parse_bonds,
            deep=deep,
            exclude_energetics=exclude_energetics,
            update_is_outer=update_is_outer,
        )
        if parse_bonds is None and obj.is_outer is not None and update_is_outer:
            # update_geometry only re-derives is_outer when bonds are parsed;
            # positions still moved, so refresh it from the kept bond graph.
            new_outer = (
                np.zeros(n, dtype=bool)
                if obj.is_gas
                else _compute_full_is_outer(updated)
            )
            return updated.model_copy(update={"is_outer": new_outer})
        return updated

    assert parse_bonds is not None  # noqa: S101
    cfg = parse_bonds.get("cfg")
    plus = 0.3 if cfg is None else float(cfg.get("plus_factor", 0.3))
    mul = 1.0 if cfg is None else float(cfg.get("multiply_factor", 1.0))
    overrides = _normalize_pair_overrides(
        None if cfg is None else cfg.get("pair_overrides")
    )
    nums = np.asarray(obj.numbers, dtype=int)
    max_cov = float(np.max(COV_R[nums]))
    max_d = 2.0 * max_cov * mul + plus + 1e-6
    if overrides:
        max_d = max(max_d, max(overrides.values()) + 1e-6)
    if not np.isfinite(max_d):
        max_d = 2.0 * max_cov + 5.0
    max_d = max(max_d, 1e-3)

    cell_arr = obj.ase_cell.array if obj.is_periodic else np.zeros((3, 3))
    pbc_arr = (
        np.asarray(obj.ase_pbc, dtype=bool).reshape(3)
        if obj.is_periodic
        else np.zeros(3, dtype=bool)
    )

    in_chg = np.zeros(n, dtype=bool)
    in_chg[chg] = True
    old_pair = obj.P
    old_touches_chg = in_chg[old_pair[:, 0]] | in_chg[old_pair[:, 1]]
    keep_old = ~old_touches_chg
    kept_pair = old_pair[keep_old]
    kept_dist = (
        np.asarray(obj.distance, dtype=np.float32)[keep_old]
        if obj.distance is not None
        else None
    )
    old_incident = old_pair[old_touches_chg]

    can_reuse_spatial = (
        spatial_index is not None
        and spatial_index.natoms == n
        and spatial_index.cutoff >= max_d
        and np.array_equal(spatial_index.pbc, pbc_arr)
        and (
            not obj.is_periodic
            or np.allclose(spatial_index.cell, cell_arr, atol=1e-6, rtol=0.0)
        )
    )
    cand_other: np.ndarray = np.empty(0, dtype=np.intp)
    if not can_reuse_spatial:
        cand_new = aabb_mic_candidates(
            new_pos, new_pos[chg], cell_arr, pbc_arr, max_d
        )
        cand_other = cand_new[~in_chg[cand_new]]

    new_parts: list[np.ndarray] = []
    dist_parts: list[np.ndarray] = []
    need_dist = obj.distance is not None

    # 1) Bonds among changed atoms themselves.
    if len(chg) > 1 or bool(np.any(pbc_arr)):
        cfg_raw = {"plus_factor": plus, "multiply_factor": mul}
        if need_dist:
            cc_pairs, cc_dists = _bond_pairs_raw(
                nums[chg],
                new_pos[chg],
                cell_arr,
                pbc_arr,
                cfg=cfg_raw,
                pair_overrides=overrides,
                return_distances=True,
            )
        else:
            cc_pairs = _bond_pairs_raw(
                nums[chg],
                new_pos[chg],
                cell_arr,
                pbc_arr,
                cfg=cfg_raw,
                pair_overrides=overrides,
                return_distances=False,
            )
            cc_dists = None
        if cc_pairs.size:
            if np.any(cc_pairs[:, 0] == cc_pairs[:, 1]):
                raise RuntimeError(
                    "The `pair` should not contain self-loop bonds."
                )
            g0 = chg[cc_pairs[:, 0]]
            g1 = chg[cc_pairs[:, 1]]
            new_parts.append(
                np.column_stack(
                    [np.minimum(g0, g1), np.maximum(g0, g1)]
                ).astype(np.int32)
            )
            if need_dist and cc_dists is not None:
                dist_parts.append(cc_dists.astype(np.float32))

    # 2) Cross bonds between changed atoms and unchanged neighbours.
    if can_reuse_spatial:
        assert spatial_index is not None  # noqa: S101
        ic_s, jg_s, d_s = spatial_index.tree.query_points(
            new_pos[chg], cutoff=max_d
        )
        if ic_s.size:
            keep_o = ~in_chg[jg_s]
            ic = ic_s[keep_o]
            j_glob = jg_s[keep_o]
            d_co = d_s[keep_o]
            if ic.size:
                z_i = nums[chg[ic]]
                z_j = nums[j_glob]
                deq = (COV_R[z_i] + COV_R[z_j]) * mul + plus
                if overrides:
                    deq = _apply_pair_overrides(deq, z_i, z_j, overrides)
                ok = (d_co > 1e-3) & (d_co < deq)
                if np.any(ok):
                    g0 = chg[ic[ok]]
                    g1 = j_glob[ok]
                    new_parts.append(
                        np.column_stack(
                            [np.minimum(g0, g1), np.maximum(g0, g1)]
                        ).astype(np.int32)
                    )
                    if need_dist:
                        dist_parts.append(d_co[ok].astype(np.float32))
    elif cand_other.size:
        ic, jo, d_co = mic_pairs_within(
            new_pos[chg],
            new_pos[cand_other],
            cell=cell_arr if obj.is_periodic else None,
            pbc=pbc_arr if obj.is_periodic else False,
            cutoff=max_d,
        )
        if ic.size:
            z_i = nums[chg[ic]]
            z_j = nums[cand_other[jo]]
            deq = (COV_R[z_i] + COV_R[z_j]) * mul + plus
            if overrides:
                deq = _apply_pair_overrides(deq, z_i, z_j, overrides)
            ok = (d_co > 1e-3) & (d_co < deq)
            if np.any(ok):
                g0 = chg[ic[ok]]
                g1 = cand_other[jo[ok]]
                new_parts.append(
                    np.column_stack(
                        [np.minimum(g0, g1), np.maximum(g0, g1)]
                    ).astype(np.int32)
                )
                if need_dist:
                    dist_parts.append(d_co[ok].astype(np.float32))

    new_incident = (
        np.vstack(new_parts) if new_parts else np.empty((0, 2), dtype=np.int32)
    )
    all_parts = [p for p in (kept_pair, new_incident) if p.size]
    if all_parts:
        merged_pair = np.vstack(all_parts).astype(np.int32, copy=False)
        key = (merged_pair[:, 0].astype(np.int64) << 32) | merged_pair[
            :, 1
        ].astype(np.int64)
        order = np.argsort(key)
        merged_pair = merged_pair[order]
        merged_dist: np.ndarray | None = None
        if need_dist:
            d_all_parts = []
            if kept_pair.size and kept_dist is not None:
                d_all_parts.append(kept_dist)
            if dist_parts:
                d_all_parts.extend(dist_parts)
            merged_dist = np.concatenate(d_all_parts)[order].astype(
                np.float32, copy=False
            )
    else:
        merged_pair = np.empty((0, 2), dtype=np.int32)
        merged_dist = np.empty(0, dtype=np.float32) if need_dist else None

    dct: dict[str, Any] = {
        "numbers": np.array(obj.numbers, copy=deep) if deep else obj.numbers,
        "positions": new_pos,
        "pair": merged_pair if merged_pair.size else None,
    }
    if merged_dist is not None and merged_pair.size:
        dct["distance"] = merged_dist
    if obj.cell is not None:
        dct["cell"] = np.array(obj.cell, copy=deep) if deep else obj.cell
    if obj.pbc is not None:
        dct["pbc"] = np.array(obj.pbc, copy=deep) if deep else obj.pbc
    for k in AtomTag.__pydantic_fields__:
        val = getattr(obj, k)
        if val is not None:
            dct[k] = np.array(val, copy=deep) if deep else val
    if obj.sticking is not None:
        dct["sticking"] = obj.sticking
    if not exclude_energetics:
        for k in Energetics.__pydantic_fields__:
            val = getattr(obj, k)
            if val is not None:
                dct[k] = (
                    np.array(val, copy=deep)
                    if deep and isinstance(val, np.ndarray)
                    else val
                )
    dct.update(obj._extra_subclass_fields(deep=deep))

    if obj.is_outer is not None and update_is_outer:
        if obj.is_gas:
            dct["is_outer"] = np.zeros(n, dtype=bool)
        else:
            affected_parts = [chg]
            if old_incident.size:
                affected_parts.append(old_incident.ravel().astype(np.intp))
            if new_incident.size:
                affected_parts.append(new_incident.ravel().astype(np.intp))
            io_targets = np.unique(np.concatenate(affected_parts))
            sym = _build_symmetric_csr(merged_pair, n)
            inner_local = check_atoms_is_inner(
                numbers=nums,
                geometry=new_pos,
                adjacency_csr_symmetric=sym,
                cell=cell_arr if obj.is_periodic else None,
                pbc=pbc_arr if obj.is_periodic else None,
                target_indices=io_targets,
            )
            new_outer = np.array(obj.is_outer, dtype=bool, copy=True)
            new_outer[io_targets] = ~inner_local
            dct["is_outer"] = new_outer

    if obj.coordination is not None:
        if obj.is_fix is None:
            raise ValueError("Please provide `is_fix` when updating a Cluster.")
        old_int_cn = (
            np.bincount(old_pair.ravel(), minlength=n).astype(np.int64)
            if old_pair.size
            else np.zeros(n, dtype=np.int64)
        )
        new_int_cn = (
            np.bincount(merged_pair.ravel(), minlength=n).astype(np.int64)
            if merged_pair.size
            else np.zeros(n, dtype=np.int64)
        )
        delta_cn = new_int_cn - old_int_cn
        updated_cn = np.asarray(obj.coordination, dtype=np.int64) + delta_cn
        if updated_cn.size and int(updated_cn.max()) > 255:
            raise ValueError(
                f"Coordination number {int(updated_cn.max())} exceeds "
                "uint8 limit (255)."
            )
        dct["coordination"] = np.maximum(0, updated_cn).astype(np.uint8)

    return type(obj)._build_validated(dct)


def _update_adsorption[SysT: "SysGraph"](
    obj: SysT,
    gas: Atoms | SysGraph,
    *,
    parse_bonds: Mapping[str, Any] | None = _DEFAULT_PARSE_BONDS,
    mark_as_core: bool = False,
    local_update: bool = True,
    deep: bool = True,
    **kwargs: Any,
) -> SysT:
    """Append adsorbate atoms and update bonds/tags."""
    n_old = obj.natoms
    g_nums = np.asarray(gas.numbers, dtype=obj.numbers.dtype).ravel()
    g_pos = np.asarray(gas.positions, dtype=float).reshape(-1, 3)
    n_gas = len(g_nums)
    if n_gas == 0:
        return obj.model_copy(deep=deep)

    new_nums = np.concatenate([obj.numbers, g_nums])
    new_pos = np.vstack([obj.positions, g_pos])
    n_new = n_old + n_gas

    is_raw = (
        local_update
        and obj.pair is not None
        and parse_bonds is not None
        and parse_bonds.get("method", "raw") == "raw"
        and not parse_bonds.get("infer_order", False)
    )
    if is_raw:
        assert parse_bonds is not None  # noqa: S101
        cfg = parse_bonds.get("cfg")
        plus = 0.3 if cfg is None else float(cfg.get("plus_factor", 0.3))
        mul = 1.0 if cfg is None else float(cfg.get("multiply_factor", 1.0))
        overrides = _normalize_pair_overrides(
            None if cfg is None else cfg.get("pair_overrides")
        )
        cell_arr = obj.ase_cell.array if obj.is_periodic else np.zeros((3, 3))
        pbc_arr = (
            np.asarray(obj.ase_pbc, dtype=bool).reshape(3)
            if obj.is_periodic
            else np.zeros(3, dtype=bool)
        )
        need_dist = obj.distance is not None
        max_cov = float(np.max(COV_R[new_nums.astype(int)]))
        max_d = 2.0 * max_cov * mul + plus + 1e-6
        if overrides:
            max_d = max(max_d, max(overrides.values()) + 1e-6)
        if not np.isfinite(max_d):
            max_d = 2.0 * max_cov + 5.0
        max_d = max(max_d, 1e-3)

        new_parts: list[np.ndarray] = []
        dist_parts: list[np.ndarray] = []
        # 1) Adsorbate internal bonds.
        cfg_raw = {"plus_factor": plus, "multiply_factor": mul}
        if need_dist:
            ap, ad = _bond_pairs_raw(
                g_nums.astype(int),
                g_pos,
                cell_arr,
                pbc_arr,
                cfg=cfg_raw,
                pair_overrides=overrides,
                return_distances=True,
            )
        else:
            ap = _bond_pairs_raw(
                g_nums.astype(int),
                g_pos,
                cell_arr,
                pbc_arr,
                cfg=cfg_raw,
                pair_overrides=overrides,
                return_distances=False,
            )
            ad = None
        if ap.size:
            if np.any(ap[:, 0] == ap[:, 1]):
                raise RuntimeError(
                    "The `pair` should not contain self-loop bonds."
                )
            new_parts.append((ap + n_old).astype(np.int32))
            if need_dist and ad is not None:
                dist_parts.append(ad.astype(np.float32))

        # 2) Adsorbate-substrate cross bonds using AABB/MIC pre-filter.
        cand_sub = aabb_mic_candidates(
            np.asarray(obj.positions, dtype=float),
            g_pos,
            cell_arr,
            pbc_arr,
            max_d,
        )
        if cand_sub.size:
            ia, js, d_as = mic_pairs_within(
                g_pos,
                np.asarray(obj.positions, dtype=float)[cand_sub],
                cell=cell_arr if obj.is_periodic else None,
                pbc=pbc_arr if obj.is_periodic else False,
                cutoff=max_d,
            )
            if ia.size:
                z_a = g_nums[ia].astype(int)
                z_s = obj.numbers[cand_sub[js]].astype(int)
                deq = (COV_R[z_a] + COV_R[z_s]) * mul + plus
                if overrides:
                    deq = _apply_pair_overrides(deq, z_a, z_s, overrides)
                ok = (d_as > 1e-3) & (d_as < deq)
                if np.any(ok):
                    sub_g = cand_sub[js[ok]].astype(np.int32)
                    ads_g = (ia[ok] + n_old).astype(np.int32)
                    new_parts.append(np.column_stack([sub_g, ads_g]))
                    if need_dist:
                        dist_parts.append(d_as[ok].astype(np.float32))

        new_incident = (
            np.vstack(new_parts)
            if new_parts
            else np.empty((0, 2), dtype=np.int32)
        )
        old_pair = obj.P
        all_parts = [p for p in (old_pair, new_incident) if p.size]
        if all_parts:
            merged_pair = np.vstack(all_parts).astype(np.int32, copy=False)
            key = (merged_pair[:, 0].astype(np.int64) << 32) | merged_pair[
                :, 1
            ].astype(np.int64)
            order = np.argsort(key)
            merged_pair = merged_pair[order]
            merged_dist: np.ndarray | None = None
            if need_dist:
                d_parts_all = []
                if old_pair.size and obj.distance is not None:
                    d_parts_all.append(
                        np.asarray(obj.distance, dtype=np.float32)
                    )
                if dist_parts:
                    d_parts_all.extend(dist_parts)
                merged_dist = np.concatenate(d_parts_all)[order].astype(
                    np.float32, copy=False
                )
        else:
            merged_pair = np.empty((0, 2), dtype=np.int32)
            merged_dist = np.empty(0, dtype=np.float32) if need_dist else None

        dct_fast: dict[str, Any] = {
            "numbers": new_nums,
            "positions": new_pos,
            "pair": merged_pair if merged_pair.size else None,
        }
        if merged_dist is not None and merged_pair.size:
            dct_fast["distance"] = merged_dist
        if obj.cell is not None:
            dct_fast["cell"] = (
                np.array(obj.cell, copy=deep) if deep else obj.cell
            )
        if obj.pbc is not None:
            dct_fast["pbc"] = np.array(obj.pbc, copy=deep) if deep else obj.pbc
        if obj.is_adsorbate is not None:
            dct_fast["is_adsorbate"] = np.concatenate(
                [obj.is_adsorbate, np.ones(n_gas, dtype=bool)]
            )
        if obj.is_core is not None:
            dct_fast["is_core"] = np.concatenate(
                [
                    obj.is_core,
                    np.full(n_gas, bool(mark_as_core), dtype=bool),
                ]
            )
        if obj.is_fix is not None:
            dct_fast["is_fix"] = np.concatenate(
                [obj.is_fix, np.zeros(n_gas, dtype=bool)]
            )
        if obj.is_outer is not None:
            if obj.is_gas:
                dct_fast["is_outer"] = np.zeros(n_new, dtype=bool)
            else:
                new_outer = np.concatenate(
                    [obj.is_outer, np.ones(n_gas, dtype=bool)]
                )
                if new_incident.size:
                    bound_sub = new_incident[new_incident[:, 0] < n_old, 0]
                    added_atoms = np.arange(n_old, n_new, dtype=np.intp)
                    io_targets = np.unique(
                        np.concatenate([bound_sub.astype(np.intp), added_atoms])
                    )
                    sym = _build_symmetric_csr(merged_pair, n_new)
                    inner_targets = check_atoms_is_inner(
                        numbers=new_nums.astype(int),
                        geometry=new_pos,
                        adjacency_csr_symmetric=sym,
                        cell=cell_arr if obj.is_periodic else None,
                        pbc=pbc_arr if obj.is_periodic else None,
                        target_indices=io_targets,
                    )
                    new_outer[io_targets] = ~inner_targets
                dct_fast["is_outer"] = new_outer
        if obj.coordination is not None:
            if obj.is_fix is None:
                raise ValueError(
                    "Please provide `is_fix` when updating a Cluster."
                )
            delta_inc = (
                np.bincount(new_incident.ravel(), minlength=n_new).astype(
                    np.int64
                )
                if new_incident.size
                else np.zeros(n_new, dtype=np.int64)
            )
            old_cn_ext = np.concatenate(
                [
                    np.asarray(obj.coordination, dtype=np.int64),
                    np.zeros(n_gas, dtype=np.int64),
                ]
            )
            updated_cn = old_cn_ext + delta_inc
            if updated_cn.size and int(updated_cn.max()) > 255:
                raise ValueError(
                    f"Coordination number {int(updated_cn.max())} exceeds "
                    "uint8 limit (255)."
                )
            dct_fast["coordination"] = np.maximum(0, updated_cn).astype(
                np.uint8
            )
        if obj.sticking is not None:
            dct_fast["sticking"] = obj.sticking
        extra_fast = obj._extra_subclass_fields(deep=deep)
        # Composition changed: drop stale species-specific overrides.
        extra_fast.pop("symmetry_number", None)
        extra_fast.pop("spin", None)
        dct_fast.update(extra_fast)
        return type(obj)._build_validated(dct_fast)

    # Full fallback path (local_update=False or non-raw / None parse_bonds)
    dct: dict[str, Any] = {
        "numbers": new_nums,
        "positions": new_pos,
        "cell": obj.cell,
        "pbc": obj.pbc,
    }
    if obj.pair is not None:
        dct["pair"] = np.array(obj.pair, copy=deep)
        if obj.distance is not None:
            dct["distance"] = np.array(obj.distance, copy=deep)
    if obj.coordination is not None:
        cn = np.zeros(n_gas, dtype=int)
        dct["coordination"] = np.append(obj.coordination, cn)
    if obj.is_adsorbate is not None:
        dct["is_adsorbate"] = np.append(
            obj.is_adsorbate, np.ones(n_gas, dtype=bool)
        )
    if obj.is_outer is not None:
        gas_outer = (
            np.zeros(n_gas, dtype=bool)
            if obj.is_gas
            else np.ones(n_gas, dtype=bool)
        )
        dct["is_outer"] = np.append(obj.is_outer, gas_outer)
    if obj.is_core is not None:
        dct["is_core"] = np.append(
            obj.is_core, np.full(n_gas, bool(mark_as_core), dtype=bool)
        )
    if obj.is_fix is not None:
        dct["is_fix"] = np.append(obj.is_fix, np.zeros(n_gas, dtype=bool))
    if obj.sticking is not None:
        dct["sticking"] = obj.sticking
    extra_fb = obj._extra_subclass_fields(deep=deep)
    extra_fb.pop("symmetry_number", None)
    extra_fb.pop("spin", None)
    dct.update(extra_fb)

    if parse_bonds is None:
        return type(obj).from_dict(dct, parse_bonds=None)

    built = type(obj).from_dict(dct, parse_bonds=None)
    if obj.distance is not None and built.distance is None:
        built = built.model_copy(update={"distance": np.empty(0, "float32")})
    return built.update_geometry(
        built.positions,
        parse_bonds=parse_bonds,
        deep=deep,
        **kwargs,
    )


def _remove_atoms[SysT: "SysGraph"](
    obj: SysT,
    indices_or_mask: ArrayLike,
    *,
    local_update: bool = True,
    update_is_outer: bool = True,
    exclude_energetics: bool = True,
    deep: bool = False,
) -> SysT:
    """Remove atoms, re-index remaining bonds and refresh tags."""
    n = obj.natoms
    rem_idx = obj.get_index(indices_or_mask, n)
    if rem_idx.size == 0:
        return obj.model_copy(deep=deep)
    if rem_idx.size >= n:
        raise ValueError("Cannot remove all atoms from a SysGraph.")
    rem_mask = np.zeros(n, dtype=bool)
    rem_mask[rem_idx] = True
    keep_idx = np.flatnonzero(~rem_mask)
    n_new = len(keep_idx)

    old_to_new = np.full(n, -1, dtype=np.int32)
    old_to_new[keep_idx] = np.arange(n_new, dtype=np.int32)

    new_pair: np.ndarray | None = None
    new_dist: np.ndarray | None = None
    touched_new: np.ndarray = np.empty(0, dtype=np.intp)
    broken_counts = np.zeros(n_new, dtype=np.int64)
    if obj.pair is not None and obj.P.size:
        pair = obj.P
        u_new = old_to_new[pair[:, 0]]
        v_new = old_to_new[pair[:, 1]]
        keep_e = (u_new >= 0) & (v_new >= 0)
        broken = (u_new >= 0) ^ (v_new >= 0)
        if np.any(broken):
            surv_endpoints = np.where(
                u_new[broken] >= 0, u_new[broken], v_new[broken]
            ).astype(np.intp)
            broken_counts = np.bincount(surv_endpoints, minlength=n_new).astype(
                np.int64
            )
            touched_new = np.unique(surv_endpoints)
        if np.any(keep_e):
            new_pair = np.column_stack([u_new[keep_e], v_new[keep_e]]).astype(
                np.int32
            )
            if obj.distance is not None:
                new_dist = np.asarray(obj.distance, dtype=np.float32)[keep_e]
        else:
            new_pair = np.empty((0, 2), dtype=np.int32)
            if obj.distance is not None:
                new_dist = np.empty(0, dtype=np.float32)

    new_nums = np.asarray(obj.numbers)[keep_idx]
    new_pos = np.asarray(obj.positions, dtype=float)[keep_idx]
    dct: dict[str, Any] = {
        "numbers": np.array(new_nums, copy=True),
        "positions": np.array(new_pos, copy=True),
        "pair": new_pair if new_pair is not None and new_pair.size else None,
    }
    if new_dist is not None and new_pair is not None and new_pair.size:
        dct["distance"] = new_dist
    if obj.cell is not None:
        dct["cell"] = np.array(obj.cell, copy=deep) if deep else obj.cell
    if obj.pbc is not None:
        dct["pbc"] = np.array(obj.pbc, copy=deep) if deep else obj.pbc
    for k in AtomTag.__pydantic_fields__:
        val = getattr(obj, k)
        if val is not None:
            dct[k] = np.array(np.asarray(val)[keep_idx], copy=True)
    if obj.sticking is not None:
        dct["sticking"] = obj.sticking
    if not exclude_energetics:
        for k in Energetics.__pydantic_fields__:
            val = getattr(obj, k)
            if val is not None:
                dct[k] = (
                    np.array(val, copy=deep)
                    if deep and isinstance(val, np.ndarray)
                    else val
                )
    extra_rem = obj._extra_subclass_fields(deep=deep)
    extra_rem.pop("symmetry_number", None)
    extra_rem.pop("spin", None)
    dct.update(extra_rem)

    # Enforce AtomTag invariants before fast model_construct.
    is_fix_new = dct.get("is_fix")
    is_core_new = dct.get("is_core")
    if is_core_new is not None and is_fix_new is not None:
        both = np.flatnonzero(is_core_new & is_fix_new)
        if both.size:
            raise ValueError(
                "Core atoms cannot be fixed, but atoms "
                f"{both.tolist()} are in both `is_core` and `is_fix`."
            )
    if is_fix_new is not None and n_new and int(np.sum(is_fix_new)) == n_new:
        raise ValueError("All atoms are fixed.")

    if obj.is_outer is not None and update_is_outer:
        if obj.is_gas:
            dct["is_outer"] = np.zeros(n_new, dtype=bool)
        else:
            p_arr = (
                new_pair
                if new_pair is not None
                else np.empty((0, 2), dtype=np.int32)
            )
            cell_arr = (
                obj.ase_cell.array if obj.is_periodic else np.zeros((3, 3))
            )
            pbc_arr = (
                np.asarray(obj.ase_pbc, dtype=bool).reshape(3)
                if obj.is_periodic
                else np.zeros(3, dtype=bool)
            )
            if local_update:
                if touched_new.size:
                    sym = _build_symmetric_csr(p_arr, n_new)
                    inner_t = check_atoms_is_inner(
                        numbers=new_nums.astype(int),
                        geometry=new_pos,
                        adjacency_csr_symmetric=sym,
                        cell=cell_arr if obj.is_periodic else None,
                        pbc=pbc_arr if obj.is_periodic else None,
                        target_indices=touched_new,
                    )
                    dct["is_outer"][touched_new] = ~inner_t
            else:
                if p_arr.size:
                    sym = _build_symmetric_csr(p_arr, n_new)
                    inner_all = check_atoms_is_inner(
                        numbers=new_nums.astype(int),
                        geometry=new_pos,
                        adjacency_csr_symmetric=sym,
                        cell=cell_arr if obj.is_periodic else None,
                        pbc=pbc_arr if obj.is_periodic else None,
                    )
                    dct["is_outer"] = ~inner_all
                else:
                    dct["is_outer"] = np.ones(n_new, dtype=bool)

    if obj.coordination is not None:
        # Decrement stored coordination by exact number of broken bonds per
        # surviving atom so both unfixed boundary atoms (which carry external
        # parent-system CN) and fixed atoms stay physically consistent.
        old_cn = np.asarray(obj.coordination, dtype=np.int64)[keep_idx]
        cn_arr = np.maximum(0, old_cn - broken_counts).astype(np.uint8)
        dct["coordination"] = cn_arr

    return type(obj)._build_validated(dct)


def _unwrap_fragment_positions(
    positions: np.ndarray,
    sub_pair: np.ndarray | None,
    cell: Any,
    pbc: np.ndarray,
) -> np.ndarray:
    """MIC-unwrap a detached periodic fragment before dropping cell/pbc."""
    n = len(positions)
    if n <= 1:
        return positions.copy()
    out = positions.copy()
    adj: list[list[int]] = [[] for _ in range(n)]
    if sub_pair is not None and sub_pair.size:
        for u, v in sub_pair.tolist():
            adj[int(u)].append(int(v))
            adj[int(v)].append(int(u))
    visited = np.zeros(n, dtype=bool)
    visited[0] = True
    queue = deque([0])
    while queue:
        u = queue.popleft()
        for v in adj[u]:
            if visited[v]:
                continue
            visited[v] = True
            delta = displacements_mic(
                positions[v] - positions[u],
                cell,
                pbc,
            )
            out[v] = out[u] + delta
            queue.append(v)
    for idx in range(1, n):
        if not visited[idx]:
            delta = displacements_mic(
                positions[idx] - out[0],
                cell,
                pbc,
            )
            out[idx] = out[0] + delta
    return out


def _split_desorbed_gas[SysT: "SysGraph"](
    obj: SysT,
    *,
    require_adsorbate_tag: bool = False,
    sticking: float = 1.0,
) -> tuple[SysT, list[tuple[np.ndarray, Gas]]]:
    """Detect detached gas fragments disconnected from the main body."""
    from graphatoms.system.gas import Gas

    comps = obj.split_fragments()
    if len(comps) <= 1:
        return obj, []

    detached_comps: list[np.ndarray] = []
    if require_adsorbate_tag:
        if obj.is_adsorbate is None:
            return obj, []
        ads_mask = np.asarray(obj.is_adsorbate, dtype=bool)
        for comp in comps:
            if bool(np.all(ads_mask[comp])):
                detached_comps.append(comp)
    else:
        detached_comps = list(comps[1:])

    if not detached_comps:
        return obj, []

    detached_all = np.concatenate(detached_comps)
    if len(detached_all) >= obj.natoms:
        return obj, []

    gases: list[tuple[np.ndarray, Gas]] = []
    for comp in detached_comps:
        comp_sorted = np.sort(comp)
        sub_map = np.full(obj.natoms, -1, dtype=np.int32)
        sub_map[comp_sorted] = np.arange(len(comp_sorted), dtype=np.int32)
        sub_pair = None
        if obj.pair is not None and obj.P.size:
            u = sub_map[obj.P[:, 0]]
            v = sub_map[obj.P[:, 1]]
            keep = (u >= 0) & (v >= 0)
            if np.any(keep):
                sub_pair = np.column_stack([u[keep], v[keep]]).astype(np.int32)
        comp_pos = np.asarray(obj.positions, dtype=float)[comp_sorted]
        if obj.is_periodic and len(comp_sorted) > 1:
            comp_pos = _unwrap_fragment_positions(
                comp_pos, sub_pair, obj.ase_cell.array, obj.ase_pbc
            )
        gas_dct: dict[str, Any] = {
            "numbers": np.asarray(obj.numbers)[comp_sorted],
            "positions": comp_pos,
            "sticking": float(sticking),
        }
        if sub_pair is not None:
            gas_dct["pair"] = sub_pair
        gases.append((comp_sorted, Gas.model_validate(gas_dct)))

    remaining = obj.remove_atoms(detached_all, local_update=True)
    return remaining, gases


def _update_geometry[SysT: "SysGraph"](
    obj: SysT,
    new_positions: np.ndarray,
    *,
    sysgraph_cls: type[SysGraph],
    parse_bonds: Mapping[str, Any] | None = _DEFAULT_PARSE_BONDS,
    deep: bool = True,
    exclude_energetics: bool = True,
    update_is_outer: bool = True,
) -> SysT:
    """Return a copy with new positions and a re-derived bond graph."""
    dct: dict[str, Any] = {
        "numbers": np.array(obj.numbers, copy=deep),
        "positions": np.array(new_positions, dtype=float, copy=True),
    }
    if obj.cell is not None:
        dct["cell"] = np.array(obj.cell, copy=deep)
    if obj.pbc is not None:
        dct["pbc"] = np.array(obj.pbc, copy=deep)
    for k in AtomTag.__pydantic_fields__:
        val = getattr(obj, k)
        if val is not None:
            dct[k] = np.array(val, copy=deep)
    if obj.sticking is not None:
        dct["sticking"] = obj.sticking
    if not exclude_energetics:
        for k in Energetics.__pydantic_fields__:
            val = getattr(obj, k)
            if val is not None:
                dct[k] = (
                    np.array(val, copy=deep)
                    if isinstance(val, np.ndarray)
                    else val
                )
    dct.update(obj._extra_subclass_fields(deep=deep))
    new_base = sysgraph_cls.from_dict(dct, parse_bonds=parse_bonds)
    if obj.distance is not None and new_base.pair is not None:
        dct["distance"] = new_base.get_bond_distance_from_positions()
    if new_base.pair is not None:
        dct["pair"] = new_base.pair
    if obj.is_outer is not None and parse_bonds is not None and update_is_outer:
        dct["is_outer"] = (
            np.zeros(obj.natoms, dtype=bool)
            if obj.is_gas
            else _compute_full_is_outer(new_base)
        )
    if obj.coordination is not None:
        if obj.is_fix is None:
            raise ValueError("Please provide `is_fix` when updating a Cluster.")
        n = obj.natoms
        old_int_cn = (
            np.bincount(obj.P.ravel(), minlength=n).astype(np.int64)
            if (obj.pair is not None and obj.P.size)
            else np.zeros(n, dtype=np.int64)
        )
        new_int_cn = (
            np.bincount(new_base.P.ravel(), minlength=n).astype(np.int64)
            if (new_base.pair is not None and new_base.P.size)
            else np.zeros(n, dtype=np.int64)
        )
        updated_cn = np.asarray(obj.coordination, dtype=np.int64) + (
            new_int_cn - old_int_cn
        )
        if updated_cn.size and int(updated_cn.max()) > 255:
            raise ValueError(
                f"Coordination number {int(updated_cn.max())} exceeds "
                "uint8 limit (255)."
            )
        if updated_cn.size and int(updated_cn.min()) < 0:
            raise ValueError(
                "Updated coordination became negative "
                f"({int(updated_cn.min())}); the stored `coordination` is "
                "inconsistent with the bond graph."
            )
        dct["coordination"] = updated_cn.astype(np.uint8)
    return type(obj).from_dict(dct)
