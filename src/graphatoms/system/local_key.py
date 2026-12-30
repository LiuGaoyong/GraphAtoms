"""Local adsorption bond-graph canonical keys and marked-core orbit keys.

Designed as a lightweight entry point: importing this module loads only
``numpy``, ``ase.data.covalent_radii`` and pure-array helpers without pulling
in Pydantic, pymatgen, RDKit, pandas, PyArrow or networkx.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, overload

import numpy as np

from graphatoms.system._canonical import (
    canonical_key,
    canonical_key_from_arrays,
    canonical_key_nauty,
)
from graphatoms.system._local_bonds import (
    _bond_pairs_general,
    _canonical_digest,
    _count_ads_components,
    _expand_is_adsorbate_masks,
    _extract_arrays,
    _extract_raw_cfg,
    _fast_ads_and_cross_bonds,
    _mic_pair_distances,
    _mic_vectors,
    _resolve_adsorbate_mask,
    _strip_to_atoms,
    _wl_hashes_and_ranks,
)
from graphatoms.geometry._neighbors_builtin import _torus_median_shift
from graphatoms.system._substrate_ref import SubstrateReference

if TYPE_CHECKING:
    from ase import Atoms

    from graphatoms.system.graph import SysGraph

__all__ = [
    "LocalAdsorptionMotif",
    "SubstrateReconstructionReport",
    "SubstrateReference",
    "detect_substrate_reconstruction",
    "local_adsorption_key",
    "local_adsorption_keys",
    "marked_core_key",
    "rigid_substrate_bliss_key",
]

_WL_STRIDE = 10_000
_CN_STRIDE = 200
_ADS_OFFSET = 500_000_000
_HBOND_COLOR = 1_000_000_000
_CORE_OFFSET = 100_000_000
_HBOND_ELEMENTS = frozenset({7, 8, 9})


@dataclass(frozen=True, slots=True)
class SubstrateReconstructionReport:
    """Report comparing current substrate bonds/positions to a reference.

    Attributes:
        reconstructed: ``True`` if any substrate-substrate bond broke/formed
            or any substrate atom displaced beyond ``disp_threshold``.
        broken_bonds: Sorted ``(u, v)`` substrate bonds (global atom indices)
            present in ``reference`` but absent in ``atoms``.
        formed_bonds: Sorted ``(u, v)`` substrate bonds (global atom indices)
            absent in ``reference`` but present in ``atoms``.
        max_displacement: Maximum per-atom substrate MIC displacement (A).
        displaced_atoms: Sorted global indices of substrate atoms displaced
            by more than ``disp_threshold``.
        cn_changed_atoms: Sorted global indices of substrate atoms whose
            substrate-substrate coordination number changed relative to
            ``reference``.
    """

    reconstructed: bool
    broken_bonds: tuple[tuple[int, int], ...]
    formed_bonds: tuple[tuple[int, int], ...]
    max_displacement: float
    displaced_atoms: tuple[int, ...]
    cn_changed_atoms: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class LocalAdsorptionMotif:
    """Structured local adsorption motif returned with ``return_details=True``.

    Attributes:
        key: 32-character hexadecimal canonical key of the local motif graph.
        binding_ads: Sorted adsorbate atom indices covalently bound to the
            substrate.
        binding_sub: Sorted substrate atom indices covalently bound to the
            adsorbate.
        hbond_pairs: Sorted ``(h_atom, acceptor_atom)`` hydrogen-bond pairs.
        n_ads_components: Number of connected components among adsorbate
            atoms (``> 1`` indicates dissociation or multi-adsorbate state).
        is_desorbed: ``True`` when the adsorbate has no covalent or
            substrate-bridging hydrogen bonds to the substrate.
        inter_adsorbate_hbonds: Sorted ``(h_atom, acceptor_atom)`` H-bond
            pairs connecting two distinct adsorbate covalent components.
        substrate_reconstructed: ``True``/``False`` when
            ``detect_reconstruction=True`` and ``reference`` is given, else
            ``None``.
        reconstruction_report: Detailed :class:`SubstrateReconstructionReport`
            when ``detect_reconstruction=True`` and ``reference`` is given,
            else ``None``.
    """

    key: str
    binding_ads: tuple[int, ...]
    binding_sub: tuple[int, ...]
    hbond_pairs: tuple[tuple[int, int], ...]
    n_ads_components: int
    is_desorbed: bool
    inter_adsorbate_hbonds: tuple[tuple[int, int], ...] = ()
    substrate_reconstructed: bool | None = None
    reconstruction_report: SubstrateReconstructionReport | None = None


def _ads_component_ids(
    ads_indices: np.ndarray, ads_pairs: np.ndarray
) -> dict[int, int]:
    """Return ``{global_atom_id: component_id}`` among adsorbate atoms."""
    n_ads = len(ads_indices)
    if n_ads == 0:
        return {}
    idx_map = {int(a): i for i, a in enumerate(ads_indices.tolist())}
    parent = list(range(n_ads))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    if ads_pairs.size:
        for u, v in ads_pairs.tolist():
            ru = _find(idx_map[int(u)])
            rv = _find(idx_map[int(v)])
            if ru != rv:
                parent[rv] = ru
    return {int(a): _find(i) for i, a in enumerate(ads_indices.tolist())}


def detect_substrate_reconstruction(
    atoms: Atoms | SysGraph,
    reference: SubstrateReference | Atoms | SysGraph,
    *,
    is_adsorbate: np.ndarray
    | Sequence[bool]
    | Sequence[int]
    | int
    | None = None,
    disp_threshold: float = 0.5,
    parse_bonds: Mapping[str, Any] | None = None,
    pair_overrides: Mapping[tuple[int, int], float] | None = None,
) -> SubstrateReconstructionReport:
    """Detect substrate bond rearrangement or large atomic displacements.

    Compares the substrate atoms in ``atoms`` against ``reference`` under the
    minimum-image convention (accounting for global translations and atom
    reordering) and reports broken/formed substrate-substrate bonds, atoms
    displaced beyond ``disp_threshold``, and atoms with altered substrate
    coordination numbers.
    """
    if not np.isfinite(disp_threshold) or float(disp_threshold) < 0.0:
        raise ValueError(
            f"disp_threshold must be finite >= 0, got {disp_threshold!r}."
        )
    ref_obj = (
        reference
        if isinstance(reference, SubstrateReference)
        else SubstrateReference.from_substrate(
            reference,
            parse_bonds=parse_bonds,
            pair_overrides=pair_overrides,
        )
    )
    if (
        is_adsorbate is None
        and getattr(atoms, "is_adsorbate", None) is None
        and not (
            isinstance(getattr(atoms, "info", None), Mapping)
            and "n_substrate" in getattr(atoms, "info", {})
        )
        and len(atoms) == len(ref_obj.numbers)
    ):
        ads_mask = np.zeros(len(atoms), dtype=bool)
    else:
        ads_mask = _resolve_adsorbate_mask(atoms, is_adsorbate)
    numbers, positions, cell, pbc = _extract_arrays(atoms)
    sub_indices = np.flatnonzero(~ads_mask)
    if len(sub_indices) == 0:
        return SubstrateReconstructionReport(
            reconstructed=False,
            broken_bonds=(),
            formed_bonds=(),
            max_displacement=0.0,
            displaced_atoms=(),
            cn_changed_atoms=(),
        )
    sub_nums = numbers[sub_indices]
    sub_pos = positions[sub_indices]
    mapped, _, _ = ref_obj._map_indices_with_disp(sub_nums, sub_pos)

    ref_pos_matched = ref_obj.positions[mapped]
    periodic = bool(np.any(pbc & np.any(cell != 0.0, axis=1)))
    if periodic:
        full_c, inv_c, ortho_c, svec_c, sreach_c, hh_c = (
            ref_obj._get_cell_info()
            if ref_obj.matches_cell(cell, pbc)
            else (None, None, None, None, 0.0, 0.0)
        )
        # Remove periodic torus-median translation (exact across +-L/2 wraps
        # and resistant to up to 50% reconstructed outliers) before measuring
        # per-atom reconstruction displacements.
        raw_diff = sub_pos - ref_pos_matched
        med_shift = _torus_median_shift(
            raw_diff,
            cell,
            pbc,
            full=full_c,
            inv_full=inv_c,
        )
        _, disp = _mic_vectors(
            raw_diff - med_shift,
            cell,
            pbc,
            full=full_c,
            inv_full=inv_c,
            is_ortho=ortho_c,
            shift_vecs=svec_c,
            shift_reach=sreach_c,
            half_h_min=hh_c,
        )
    else:
        # Align non-periodic clusters rigidly by Kabsch before measuring
        # internal displacements.
        c_cur = sub_pos - sub_pos.mean(axis=0)
        c_ref = ref_pos_matched - ref_pos_matched.mean(axis=0)
        if len(sub_pos) >= 3:
            u_m, _, vt_m = np.linalg.svd(c_cur.T @ c_ref)
            rot = vt_m.T @ u_m.T
            if np.linalg.det(rot) < 0.0:
                vt_m[-1, :] *= -1.0
                rot = vt_m.T @ u_m.T
            c_cur = c_cur @ rot.T
        disp = np.linalg.norm(c_cur - c_ref, axis=1)

    max_disp = float(np.max(disp)) if disp.size else 0.0
    displaced = tuple(
        sorted(
            int(sub_indices[i])
            for i in np.flatnonzero(disp > float(disp_threshold)).tolist()
        )
    )

    ref_global_pairs = _clean_substrate_global_pairs(
        sub_indices=sub_indices,
        numbers=numbers,
        positions=positions,
        cell=cell,
        pbc=pbc,
        ref_obj=ref_obj,
        mapped=mapped,
        sub_pairs_local=None,
        parse_bonds=parse_bonds,
        pair_overrides=pair_overrides,
    )
    actual_local_pairs = _bond_pairs_general(
        sub_nums,
        sub_pos,
        cell,
        pbc,
        parse_bonds=parse_bonds,
        pair_overrides=pair_overrides,
        return_distances=False,
    )
    if actual_local_pairs.size:
        u_a = sub_indices[actual_local_pairs[:, 0]]
        v_a = sub_indices[actual_local_pairs[:, 1]]
        actual_set = {
            (int(min(a, b)), int(max(a, b)))
            for a, b in zip(u_a.tolist(), v_a.tolist(), strict=True)
        }
    else:
        actual_set = set()
    ref_set = {
        (int(min(a, b)), int(max(a, b))) for a, b in ref_global_pairs.tolist()
    }
    broken = tuple(sorted(ref_set - actual_set))
    formed = tuple(sorted(actual_set - ref_set))

    actual_cn = (
        np.bincount(actual_local_pairs.ravel(), minlength=len(sub_indices))
        if actual_local_pairs.size
        else np.zeros(len(sub_indices), dtype=np.int64)
    )
    if ref_obj.matches_bond_rule(
        parse_bonds=parse_bonds, pair_overrides=pair_overrides
    ):
        ref_cn = ref_obj.cn0[mapped]
    elif ref_global_pairs.size:
        sub_g2l = np.full(len(numbers), -1, dtype=np.int64)
        sub_g2l[sub_indices] = np.arange(len(sub_indices), dtype=np.int64)
        ref_cn = np.bincount(
            sub_g2l[ref_global_pairs.ravel()], minlength=len(sub_indices)
        ).astype(np.int64)
    else:
        ref_cn = np.zeros(len(sub_indices), dtype=np.int64)
    cn_changed = tuple(
        sorted(
            int(sub_indices[i])
            for i in np.flatnonzero(actual_cn != ref_cn).tolist()
        )
    )
    reconstructed = bool(broken or formed or displaced)
    return SubstrateReconstructionReport(
        reconstructed=reconstructed,
        broken_bonds=broken,
        formed_bonds=formed,
        max_displacement=max_disp,
        displaced_atoms=displaced,
        cn_changed_atoms=cn_changed,
    )


def _compute_color_strides(
    numbers: np.ndarray,
    cn_lookup: np.ndarray,
    wl_lookup: np.ndarray,
    deg_loc: np.ndarray,
) -> tuple[int, int, int, int]:
    """Return ``(cn_stride, wl_stride, ads_offset, hbond_color)``.

    Keeps the v4.1.0 constants whenever all values stay within their safe
    collision-free bounds, and expands strides dynamically for exotic graphs
    with very high coordination or >50 000 distinct WL classes.
    """
    max_z = int(np.max(numbers)) if numbers.size else 0
    max_cn = int(np.max(cn_lookup)) if cn_lookup.size else 0
    max_wl = int(np.max(wl_lookup)) if wl_lookup.size else 0
    max_deg = int(np.max(deg_loc)) if deg_loc.size else 0
    if (
        max_z < _CN_STRIDE
        and max_cn * _CN_STRIDE + max_z < _WL_STRIDE
        and max_wl * _WL_STRIDE + max_cn * _CN_STRIDE + max_z < _ADS_OFFSET
        and _ADS_OFFSET + max_deg * _CN_STRIDE + max_z < _HBOND_COLOR
    ):
        return _CN_STRIDE, _WL_STRIDE, _ADS_OFFSET, _HBOND_COLOR
    cn_stride = max(_CN_STRIDE, max_z + 1)
    wl_stride = max(_WL_STRIDE, cn_stride * (max_cn + 1))
    max_sub_color = wl_stride * (max_wl + 1)
    ads_offset = max(_ADS_OFFSET, max_sub_color + 1)
    hbond_color = max(_HBOND_COLOR, ads_offset + cn_stride * (max_deg + 1) + 1)
    return cn_stride, wl_stride, ads_offset, hbond_color


def _clean_substrate_global_pairs(
    *,
    sub_indices: np.ndarray,
    numbers: np.ndarray,
    positions: np.ndarray,
    cell: np.ndarray,
    pbc: np.ndarray,
    ref_obj: SubstrateReference | None,
    mapped: np.ndarray | None,
    sub_pairs_local: np.ndarray | None,
    parse_bonds: Mapping[str, Any] | None,
    pair_overrides: Mapping[tuple[int, int], float] | None,
) -> np.ndarray:
    """Return clean-substrate edges in the current frame's global IDs."""
    if len(sub_indices) == 0:
        return np.empty((0, 2), dtype=np.int32)
    if ref_obj is not None and mapped is not None:
        if ref_obj.pairs0 is not None and ref_obj.matches_bond_rule(
            parse_bonds=parse_bonds, pair_overrides=pair_overrides
        ):
            ref_pairs_local = ref_obj.pairs0
        else:
            ref_cell = (
                ref_obj.cell
                if ref_obj.cell is not None
                else np.zeros((3, 3), dtype=float)
            )
            ref_pbc = (
                ref_obj.pbc
                if ref_obj.cell is not None
                else np.zeros(3, dtype=bool)
            )
            ref_pairs_local = _bond_pairs_general(
                ref_obj.numbers,
                ref_obj.positions,
                ref_cell,
                ref_pbc,
                parse_bonds=parse_bonds,
                pair_overrides=pair_overrides,
                return_distances=False,
            )
        if ref_pairs_local.size == 0:
            return np.empty((0, 2), dtype=np.int32)
        inv_map = np.empty(len(sub_indices), dtype=np.int32)
        inv_map[mapped] = sub_indices.astype(np.int32)
        u = inv_map[ref_pairs_local[:, 0]]
        v = inv_map[ref_pairs_local[:, 1]]
        return np.column_stack([np.minimum(u, v), np.maximum(u, v)]).astype(
            np.int32
        )
    if sub_pairs_local is None:
        sub_pairs_local = _bond_pairs_general(
            numbers[sub_indices],
            positions[sub_indices],
            cell,
            pbc,
            parse_bonds=parse_bonds,
            pair_overrides=pair_overrides,
            return_distances=False,
        )
    if sub_pairs_local.size == 0:
        return np.empty((0, 2), dtype=np.int32)
    u = sub_indices[sub_pairs_local[:, 0]].astype(np.int32)
    v = sub_indices[sub_pairs_local[:, 1]].astype(np.int32)
    return np.column_stack([np.minimum(u, v), np.maximum(u, v)]).astype(
        np.int32
    )


@overload
def local_adsorption_key(
    atoms: Atoms | SysGraph,
    *,
    is_adsorbate: np.ndarray
    | Sequence[bool]
    | Sequence[int]
    | int
    | None = None,
    reference: SubstrateReference | Atoms | SysGraph | None = None,
    substrate_color: Literal["wl", "cn", "element"] = "wl",
    substrate_topology: Literal["none", "binding", "shell"] = "none",
    substrate_bonds: Literal["reference", "actual"] = "reference",
    topology_include_hbond_acceptors: bool = False,
    include_hbonds: bool = True,
    distinguish_inter_adsorbate_hbond: bool = False,
    hbond_range: tuple[float, float] = (1.25, 2.20),
    hbond_min_angle: float | None = None,
    detect_reconstruction: bool = False,
    reconstruction_disp_threshold: float = 0.5,
    parse_bonds: Mapping[str, Any] | None = None,
    pair_overrides: Mapping[tuple[int, int], float] | None = None,
    method: Literal["bliss", "nauty", "wl"] = "bliss",
    return_details: Literal[False] = False,
) -> str: ...


@overload
def local_adsorption_key(
    atoms: Atoms | SysGraph,
    *,
    is_adsorbate: np.ndarray
    | Sequence[bool]
    | Sequence[int]
    | int
    | None = None,
    reference: SubstrateReference | Atoms | SysGraph | None = None,
    substrate_color: Literal["wl", "cn", "element"] = "wl",
    substrate_topology: Literal["none", "binding", "shell"] = "none",
    substrate_bonds: Literal["reference", "actual"] = "reference",
    topology_include_hbond_acceptors: bool = False,
    include_hbonds: bool = True,
    distinguish_inter_adsorbate_hbond: bool = False,
    hbond_range: tuple[float, float] = (1.25, 2.20),
    hbond_min_angle: float | None = None,
    detect_reconstruction: bool = False,
    reconstruction_disp_threshold: float = 0.5,
    parse_bonds: Mapping[str, Any] | None = None,
    pair_overrides: Mapping[tuple[int, int], float] | None = None,
    method: Literal["bliss", "nauty", "wl"] = "bliss",
    return_details: Literal[True],
) -> LocalAdsorptionMotif: ...


def local_adsorption_key(
    atoms: Atoms | SysGraph,
    *,
    is_adsorbate: np.ndarray
    | Sequence[bool]
    | Sequence[int]
    | int
    | None = None,
    reference: SubstrateReference | Atoms | SysGraph | None = None,
    substrate_color: Literal["wl", "cn", "element"] = "wl",
    substrate_topology: Literal["none", "binding", "shell"] = "none",
    substrate_bonds: Literal["reference", "actual"] = "reference",
    topology_include_hbond_acceptors: bool = False,
    include_hbonds: bool = True,
    distinguish_inter_adsorbate_hbond: bool = False,
    hbond_range: tuple[float, float] = (1.25, 2.20),
    hbond_min_angle: float | None = None,
    detect_reconstruction: bool = False,
    reconstruction_disp_threshold: float = 0.5,
    parse_bonds: Mapping[str, Any] | None = None,
    pair_overrides: Mapping[tuple[int, int], float] | None = None,
    method: Literal["bliss", "nauty", "wl"] = "bliss",
    return_details: bool = False,
) -> str | LocalAdsorptionMotif:
    """Compute the canonical key or motif of the local adsorption graph.

    By default (``substrate_topology="none"``), the local graph keeps all
    adsorbate atoms together with the substrate atoms directly interacting
    with them and omits substrate-substrate edges so substrate bond-length
    fluctuations cannot alter the key.

    Setting ``substrate_topology="binding"`` adds the clean-substrate edges
    among binding substrate atoms (distinguishing adjacent vs separated
    co-adsorbates), and ``substrate_topology="shell"`` additionally includes
    the 1-hop clean-substrate neighbourhood of the binding atoms (topologically
    distinguishing fcc vs hcp hollow sites on close-packed surfaces while
    remaining immune to substrate relaxation jitter when ``reference`` is
    supplied).

    Args:
        atoms: Relaxed adsorption structure (``ase.Atoms`` or ``SysGraph``).
        is_adsorbate: Boolean mask of length ``N``, integer ``n_substrate``, or
            sequence of adsorbate atom indices.
        reference: Clean substrate (``SubstrateReference``, ``Atoms``, or
            ``SysGraph``).
        substrate_color: ``"wl"`` (default), ``"cn"``, or ``"element"``.
        substrate_topology: Clean-substrate edge context added to the local
            motif: ``"none"`` (default, v4.1.0 compatible), ``"binding"``, or
            ``"shell"``.
        substrate_bonds: Source of substrate-substrate edges when
            ``substrate_topology != "none"`` or ``reference`` is provided:
            ``"reference"`` (default, uses clean-substrate bonds) or
            ``"actual"`` (perceives current substrate bonds to capture
            reconstruction).
        topology_include_hbond_acceptors: When True and
            ``substrate_topology != "none"``, substrate atoms accepting an
            H-bond from the adsorbate also seed the clean-substrate topology
            context (so H-bond-only physisorbed motifs gain substrate
            context). Defaults to False (v4.2.1 byte-compatible keys).
        include_hbonds: Include typed H-bond edges for polar adsorbate H atoms.
        distinguish_inter_adsorbate_hbond: When True, assign distinct virtual
            vertex colours to adsorbate-substrate, intramolecular adsorbate,
            and inter-adsorbate (distinct component) H-bonds. Defaults to
            False (v4.1.0 compatible).
        hbond_range: ``(r_min, r_max)`` H-bond distance window in Angstrom.
        hbond_min_angle: Optional minimum ``D-H...A`` angle in degrees
            (e.g. ``120.0``). ``None`` disables the angle filter.
        detect_reconstruction: When True and ``reference`` is supplied, run
            :func:`detect_substrate_reconstruction`, incorporate reconstructed
            substrate CN/edges into the motif key, and attach the report to
            :class:`LocalAdsorptionMotif`.
        reconstruction_disp_threshold: Displacement threshold (A) forwarded to
            :func:`detect_substrate_reconstruction`.
        parse_bonds: Bond-perception configuration.
        pair_overrides: Optional ``{(Z_a, Z_b): cutoff_A}`` overrides for raw
            bond perception.
        method: ``"bliss"`` (default), ``"nauty"``, or ``"wl"``.
        return_details: If True, return a :class:`LocalAdsorptionMotif`.

    Returns:
        32-character hexadecimal key string, or :class:`LocalAdsorptionMotif`
        when ``return_details=True``.
    """
    if substrate_color not in ("wl", "cn", "element"):
        raise ValueError(
            "substrate_color must be 'wl', 'cn', or 'element', "
            f"got {substrate_color!r}."
        )
    if substrate_topology not in ("none", "binding", "shell"):
        raise ValueError(
            "substrate_topology must be 'none', 'binding', or 'shell', "
            f"got {substrate_topology!r}."
        )
    if substrate_bonds not in ("reference", "actual"):
        raise ValueError(
            "substrate_bonds must be 'reference' or 'actual', "
            f"got {substrate_bonds!r}."
        )
    if hbond_min_angle is not None and not (
        0.0 <= float(hbond_min_angle) <= 180.0
    ):
        raise ValueError(
            f"hbond_min_angle must be in [0, 180], got {hbond_min_angle!r}."
        )
    ads_mask = _resolve_adsorbate_mask(atoms, is_adsorbate)
    numbers, positions, cell, pbc = _extract_arrays(atoms)
    n = len(numbers)
    sub_indices = np.flatnonzero(~ads_mask)
    ads_indices = np.flatnonzero(ads_mask)

    is_raw, plus, mul, overrides, _ = _extract_raw_cfg(
        parse_bonds, pair_overrides=pair_overrides
    )
    has_prebuilt_pair = (
        parse_bonds is None
        and pair_overrides is None
        and getattr(atoms, "pair", None) is not None
        and hasattr(atoms, "P")
    )
    prebuilt_all_pairs: np.ndarray | None = None
    sub_pairs_prebuilt: np.ndarray | None = None
    if has_prebuilt_pair:
        prebuilt_all_pairs = np.asarray(atoms.P, dtype=np.int32).reshape(-1, 2)  # type: ignore[union-attr]
        if prebuilt_all_pairs.size and len(sub_indices):
            a0_pre = ads_mask[prebuilt_all_pairs[:, 0]]
            a1_pre = ads_mask[prebuilt_all_pairs[:, 1]]
            sub_only = prebuilt_all_pairs[(~a0_pre) & (~a1_pre)]
            if sub_only.size:
                sub_g2l = np.full(n, -1, dtype=np.int32)
                sub_g2l[sub_indices] = np.arange(
                    len(sub_indices), dtype=np.int32
                )
                u_s = sub_g2l[sub_only[:, 0]]
                v_s = sub_g2l[sub_only[:, 1]]
                sub_pairs_prebuilt = np.column_stack(
                    [np.minimum(u_s, v_s), np.maximum(u_s, v_s)]
                ).astype(np.int32)
            else:
                sub_pairs_prebuilt = np.empty((0, 2), dtype=np.int32)
        else:
            sub_pairs_prebuilt = np.empty((0, 2), dtype=np.int32)

    ref_obj: SubstrateReference | None = None
    ref_direct = False
    ref_max_disp = float("inf")
    mapped: np.ndarray | None = None
    sub_pairs_local: np.ndarray | None = None
    recon_report: SubstrateReconstructionReport | None = None
    if len(sub_indices) == 0:
        cn_sub = np.empty(0, dtype=np.int64)
        wl_sub = np.empty(0, dtype=np.int64)
    elif reference is not None:
        ref_obj = (
            reference
            if isinstance(reference, SubstrateReference)
            else SubstrateReference.from_substrate(
                reference,
                parse_bonds=parse_bonds,
                pair_overrides=pair_overrides,
            )
        )
        mapped, ref_max_disp, ref_direct = ref_obj._map_indices_with_disp(
            numbers[sub_indices], positions[sub_indices]
        )
        if detect_reconstruction:
            recon_report = detect_substrate_reconstruction(
                atoms,
                ref_obj,
                is_adsorbate=ads_mask,
                disp_threshold=reconstruction_disp_threshold,
                parse_bonds=parse_bonds,
                pair_overrides=pair_overrides,
            )
        use_actual_sub = substrate_bonds == "actual" or (
            recon_report is not None and recon_report.reconstructed
        )
        if use_actual_sub:
            if has_prebuilt_pair and sub_pairs_prebuilt is not None:
                sub_pairs_local = sub_pairs_prebuilt
            else:
                sub_pairs_local = _bond_pairs_general(
                    numbers[sub_indices],
                    positions[sub_indices],
                    cell,
                    pbc,
                    parse_bonds=parse_bonds,
                    pair_overrides=pair_overrides,
                    return_distances=False,
                )
            cn_sub, _, wl_sub = _wl_hashes_and_ranks(
                numbers[sub_indices], sub_pairs_local
            )
        elif ref_obj.matches_bond_rule(
            parse_bonds=parse_bonds, pair_overrides=pair_overrides
        ):
            cn_sub = ref_obj.cn0[mapped]
            if ref_obj.wl_ids is not None:
                wl_sub = ref_obj.wl_ids[mapped]
            elif ref_obj.pairs0 is not None:
                _, _, wl_ids_ref = _wl_hashes_and_ranks(
                    ref_obj.numbers, ref_obj.pairs0
                )
                wl_sub = wl_ids_ref[mapped]
            else:
                wl_sub = ref_obj.wl_rank[mapped]
        else:
            ref_cell = (
                ref_obj.cell
                if ref_obj.cell is not None
                else np.zeros((3, 3), dtype=float)
            )
            ref_pbc = (
                ref_obj.pbc
                if ref_obj.cell is not None
                else np.zeros(3, dtype=bool)
            )
            ref_pairs_rule = _bond_pairs_general(
                ref_obj.numbers,
                ref_obj.positions,
                ref_cell,
                ref_pbc,
                parse_bonds=parse_bonds,
                pair_overrides=pair_overrides,
                return_distances=False,
            )
            cn0_rule, _, wl_ids_rule = _wl_hashes_and_ranks(
                ref_obj.numbers, ref_pairs_rule
            )
            cn_sub = cn0_rule[mapped]
            wl_sub = wl_ids_rule[mapped]
    else:
        if has_prebuilt_pair and sub_pairs_prebuilt is not None:
            sub_pairs_local = sub_pairs_prebuilt
        else:
            sub_pairs_local = _bond_pairs_general(
                numbers[sub_indices],
                positions[sub_indices],
                cell,
                pbc,
                parse_bonds=parse_bonds,
                pair_overrides=pair_overrides,
                return_distances=False,
            )
        cn_sub, _, wl_sub = _wl_hashes_and_ranks(
            numbers[sub_indices], sub_pairs_local
        )

    cn_lookup = np.zeros(n, dtype=np.int64)
    wl_lookup = np.zeros(n, dtype=np.int64)
    cn_lookup[sub_indices] = cn_sub
    wl_lookup[sub_indices] = wl_sub

    if has_prebuilt_pair and prebuilt_all_pairs is not None:
        all_pairs = prebuilt_all_pairs
        if all_pairs.size:
            a0 = ads_mask[all_pairs[:, 0]]
            a1 = ads_mask[all_pairs[:, 1]]
            ads_pairs = all_pairs[a0 & a1]
            cross_pairs = all_pairs[a0 ^ a1]
            loc_pairs = all_pairs[a0 | a1]
        else:
            ads_pairs = np.empty((0, 2), dtype=np.int32)
            cross_pairs = np.empty((0, 2), dtype=np.int32)
            loc_pairs = np.empty((0, 2), dtype=np.int32)
    elif is_raw:
        ads_pairs, cross_pairs, _, _ = _fast_ads_and_cross_bonds(
            numbers,
            positions,
            cell,
            pbc,
            ads_indices,
            sub_indices,
            plus=plus,
            mul=mul,
            overrides=overrides,
            ref_obj=ref_obj,
            ref_direct=ref_direct,
            ref_max_disp=ref_max_disp,
            return_distances=False,
        )
        if ads_pairs.size and cross_pairs.size:
            loc_pairs = np.vstack([ads_pairs, cross_pairs])
        elif ads_pairs.size:
            loc_pairs = ads_pairs
        else:
            loc_pairs = cross_pairs
    else:
        all_pairs = _bond_pairs_general(
            numbers,
            positions,
            cell,
            pbc,
            parse_bonds=parse_bonds,
            pair_overrides=pair_overrides,
            return_distances=False,
        )
        if all_pairs.size:
            a0 = ads_mask[all_pairs[:, 0]]
            a1 = ads_mask[all_pairs[:, 1]]
            ads_pairs = all_pairs[a0 & a1]
            cross_pairs = all_pairs[a0 ^ a1]
            loc_pairs = all_pairs[a0 | a1]
        else:
            ads_pairs = np.empty((0, 2), dtype=np.int32)
            cross_pairs = np.empty((0, 2), dtype=np.int32)
            loc_pairs = np.empty((0, 2), dtype=np.int32)

    deg_loc = (
        np.bincount(loc_pairs.ravel(), minlength=n).astype(np.int64)
        if loc_pairs.size
        else np.zeros(n, dtype=np.int64)
    )
    cn_stride, _wl_stride, ads_offset, hbond_color = _compute_color_strides(
        numbers, cn_lookup, np.zeros(1, dtype=np.int64), deg_loc
    )
    if substrate_color == "wl":
        # Partition positive int64 color space:
        #   substrate WL colors : [0, 2^60)
        #   adsorbate colors    : [2^60, 2^61)
        #   H-bond virtual node : 2^61 + 1
        # Substrate colors depend ONLY on (Z, CN, deterministic 3-hop WL hash),
        # eliminating both far-field rank drift and cross-substrate collisions.
        ads_offset = 1 << 60
        hbond_color = (1 << 61) + 1

    def _sub_color(atom_idx: int) -> int:
        z = int(numbers[atom_idx])
        if substrate_color == "element":
            return z
        if substrate_color == "cn":
            return cn_stride * int(cn_lookup[atom_idx]) + z
        payload = f"{z}:{int(cn_lookup[atom_idx])}:{int(wl_lookup[atom_idx])}"
        digest = hashlib.blake2b(
            payload.encode("ascii"), digest_size=8, person=b"GA-SubWL"
        ).digest()
        return int.from_bytes(digest, "little") & ((1 << 60) - 1)

    def _atom_color(atom_idx: int) -> int:
        if ads_mask[atom_idx]:
            return (
                ads_offset
                + cn_stride * int(deg_loc[atom_idx])
                + int(numbers[atom_idx])
            )
        return _sub_color(atom_idx)

    partners_set: set[int] = set()
    binding_ads_set: set[int] = set()
    if cross_pairs.size:
        for u, v in cross_pairs.tolist():
            if ads_mask[u]:
                binding_ads_set.add(u)
                partners_set.add(v)
            else:
                binding_ads_set.add(v)
                partners_set.add(u)
    partners = sorted(partners_set)
    vertices = partners + ads_indices.tolist()
    v_map: dict[int, int] = {atom: k for k, atom in enumerate(vertices)}
    colors: list[int] = [_atom_color(a) for a in vertices]
    edges: list[tuple[int, int]] = [
        (v_map[int(u)], v_map[int(v)]) for u, v in loc_pairs.tolist()
    ]

    ads_comp_map = (
        _ads_component_ids(ads_indices, ads_pairs)
        if (distinguish_inter_adsorbate_hbond or return_details)
        else {}
    )
    inter_hb_sorted: list[tuple[int, int]] = []
    hb_sorted: list[tuple[int, int]] = []
    sub_hbond_acceptors: set[int] = set()
    if include_hbonds and len(ads_indices) > 0:
        hb_lo, hb_hi = float(hbond_range[0]), float(hbond_range[1])
        if hb_hi <= hb_lo or hb_lo <= 0.0:
            raise ValueError(f"Invalid hbond_range: {hbond_range!r}.")
        ads_h = [int(a) for a in ads_indices.tolist() if numbers[a] == 1]
        if ads_h:
            cov_set = {
                (min(int(u), int(v)), max(int(u), int(v)))
                for u, v in loc_pairs.tolist()
            }
            cov_nbrs: dict[int, list[int]] = {h: [] for h in ads_h}
            for u, v in loc_pairs.tolist():
                iu, iv = int(u), int(v)
                if iu in cov_nbrs:
                    cov_nbrs[iu].append(iv)
                if iv in cov_nbrs:
                    cov_nbrs[iv].append(iu)
            polar_h = {
                h: [x for x in nbrs if int(numbers[x]) in _HBOND_ELEMENTS]
                for h, nbrs in cov_nbrs.items()
            }
            polar_h = {h: donors for h, donors in polar_h.items() if donors}
            if polar_h:
                h_list = sorted(polar_h)
                acc_mask = np.isin(numbers, (7, 8, 9))
                acc_indices = np.flatnonzero(acc_mask)
                if acc_indices.size:
                    periodic = bool(np.any(pbc & np.any(cell != 0.0, axis=1)))
                    ref_cell_ok = (
                        ref_obj is not None
                        and ref_direct
                        and ref_obj.matches_cell(cell, pbc)
                    )
                    full_c, inv_c, ortho_c, svec_c, sreach_c, hh_c = (
                        ref_obj._get_cell_info()
                        if ref_cell_ok and ref_obj is not None
                        else (None, None, None, None, 0.0, 0.0)
                    )
                    # Determine whether a periodic cell is narrow enough that
                    # multiple images of an acceptor can lie within hb_hi.
                    narrow_periodic = False
                    if periodic:
                        if hh_c > 0.0:
                            narrow_periodic = hh_c <= hb_hi + 1e-6
                        else:
                            from graphatoms.geometry._neighbors_builtin import (
                                _orthogonal_periodic_cell,
                            )

                            try:
                                o_cell = _orthogonal_periodic_cell(cell, pbc)
                                inv_o = np.linalg.inv(o_cell)
                                r_norms = np.linalg.norm(inv_o[:, pbc], axis=0)
                                min_hh = float(0.5 / np.max(r_norms))
                                narrow_periodic = min_hh <= hb_hi + 1e-6
                            except (ValueError, np.linalg.LinAlgError):
                                narrow_periodic = True

                    if (
                        not narrow_periodic
                        and len(h_list) * len(acc_indices) <= 256
                    ):
                        h_pos = positions[h_list]
                        a_pos = positions[acc_indices]
                        na = len(acc_indices)
                        diff_ha = (
                            a_pos[None, :, :] - h_pos[:, None, :]
                        ).reshape(-1, 3)
                        vecs_flat, d_flat = _mic_vectors(
                            diff_ha,
                            cell,
                            pbc,
                            full=full_c,
                            inv_full=inv_c,
                            is_ortho=ortho_c,
                            shift_vecs=svec_c,
                            shift_reach=sreach_c,
                            half_h_min=hh_c,
                        )
                        keep_hb = (d_flat >= hb_lo) & (d_flat <= hb_hi)
                        flat_idx = np.flatnonzero(keep_hb)
                        i_h = flat_idx // na
                        j_acc = flat_idx % na
                        d_hb = d_flat[flat_idx]
                        disp_ha = vecs_flat[flat_idx]
                    else:
                        from graphatoms.geometry.neighbors import MICKDTree

                        acc_tree = MICKDTree(
                            positions[acc_indices],
                            cell=cell if periodic else None,
                            pbc=pbc if periodic else False,
                            cutoff=hb_hi + 1e-6,
                        )
                        i_h, j_acc, d_hb, disp_ha = acc_tree.query_all_images(
                            positions[h_list],
                            cutoff=hb_hi + 1e-6,
                        )
                    min_cos = (
                        None
                        if hbond_min_angle is None
                        else float(np.cos(np.deg2rad(float(hbond_min_angle))))
                    )
                    hb_pairs_set: set[tuple[int, int]] = set()
                    for idx_cand, (idx_h, idx_a, dist) in enumerate(
                        zip(
                            i_h.tolist(),
                            j_acc.tolist(),
                            d_hb.tolist(),
                            strict=True,
                        )
                    ):
                        if not (hb_lo <= dist <= hb_hi):
                            continue
                        h_atom = h_list[idx_h]
                        acc_atom = int(acc_indices[idx_a])
                        if h_atom == acc_atom:
                            continue
                        if (
                            min(h_atom, acc_atom),
                            max(h_atom, acc_atom),
                        ) in cov_set:
                            continue
                        if min_cos is not None:
                            donors = polar_h[h_atom]
                            d_vecs = np.vstack(
                                [
                                    positions[d_atom] - positions[h_atom]
                                    for d_atom in donors
                                ]
                            )
                            m_vecs, m_lens = _mic_vectors(
                                d_vecs,
                                cell,
                                pbc,
                                full=full_c,
                                inv_full=inv_c,
                                is_ortho=ortho_c,
                                shift_vecs=svec_c,
                                shift_reach=sreach_c,
                                half_h_min=hh_c,
                            )
                            # Use the exact periodic-image H->A displacement
                            # vector corresponding to this candidate H-bond.
                            v_ha = disp_ha[idx_cand]
                            l_ha = float(np.linalg.norm(v_ha))
                            if l_ha <= 1e-9:
                                continue
                            angle_ok = False
                            for k_d in range(len(donors)):
                                l_hd = float(m_lens[k_d])
                                if l_hd <= 1e-9:
                                    continue
                                cos_ang = float(
                                    np.dot(m_vecs[k_d], v_ha) / (l_hd * l_ha)
                                )
                                if cos_ang <= min_cos + 1e-9:
                                    angle_ok = True
                                    break
                            if not angle_ok:
                                continue
                        hb_pairs_set.add((h_atom, acc_atom))
                    hb_sorted = sorted(hb_pairs_set)
                    for h_atom, acc_atom in hb_sorted:
                        if not ads_mask[acc_atom]:
                            sub_hbond_acceptors.add(acc_atom)
                        if acc_atom not in v_map:
                            v_map[acc_atom] = len(colors)
                            colors.append(_atom_color(acc_atom))
                        hb_node = len(colors)
                        is_inter = False
                        if ads_mask[acc_atom]:
                            if ads_comp_map and (
                                ads_comp_map.get(h_atom)
                                != ads_comp_map.get(acc_atom)
                            ):
                                is_inter = True
                                inter_hb_sorted.append((h_atom, acc_atom))
                            if distinguish_inter_adsorbate_hbond:
                                hb_col = (
                                    hbond_color + 2
                                    if is_inter
                                    else hbond_color + 1
                                )
                            else:
                                hb_col = hbond_color
                        else:
                            hb_col = hbond_color
                        colors.append(hb_col)
                        edges.append((v_map[h_atom], hb_node))
                        edges.append((hb_node, v_map[acc_atom]))

    topology_seeds = (
        partners_set | sub_hbond_acceptors
        if topology_include_hbond_acceptors
        else partners_set
    )
    if substrate_topology != "none" and topology_seeds:
        use_actual_edges = substrate_bonds == "actual" or (
            recon_report is not None and recon_report.reconstructed
        )
        sub_global_pairs = _clean_substrate_global_pairs(
            sub_indices=sub_indices,
            numbers=numbers,
            positions=positions,
            cell=cell,
            pbc=pbc,
            ref_obj=None if use_actual_edges else ref_obj,
            mapped=None if use_actual_edges else mapped,
            sub_pairs_local=sub_pairs_local,
            parse_bonds=parse_bonds,
            pair_overrides=pair_overrides,
        )
        if sub_global_pairs.size:
            if substrate_topology == "binding":
                for u, v in sub_global_pairs.tolist():
                    if u in topology_seeds and v in topology_seeds:
                        edges.append((v_map[u], v_map[v]))
            else:
                shell_set: set[int] = set(topology_seeds)
                for u, v in sub_global_pairs.tolist():
                    if u in topology_seeds:
                        shell_set.add(v)
                    elif v in topology_seeds:
                        shell_set.add(u)
                for atom in sorted(shell_set - topology_seeds):
                    if atom not in v_map:
                        v_map[atom] = len(colors)
                        colors.append(_atom_color(atom))
                for u, v in sub_global_pairs.tolist():
                    if u in shell_set and v in shell_set:
                        edges.append((v_map[u], v_map[v]))

    if recon_report is not None and recon_report.reconstructed:
        # Attach an explicit reconstruction marker node tied to affected
        # substrate atoms present in the local motif (or isolated marker if
        # reconstruction occurred outside the direct binding shell) so
        # reconstructed and unreconstructed states never collide.
        recon_color = hbond_color + 3
        recon_node = len(colors)
        colors.append(recon_color)
        affected_sub = (
            set(recon_report.displaced_atoms)
            | set(recon_report.cn_changed_atoms)
            | {a for pair in recon_report.broken_bonds for a in pair}
            | {a for pair in recon_report.formed_bonds for a in pair}
        )
        for sub_a in sorted(affected_sub):
            if sub_a in v_map:
                edges.append((v_map[sub_a], recon_node))

    key = _canonical_digest(
        len(colors),
        edges,
        np.asarray(colors, dtype=np.int64),
        method=method,
    )
    if not return_details:
        return key
    has_sub_hbond = any(not ads_mask[acc] for _, acc in hb_sorted)
    return LocalAdsorptionMotif(
        key=key,
        binding_ads=tuple(sorted(binding_ads_set)),
        binding_sub=tuple(partners),
        hbond_pairs=tuple(hb_sorted),
        n_ads_components=_count_ads_components(ads_indices, ads_pairs),
        is_desorbed=(len(partners) == 0 and not has_sub_hbond),
        inter_adsorbate_hbonds=tuple(inter_hb_sorted),
        substrate_reconstructed=(
            None if recon_report is None else recon_report.reconstructed
        ),
        reconstruction_report=recon_report,
    )


def _local_key_batch_worker(
    item: tuple[Any, Any],
    state: tuple[SubstrateReference | None, dict[str, Any]],
) -> Any:
    structure, mask = item
    ref_obj, kwargs = state
    return local_adsorption_key(
        structure,
        is_adsorbate=mask,
        reference=ref_obj,
        **kwargs,
    )


@overload
def local_adsorption_keys(
    structures: Iterable[Atoms | SysGraph],
    *,
    is_adsorbate: np.ndarray
    | Sequence[bool]
    | Sequence[int]
    | Sequence[Any]
    | int
    | None = None,
    reference: SubstrateReference | Atoms | SysGraph | None = None,
    substrate_color: Literal["wl", "cn", "element"] = "wl",
    substrate_topology: Literal["none", "binding", "shell"] = "none",
    substrate_bonds: Literal["reference", "actual"] = "reference",
    topology_include_hbond_acceptors: bool = False,
    include_hbonds: bool = True,
    distinguish_inter_adsorbate_hbond: bool = False,
    hbond_range: tuple[float, float] = (1.25, 2.20),
    hbond_min_angle: float | None = None,
    detect_reconstruction: bool = False,
    reconstruction_disp_threshold: float = 0.5,
    parse_bonds: Mapping[str, Any] | None = None,
    pair_overrides: Mapping[tuple[int, int], float] | None = None,
    method: Literal["bliss", "nauty", "wl"] = "bliss",
    return_details: Literal[False] = False,
    workers: int | None = 1,
    backend: str = "auto",
) -> list[str]: ...


@overload
def local_adsorption_keys(
    structures: Iterable[Atoms | SysGraph],
    *,
    is_adsorbate: np.ndarray
    | Sequence[bool]
    | Sequence[int]
    | Sequence[Any]
    | int
    | None = None,
    reference: SubstrateReference | Atoms | SysGraph | None = None,
    substrate_color: Literal["wl", "cn", "element"] = "wl",
    substrate_topology: Literal["none", "binding", "shell"] = "none",
    substrate_bonds: Literal["reference", "actual"] = "reference",
    topology_include_hbond_acceptors: bool = False,
    include_hbonds: bool = True,
    distinguish_inter_adsorbate_hbond: bool = False,
    hbond_range: tuple[float, float] = (1.25, 2.20),
    hbond_min_angle: float | None = None,
    detect_reconstruction: bool = False,
    reconstruction_disp_threshold: float = 0.5,
    parse_bonds: Mapping[str, Any] | None = None,
    pair_overrides: Mapping[tuple[int, int], float] | None = None,
    method: Literal["bliss", "nauty", "wl"] = "bliss",
    return_details: Literal[True],
    workers: int | None = 1,
    backend: str = "auto",
) -> list[LocalAdsorptionMotif]: ...


def local_adsorption_keys(
    structures: Iterable[Atoms | SysGraph],
    *,
    is_adsorbate: np.ndarray
    | Sequence[bool]
    | Sequence[int]
    | Sequence[Any]
    | int
    | None = None,
    reference: SubstrateReference | Atoms | SysGraph | None = None,
    substrate_color: Literal["wl", "cn", "element"] = "wl",
    substrate_topology: Literal["none", "binding", "shell"] = "none",
    substrate_bonds: Literal["reference", "actual"] = "reference",
    topology_include_hbond_acceptors: bool = False,
    include_hbonds: bool = True,
    distinguish_inter_adsorbate_hbond: bool = False,
    hbond_range: tuple[float, float] = (1.25, 2.20),
    hbond_min_angle: float | None = None,
    detect_reconstruction: bool = False,
    reconstruction_disp_threshold: float = 0.5,
    parse_bonds: Mapping[str, Any] | None = None,
    pair_overrides: Mapping[tuple[int, int], float] | None = None,
    method: Literal["bliss", "nauty", "wl"] = "bliss",
    return_details: bool = False,
    workers: int | None = 1,
    backend: str = "auto",
) -> list[str] | list[LocalAdsorptionMotif]:
    """Compute local adsorption keys (or motifs) for many structures.

    Precomputes ``SubstrateReference`` once and reuses its cached ``MICKDTree``
    across all frames when ``workers=1`` (zero process startup overhead).
    With ``workers != 1``, executes via :mod:`graphatoms.parallel._exec` so
    the clean
    substrate reference is broadcast once per worker.
    """
    seq = list(structures)
    if not seq:
        return []
    ref_obj = (
        reference
        if reference is None or isinstance(reference, SubstrateReference)
        else SubstrateReference.from_substrate(
            reference,
            parse_bonds=parse_bonds,
            pair_overrides=pair_overrides,
        )
    )
    masks = _expand_is_adsorbate_masks(is_adsorbate, len(seq))
    worker_kwargs: dict[str, Any] = {
        "substrate_color": substrate_color,
        "substrate_topology": substrate_topology,
        "substrate_bonds": substrate_bonds,
        "topology_include_hbond_acceptors": topology_include_hbond_acceptors,
        "include_hbonds": include_hbonds,
        "distinguish_inter_adsorbate_hbond": distinguish_inter_adsorbate_hbond,
        "hbond_range": hbond_range,
        "hbond_min_angle": hbond_min_angle,
        "detect_reconstruction": detect_reconstruction,
        "reconstruction_disp_threshold": reconstruction_disp_threshold,
        "parse_bonds": parse_bonds,
        "pair_overrides": pair_overrides,
        "method": method,
        "return_details": return_details,
    }
    if (workers == 1 or len(seq) <= 1) and backend in (
        "auto",
        "serial",
        "thread",
        "threads",
        "process",
        "multiprocessing",
        "joblib",
    ):
        return [
            local_adsorption_key(
                item,
                is_adsorbate=mask,
                reference=ref_obj,
                **worker_kwargs,
            )
            for item, mask in zip(seq, masks, strict=True)
        ]
    from graphatoms.parallel._exec import _run_map

    return _run_map(
        _local_key_batch_worker,
        list(zip(seq, masks, strict=True)),
        workers=workers,
        backend=backend,
        default_auto="multiprocessing",
        shared_state=(ref_obj, worker_kwargs),
    )


def rigid_substrate_bliss_key(
    atoms: Atoms | SysGraph,
    *,
    reference: SubstrateReference,
    is_adsorbate: np.ndarray
    | Sequence[bool]
    | Sequence[int]
    | int
    | None = None,
    distance_digits: int | None = None,
    distance_mode: Literal["star", "edge"] = "star",
    parse_bonds: Mapping[str, Any] | None = None,
    pair_overrides: Mapping[tuple[int, int], float] | None = None,
    method: Literal["bliss", "bliss_sparse", "nauty"] = "bliss",
) -> str:
    """Compute a full-system canonical key reusing clean-substrate bonds.

    When the substrate is rigid (or nearly rigid) and both the bond rule and
    periodic cell match ``reference``, reuses ``reference.pairs0`` (and
    ``reference.dist0`` when displacements are ``< 1e-12 A``) and computes
    only adsorbate-adsorbate and adsorbate-substrate bonds/distances,
    producing a key byte-identical to
    ``SysGraph.from_ase(...).get_canonical_key(method, distance_digits=...)``
    with zero Pydantic model construction.
    """
    ads_mask = _resolve_adsorbate_mask(atoms, is_adsorbate)
    numbers, positions, cell, pbc = _extract_arrays(atoms)
    n = len(numbers)
    sub_indices = np.flatnonzero(~ads_mask)
    ads_indices = np.flatnonzero(ads_mask)
    is_raw, plus, mul, overrides, _ = _extract_raw_cfg(
        parse_bonds, pair_overrides=pair_overrides
    )
    need_dist = distance_digits is not None

    _mapped, max_disp, is_direct = reference._map_indices_with_disp(
        numbers[sub_indices], positions[sub_indices]
    )
    can_reuse_sub = (
        is_raw
        and reference.pairs0 is not None
        and (not need_dist or reference.dist0 is not None)
        and max_disp < 1e-4
        and is_direct
        and reference.matches_bond_rule(
            parse_bonds=parse_bonds, pair_overrides=pair_overrides
        )
        and reference.matches_cell(cell, pbc)
    )
    if can_reuse_sub:
        assert reference.pairs0 is not None  # noqa: S101
        if reference.pairs0.size:
            sub_pairs = np.column_stack(
                [
                    sub_indices[reference.pairs0[:, 0]],
                    sub_indices[reference.pairs0[:, 1]],
                ]
            ).astype(np.int32)
            if need_dist:
                if max_disp < 1e-12 and reference.dist0 is not None:
                    sub_dists: np.ndarray | None = reference.dist0.astype(
                        np.float32, copy=False
                    )
                else:
                    fc, inv_c, ortho_c, svec_c, sreach_c, hh_c = (
                        reference._get_cell_info()
                    )
                    sub_dists = _mic_pair_distances(
                        positions[sub_pairs[:, 0]],
                        positions[sub_pairs[:, 1]],
                        cell,
                        pbc,
                        full=fc,
                        inv_full=inv_c,
                        is_ortho=ortho_c,
                        shift_vecs=svec_c,
                        shift_reach=sreach_c,
                        half_h_min=hh_c,
                    ).astype(np.float32)
            else:
                sub_dists = None
        else:
            sub_pairs = np.empty((0, 2), dtype=np.int32)
            sub_dists = np.empty(0, dtype=np.float32) if need_dist else None
        ads_pairs, cross_pairs, ads_dists, cross_dists = (
            _fast_ads_and_cross_bonds(
                numbers,
                positions,
                cell,
                pbc,
                ads_indices,
                sub_indices,
                plus=plus,
                mul=mul,
                overrides=overrides,
                ref_obj=reference,
                ref_direct=is_direct,
                ref_max_disp=max_disp,
                return_distances=need_dist,
            )
        )
        pair_parts = [p for p in (sub_pairs, ads_pairs, cross_pairs) if p.size]
        if pair_parts:
            all_pairs = np.vstack(pair_parts)
            lo = np.minimum(all_pairs[:, 0], all_pairs[:, 1]).astype(np.int32)
            hi = np.maximum(all_pairs[:, 0], all_pairs[:, 1]).astype(np.int32)
            order = np.argsort(lo.astype(np.int64) * n + hi.astype(np.int64))
            all_pairs = np.column_stack([lo[order], hi[order]])
            if need_dist:
                dist_parts = [
                    d
                    for d, p in (
                        (sub_dists, sub_pairs),
                        (ads_dists, ads_pairs),
                        (cross_dists, cross_pairs),
                    )
                    if p.size and d is not None
                ]
                all_dists = np.concatenate(dist_parts)[order]
            else:
                all_dists = None
        else:
            all_pairs = np.empty((0, 2), dtype=np.int32)
            all_dists = np.empty(0, dtype=np.float32) if need_dist else None
    else:
        if need_dist:
            all_pairs, all_dists = _bond_pairs_general(
                numbers,
                positions,
                cell,
                pbc,
                parse_bonds=parse_bonds,
                pair_overrides=pair_overrides,
                return_distances=True,
            )
        else:
            all_pairs = _bond_pairs_general(
                numbers,
                positions,
                cell,
                pbc,
                parse_bonds=parse_bonds,
                pair_overrides=pair_overrides,
                return_distances=False,
            )
            all_dists = None

    return canonical_key_from_arrays(
        numbers,
        all_pairs,
        method=method,
        distances=all_dists,
        distance_digits=distance_digits,
        distance_mode=distance_mode,
    )


def marked_core_key(
    substrate: Atoms | SysGraph,
    core_indices: Sequence[int] | np.ndarray,
    *,
    parse_bonds: Mapping[str, Any] | None = None,
    method: Literal["bliss", "nauty"] = "bliss",
) -> str:
    """Return the canonical key of a substrate with marked site-core atoms."""
    core = np.asarray(core_indices, dtype=np.int64).ravel()
    n = len(substrate)
    if core.size and (int(core.min()) < 0 or int(core.max()) >= n):
        raise IndexError(
            f"core_indices out of bounds for substrate of size {n}."
        )

    if (
        parse_bonds is None
        and getattr(substrate, "pair", None) is not None
        and hasattr(substrate, "P")
        and hasattr(substrate, "get_igraph")
    ):
        pairs = substrate.P  # type: ignore[union-attr]
        cn = (
            np.bincount(pairs.ravel(), minlength=n).astype(np.int64)
            if pairs.size
            else np.zeros(n, dtype=np.int64)
        )
        colors = _CN_STRIDE * cn + np.asarray(substrate.numbers, dtype=np.int64)
        if core.size:
            colors[np.unique(core)] += _CORE_OFFSET
        if method == "bliss":
            ig_graph = substrate.get_igraph()  # type: ignore[union-attr]
            return canonical_key(ig_graph, colors, edges=pairs)
        if method == "nauty":
            return canonical_key_nauty(n, pairs, colors)
        raise ValueError(f"Unknown method for canonical key: {method!r}")

    numbers, positions, cell, pbc = _extract_arrays(substrate)
    pairs = _bond_pairs_general(
        numbers,
        positions,
        cell,
        pbc,
        parse_bonds=parse_bonds,
        return_distances=False,
    )
    cn = (
        np.bincount(pairs.ravel(), minlength=n).astype(np.int64)
        if pairs.size
        else np.zeros(n, dtype=np.int64)
    )
    colors = _CN_STRIDE * cn + numbers
    if core.size:
        colors[np.unique(core)] += _CORE_OFFSET
    return _canonical_digest(n, pairs, colors, method=method)


__all_internal__ = (_strip_to_atoms,)
