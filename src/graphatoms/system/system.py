"""Full catalytic system (:class:`System`) and site-core query interface."""

from __future__ import annotations

from typing import Literal, Self, overload

import numpy as np
from pydantic import model_validator

from graphatoms.system._sites import (
    _analysis_site_indices,
    _analysis_site_with_orbits,
    _collect_site_tuples,
    _orbit_groups_bliss,
    _sites_to_bool_matrix,
    _validate_site_args,
    analysis_site,
)
from graphatoms.system.graph import SysGraph

__all__ = ["System", "analysis_site"]


class System(SysGraph):
    """A full system: a ``SysGraph`` without stored coordination."""

    @model_validator(mode="after")
    def __some_keys_should_be_none(self) -> Self:
        msg = "The `{:s}` should be None for " + f"{self.__class__.__name__}."
        if self.coordination is not None:
            raise ValueError(msg.format("coordination"))
        return self

    def _effective_site_mask(
        self,
        *,
        active: np.ndarray | None,
        surface_only: bool,
        exclude_adsorbate_atoms: bool,
    ) -> np.ndarray | None:
        if surface_only:
            base_mask = self.is_outer if active is None else active
        elif active is None:
            base_mask = np.ones(len(self), dtype=bool)
        else:
            base_mask = np.asarray(active, dtype=bool)
        if exclude_adsorbate_atoms and self.is_adsorbate is not None:
            is_ads = np.asarray(self.is_adsorbate, dtype=bool)
            if base_mask is not None:
                base_mask = np.asarray(base_mask, dtype=bool) & (~is_ads)
        return base_mask

    @overload
    def get_site_core(
        self,
        max_ncore: int = 3,
        exclude_adsorbate_atoms: bool = False,
        *,
        active: np.ndarray | None = None,
        reduce_method: Literal["wl", "bliss"] = "bliss",
        return_orbits: Literal[False] = False,
        respect_tags: bool = False,
    ) -> np.ndarray: ...

    @overload
    def get_site_core(
        self,
        max_ncore: int = 3,
        exclude_adsorbate_atoms: bool = False,
        *,
        active: np.ndarray | None = None,
        reduce_method: Literal["wl", "bliss"] = "bliss",
        return_orbits: Literal[True],
        respect_tags: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, list[list[tuple[int, ...]]]]: ...

    def get_site_core(
        self,
        max_ncore: int = 3,
        exclude_adsorbate_atoms: bool = False,
        *,
        active: np.ndarray | None = None,
        reduce_method: Literal["wl", "bliss"] = "bliss",
        return_orbits: bool = False,
        respect_tags: bool = False,
    ) -> (
        np.ndarray | tuple[np.ndarray, np.ndarray, list[list[tuple[int, ...]]]]
    ):
        """Get the site core for the adsorption process.

        Args:
            max_ncore: Maximum number of atoms in a site core (0..6).
            exclude_adsorbate_atoms: Exclude adsorbate atoms from candidate
                site cores before site enumeration and orbit reduction.
            active: Optional boolean mask restricting candidate atoms
                (intersected with ``self.is_outer``). Defaults to
                ``self.is_outer``.
            reduce_method: ``"bliss"`` (default) or ``"wl"``.
            return_orbits: If True, return
                ``(unique_masks, orbit_counts, orbit_groups)``.
            respect_tags: If True, include per-atom tags (``is_adsorbate``,
                ``is_outer``, ``is_core``, ``is_fix``) in BLISS automorphism
                colouring so tagged atoms are never mapped onto untagged ones.
        """
        mask_arg = self._effective_site_mask(
            active=active,
            surface_only=True,
            exclude_adsorbate_atoms=exclude_adsorbate_atoms,
        )
        if not return_orbits:
            return analysis_site(
                self,
                active=mask_arg,
                max_ncore=max_ncore,
                reduce_method=reduce_method,
                respect_tags=respect_tags,
            )
        reps, counts, groups = _analysis_site_with_orbits(
            self,
            active=mask_arg,
            max_ncore=max_ncore,
            reduce_method=reduce_method,
            respect_tags=respect_tags,
        )
        result = _sites_to_bool_matrix(reps, len(self))
        return result, counts, groups

    @overload
    def get_site_core_idx(
        self,
        max_ncore: int = 3,
        exclude_adsorbate_atoms: bool = False,
        *,
        active: np.ndarray | None = None,
        reduce_method: Literal["wl", "bliss"] = "bliss",
        return_orbits: Literal[False] = False,
        respect_tags: bool = False,
    ) -> np.ndarray: ...

    @overload
    def get_site_core_idx(
        self,
        max_ncore: int = 3,
        exclude_adsorbate_atoms: bool = False,
        *,
        active: np.ndarray | None = None,
        reduce_method: Literal["wl", "bliss"] = "bliss",
        return_orbits: Literal[True],
        respect_tags: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, list[list[tuple[int, ...]]]]: ...

    def get_site_core_idx(
        self,
        max_ncore: int = 3,
        exclude_adsorbate_atoms: bool = False,
        *,
        active: np.ndarray | None = None,
        reduce_method: Literal["wl", "bliss"] = "bliss",
        return_orbits: bool = False,
        respect_tags: bool = False,
    ) -> (
        np.ndarray | tuple[np.ndarray, np.ndarray, list[list[tuple[int, ...]]]]
    ):
        """Return site cores as a compact padded ``int32 (S, W)`` array."""
        mask_arg = self._effective_site_mask(
            active=active,
            surface_only=True,
            exclude_adsorbate_atoms=exclude_adsorbate_atoms,
        )
        sites, counts, groups = _analysis_site_with_orbits(
            self,
            active=mask_arg,
            max_ncore=max_ncore,
            reduce_method=reduce_method,
            respect_tags=respect_tags,
        )
        width = max(1, int(max_ncore))
        if not sites:
            out = np.empty((0, width), dtype=np.int32)
        else:
            out = np.full((len(sites), width), -1, dtype=np.int32)
            for row, site in enumerate(sites):
                if site:
                    out[row, : len(site)] = site
        if return_orbits:
            return out, counts, groups
        return out

    @overload
    def get_site_cores(
        self,
        max_ncore: int = 3,
        *,
        surface_only: bool = True,
        active: np.ndarray | None = None,
        exclude_adsorbate_atoms: bool = False,
        reduce_method: Literal["wl", "bliss"] = "bliss",
        return_orbits: Literal[False] = False,
        respect_tags: bool = False,
    ) -> dict[int, np.ndarray]: ...

    @overload
    def get_site_cores(
        self,
        max_ncore: int = 3,
        *,
        surface_only: bool = True,
        active: np.ndarray | None = None,
        exclude_adsorbate_atoms: bool = False,
        reduce_method: Literal["wl", "bliss"] = "bliss",
        return_orbits: Literal[True],
        respect_tags: bool = False,
    ) -> tuple[
        dict[int, np.ndarray],
        dict[int, np.ndarray],
        dict[int, list[list[tuple[int, ...]]]],
    ]: ...

    def get_site_cores(
        self,
        max_ncore: int = 3,
        *,
        surface_only: bool = True,
        active: np.ndarray | None = None,
        exclude_adsorbate_atoms: bool = False,
        reduce_method: Literal["wl", "bliss"] = "bliss",
        return_orbits: bool = False,
        respect_tags: bool = False,
    ) -> (
        dict[int, np.ndarray]
        | tuple[
            dict[int, np.ndarray],
            dict[int, np.ndarray],
            dict[int, list[list[tuple[int, ...]]]],
        ]
    ):
        """Return unique site cores grouped by size as ``int32 (S_k, k)``."""
        base_mask = self._effective_site_mask(
            active=active,
            surface_only=surface_only,
            exclude_adsorbate_atoms=exclude_adsorbate_atoms,
        )
        sites, counts, groups = _analysis_site_with_orbits(
            self,
            active=base_mask,
            max_ncore=max_ncore,
            reduce_method=reduce_method,
            require_outer=surface_only,
            respect_tags=respect_tags,
        )
        grouped_sites: dict[int, list[tuple[int, ...]]] = {
            k: [] for k in range(1, int(max_ncore) + 1)
        }
        grouped_counts: dict[int, list[int]] = {
            k: [] for k in range(1, int(max_ncore) + 1)
        }
        grouped_groups: dict[int, list[list[tuple[int, ...]]]] = {
            k: [] for k in range(1, int(max_ncore) + 1)
        }
        for site, cnt, grp in zip(sites, counts.tolist(), groups, strict=True):
            k = len(site)
            if k in grouped_sites:
                grouped_sites[k].append(site)
                grouped_counts[k].append(cnt)
                grouped_groups[k].append(grp)
        cores_dict = {
            k: (
                np.asarray(v, dtype=np.int32).reshape(-1, k)
                if v
                else np.empty((0, k), dtype=np.int32)
            )
            for k, v in grouped_sites.items()
        }
        if not return_orbits:
            return cores_dict
        counts_dict = {
            k: np.asarray(v, dtype=np.int64) for k, v in grouped_counts.items()
        }
        return cores_dict, counts_dict, grouped_groups


_REEXPORTS = (
    _analysis_site_indices,
    _analysis_site_with_orbits,
    _collect_site_tuples,
    _orbit_groups_bliss,
    _sites_to_bool_matrix,
    _validate_site_args,
)
