from typing import Literal, Self

import numpy as np
from pydantic import model_validator

from graphatoms.system.graph import SysGraph
from graphatoms.utils.bytestool import hash_string


class System(SysGraph):
    """A full system: a ``SysGraph`` without stored coordination."""

    @model_validator(mode="after")
    def __some_keys_should_be_none(self) -> Self:
        msg = "The `{:s}` should be None for " + f"{self.__class__.__name__}."
        if self.coordination is not None:
            raise ValueError(msg.format("coordination"))
        return self

    def get_site_core(
        self,
        max_ncore: int = 3,
        exclude_adsorbate_atoms: bool = False,
        *,
        reduce_method: Literal["wl", "bliss"] = "wl",
    ) -> np.ndarray:
        """Get the site core for the adsorption process."""
        result = analysis_site(
            self,  # type: ignore
            active=self.is_outer,
            max_ncore=max_ncore,
            reduce_method=reduce_method,
        )
        if exclude_adsorbate_atoms and self.is_adsorbate is not None:
            not_adsorbate = np.logical_not(self.is_adsorbate)
            result = np.logical_and(result, not_adsorbate)
        return result


def analysis_site(
    sys: System,
    active: np.ndarray | None = None,
    max_ncore: int = 3,
    *,
    reduce_method: Literal["wl", "bliss"] = "wl",
) -> np.ndarray:
    """A helper function for analysis of `graphatoms.system.System`."""
    if sys.pair is None or sys.is_outer is None:
        raise ValueError("Please run analysis first on the System.")
    if not 0 <= max_ncore <= 6:
        raise ValueError(f"max_ncore must be in [0, 6], got {max_ncore}.")
    if active is None:
        active = sys.is_outer
    else:
        active0 = sys.is_outer
        if active.shape != active0.shape:
            raise ValueError(
                f"`active` has shape {active.shape}, expected {active0.shape}."
            )
        active = active & active0
    assert isinstance(active, np.ndarray)  # noqa: S101 - type narrowing
    natoms = len(sys)
    is_active = np.asarray(active, dtype=bool)
    singles = np.flatnonzero(is_active)
    if max_ncore >= 2:
        pair = np.asarray(sys.pair, dtype=int).reshape(-1, 2)
        pairs = pair[is_active[pair[:, 0]] & is_active[pair[:, 1]]]
    else:
        pairs = np.empty((0, 2), dtype=int)
    nrow = len(singles) + len(pairs)
    if nrow == 0:
        # Keep the old `np.asarray([])` result for "no active atom".
        result = np.asarray([])
    else:
        # One row per single-atom site, then one per active bond, in the
        # same order as the former per-site `np.isin` masks.
        result = np.zeros((nrow, natoms), dtype=bool)
        result[np.arange(len(singles)), singles] = True
        rows = np.arange(len(singles), nrow)
        result[rows, pairs[:, 0]] = True
        result[rows, pairs[:, 1]] = True
    if max_ncore >= 3:
        result_2 = sys.get_chordless_cycles(
            batch_nbr_order=0,
            max_ncore=max_ncore,  # type: ignore
            batch=active,
        )
        if result_2.size:
            result = (
                np.vstack([result, result_2])
                if result.size
                else np.asarray(result_2, dtype=bool)
            )
    if result.size == 0:
        return result
    if reduce_method == "bliss":
        from graphatoms.system.local_key import marked_core_key

        hashes = [
            marked_core_key(sys, np.flatnonzero(site)) for site in result
        ]
    elif reduce_method == "wl":
        atom_hashes = sys.hashes
        hashes = [
            hash_string(
                "-".join([atom_hashes[i] for i in np.flatnonzero(site)]),
            )
            for site in result
        ]
    else:
        raise ValueError(
            f"reduce_method must be 'wl' or 'bliss', got {reduce_method!r}."
        )
    _, idx = np.unique(hashes, return_index=True)
    return result[idx]
