from typing import Self

import numpy as np
from pydantic import model_validator

from graphatoms.system.graph import SysGraph
from graphatoms.utils.bytestool import hash_string


class System(SysGraph):
    @model_validator(mode="after")
    def __some_keys_should_be_none(self) -> Self:
        msg = "The `{:s}` should be None for " + f"{self.__class__.__name__}."
        assert self.coordination is None, msg.format("coordination")
        return self

    def get_site_core(
        self,
        max_ncore: int = 3,
        exclude_adsorbate_atoms: bool = False,
    ) -> np.ndarray:
        """Get the site core for the adsorption process."""
        result = analysis_site(
            self,  # type: ignore
            active=self.is_outer,
            max_ncore=max_ncore,
        )
        if exclude_adsorbate_atoms and self.is_adsorbate is not None:
            not_adsorbate = np.logical_not(self.is_adsorbate)
            result = np.logical_and(result, not_adsorbate)
        return result


def analysis_site(
    sys: System,
    active: np.ndarray | None = None,
    max_ncore: int = 3,
) -> np.ndarray:
    """A helper function for analysis of `graphatoms.system.System`."""
    assert sys.pair is not None, "Please run analysis first on the System."
    assert sys.is_outer is not None, "Please run analysis first on the System."
    assert 0 <= max_ncore <= 6, "max_ncore must be greater than or equal to 0."
    if active is None:
        active = sys.is_outer
    else:
        active0 = sys.is_outer
        assert active.shape == active0.shape
        active = active & active0
    assert isinstance(active, np.ndarray)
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
        result = np.vstack([result, result_2])
    atom_hashes = sys.hashes
    hashes = [
        hash_string(
            "-".join([atom_hashes[i] for i in np.flatnonzero(site)]),
        )
        for site in result
    ]
    _, idx = np.unique(hashes, return_index=True)
    return result[idx]
