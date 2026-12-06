from pathlib import Path

import numpy as np
import pytest

from _paths import DATA_DIR

from graphatoms.system import SysGraph

data_dir = DATA_DIR / "for-smarts"


@pytest.mark.parametrize("p", list(data_dir.glob("*.npz")))
def test_smarts(p: Path) -> None:
    print(p)
    sys = SysGraph.read_npz(p)
    sys = SysGraph.read_npz(
        p,
        parse_bonds={"method": "raw"},
        is_adsorbate=np.arange(len(sys)) >= 80,
    )
    print(sys)
    print(sys.smarts)
    print("-" * 32)
