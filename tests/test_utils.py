"""Tests for ``graphatoms.utils`` (moved out of the package modules)."""

import numpy as np
import pytest
from rdkit import Chem

from graphatoms.utils.bytestool import (
    SUPPORTED_COMPRESS_FORMATS,
    compress,
    decompress,
    hash,
    hash_string,
    random_string,
)
from graphatoms.utils.rdutils import get_sdf_str, get_smiles, smiles2rdmol


@pytest.mark.parametrize("fmt", SUPPORTED_COMPRESS_FORMATS)
def test_compress_decompress(fmt: str) -> None:
    data = random_string(1000)
    assert decompress(compress(data, fmt, "utf-8"), fmt).decode() == data
    assert len(hash_string(data)) == 32


@pytest.mark.parametrize(
    "bonds",
    [[(0, 2), (0, 1)], [(0, 2), (1, 0)], [(0, 2), (1, 0), (0, 1)]],
)
def test_get_smiles_water(bonds: list[tuple[int, int]]) -> None:
    source = np.array([i[0] for i in bonds])
    target = np.array([i[1] for i in bonds])
    result = get_smiles(
        numbers=np.array([8, 1, 1]),
        source=source,
        target=target,
        order=np.ones(len(bonds)),
    )
    assert result == Chem.CanonSmiles("[H]-O-[H]")


def test_get_smiles_benzene() -> None:
    source = np.array([0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5])
    target = np.array([1, 2, 3, 4, 5, 0, 6, 7, 8, 9, 10, 11])
    smi = get_smiles(
        numbers=np.array([6] * 6 + [1] * 6),
        order=np.ones_like(source) * 1.5001,
        source=source,
        target=target,
    )
    assert smi == Chem.CanonSmiles("c1ccccc1")
    assert smiles2rdmol(smi).GetNumAtoms() > 0


# Regression tests: these used to be ``assert`` statements, which vanish
# under ``python -O`` and raised AssertionError instead of ValueError.


def test_compress_rejects_unknown_format() -> None:
    with pytest.raises(ValueError, match="Invalid format"):
        compress("abc", "nope")  # type: ignore[arg-type]


def test_hash_rejects_unknown_algorithm() -> None:
    with pytest.raises(ValueError, match="Invalid algorithm"):
        hash("abc", algo="nope")


def test_get_sdf_str_rejects_bad_shapes() -> None:
    with pytest.raises(ValueError, match="same length"):
        get_sdf_str(np.array([1, 1]), np.array([0]), np.array([1, 0]))
    with pytest.raises(ValueError, match="1D"):
        get_sdf_str(np.array([[1, 1]]), np.array([0]), np.array([1]))


def test_get_smiles_requires_geometry_without_bonds() -> None:
    with pytest.raises(ValueError, match="geometry must be given"):
        get_smiles(numbers=np.array([8, 1, 1]))
