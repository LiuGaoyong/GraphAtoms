import numpy as np
import pydantic
import pytest

from graphatoms.system import Cluster, SysGraph
from graphatoms.system.bonds import _canonicalize_pair

#: Alternating bond lengths on a 6-ring.  All atoms are carbon with the same
#: coordination number, so the coloured graph is symmetric: only the bond
#: lengths can tell the structures apart.  This is the case that breaks any
#: key which attaches distances by canonical position.
LENGTHS = [1.34, 1.47] * 3


def ring_data(lengths: list[float] | None = None) -> dict:
    """Regular hexagon of carbon atoms, optionally decorated with lengths."""
    theta = np.arange(6) * np.pi / 3
    positions = (
        np.column_stack([np.cos(theta), np.sin(theta), np.zeros(6)]) * 1.4
    )
    data = {
        "numbers": [6] * 6,
        "positions": positions,
        "pair": np.column_stack([np.arange(6), (np.arange(6) + 1) % 6]),
    }
    if lengths is not None:
        data["distance"] = np.asarray(lengths, dtype="float32")
    return data


def relabel(data: dict, permutation: list[int]) -> dict:
    """Same physical structure, atoms renamed so that new L == old p[L]."""
    p = np.asarray(permutation)
    inverse = np.argsort(p)
    lengths = data.get("distance")
    pair, distances = [], []
    for k, (i, j) in enumerate(np.asarray(data["pair"])):
        pair.append((int(p[i]), int(p[j])))
        if lengths is not None:
            distances.append(float(lengths[k]))
    result = {
        "numbers": np.asarray(data["numbers"])[inverse],
        "positions": np.asarray(data["positions"])[inverse],
        "pair": pair,
    }
    if lengths is not None:
        result["distance"] = distances
    return result


def bond_length_map(obj: SysGraph) -> dict[tuple[int, int], float]:
    assert obj.pair is not None
    assert obj.distance is not None
    return {
        (int(row[0]), int(row[1])): float(d)
        for row, d in zip(obj.pair, obj.distance, strict=True)
    }


def test_distance_field():
    obj = SysGraph.from_dict(ring_data(LENGTHS))
    assert obj.distance is not None
    assert obj.distance.dtype == np.float32
    assert obj.distance.shape == (obj.nbonds,)
    # Every bond keeps its own length after the canonicalization of `pair`.
    source = ring_data(LENGTHS)
    expected = {
        tuple(sorted(map(int, row))): float(d)
        for row, d in zip(source["pair"], source["distance"], strict=True)
    }
    assert bond_length_map(obj) == expected


def test_distance_length_mismatch():
    with pytest.raises(pydantic.ValidationError, match="distance"):
        SysGraph.from_dict(ring_data(LENGTHS[:-1]))
    with pytest.raises(pydantic.ValidationError, match="distance"):
        # a per-bond array is also invalid when there is no bond at all
        SysGraph.from_dict({**ring_data(), "pair": None, "distance": [1.4]})


def test_canonicalize_pair_take():
    pair = np.array([[3, 1], [2, 0], [1, 0]], dtype="int32")
    values = np.array([30.0, 20.0, 10.0], dtype="float32")
    normalized, take = _canonicalize_pair(pair)
    assert normalized.tolist() == [[0, 1], [0, 2], [1, 3]]
    assert np.array_equal(values[take], np.array([10.0, 20.0, 30.0]))
    # Duplicated rows collapse to their first occurrence.
    pair = np.array([[0, 1], [1, 0], [0, 2]], dtype="int32")
    normalized, take = _canonicalize_pair(pair)
    assert normalized.tolist() == [[0, 1], [0, 2]]
    assert take.tolist() == [0, 2]


@pytest.mark.parametrize("method", ["bliss", "weisfeiler_lehman"])
def test_distance_key_is_relabel_invariant(method: str):
    data = ring_data(LENGTHS)
    base = SysGraph.from_dict(data)
    keys = {base.get_canonical_key(method, distance_digits=2)}
    for permutation in (
        [1, 2, 3, 4, 5, 0],
        [3, 0, 5, 1, 2, 4],
        [5, 4, 3, 2, 1, 0],
        [2, 5, 1, 0, 4, 3],
    ):
        other = SysGraph.from_dict(relabel(data, permutation))
        assert other.hash == base.hash
        keys.add(other.get_canonical_key(method, distance_digits=2))
    assert len(keys) == 1


@pytest.mark.parametrize("method", ["bliss", "weisfeiler_lehman"])
def test_distance_key_discrimination(method: str):
    base = SysGraph.from_dict(ring_data(LENGTHS))
    key = base.get_canonical_key(method, distance_digits=2)
    # 0.0005 A is below the 0.01 A bin width: same key.
    near = list(LENGTHS)
    near[0] += 0.0005
    assert (
        SysGraph.from_dict(ring_data(near)).get_canonical_key(
            method, distance_digits=2
        )
        == key
    )
    # 0.02 A is above the bin width: different key.
    far = list(LENGTHS)
    far[0] += 0.02
    obj_far = SysGraph.from_dict(ring_data(far))
    assert obj_far.get_canonical_key(method, distance_digits=2) != key
    # ... but the purely topological hash still collapses both.
    assert obj_far.hash == base.hash
    assert (
        SysGraph.from_dict(ring_data(near)).hash
        == SysGraph.from_dict(ring_data(far)).hash
    )


@pytest.mark.parametrize("method", ["bliss", "weisfeiler_lehman"])
def test_distance_digits_none_is_backward_compatible(method: str):
    with_distance = SysGraph.from_dict(ring_data(LENGTHS))
    without = SysGraph.from_dict(ring_data())
    assert with_distance.get_canonical_key(method) == without.get_canonical_key(
        method
    )
    assert with_distance.get_canonical_key(
        method, distance_digits=None
    ) == without.get_canonical_key(method)
    assert with_distance.hash == without.hash
    assert with_distance.hash == with_distance.get_canonical_key(
        "weisfeiler_lehman"
    )


@pytest.mark.parametrize("method", ["bliss", "weisfeiler_lehman"])
def test_distance_digits_requires_distance(method: str):
    obj = SysGraph.from_dict(ring_data())
    with pytest.raises(ValueError, match="distance"):
        obj.get_canonical_key(method, distance_digits=2)
    with pytest.raises(ValueError, match="distance"):
        obj.get_distance_signature()


def test_invalid_distance_digits():
    obj = SysGraph.from_dict(ring_data(LENGTHS))
    for digits in (-1, 1.5, "2", True):
        with pytest.raises(ValueError, match="distance_digits"):
            obj.get_canonical_key("bliss", distance_digits=digits)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="distance_digits"):
            obj.get_distance_signature(digits)  # type: ignore[arg-type]


def test_distance_signature_is_relabel_invariant():
    data = ring_data(LENGTHS)
    base = SysGraph.from_dict(data)
    signature = base.get_distance_signature(2)
    for permutation in ([1, 0, 3, 2, 5, 4], [4, 5, 0, 1, 2, 3]):
        other = SysGraph.from_dict(relabel(data, permutation))
        assert other.get_distance_signature(2) == signature


def test_distance_from_positions():
    obj = SysGraph.from_dict(ring_data())
    lengths = obj.get_bond_distance_from_positions()
    assert lengths.dtype == np.float32
    assert np.allclose(lengths, 1.4, atol=1e-5)
    assert lengths.shape == (obj.nbonds,)


def test_distance_from_positions_minimum_image():
    data = {
        "numbers": [29, 29],
        "positions": [[0.0, 0.0, 0.0], [2.9, 0.0, 0.0]],
        "pair": [[0, 1]],
        "cell": np.eye(3) * 3.0,
        "pbc": [True, True, True],
    }
    obj = SysGraph.from_dict(data)
    assert np.allclose(obj.get_bond_distance_from_positions(), 0.1, atol=1e-5)


def test_distance_roundtrip_igraph():
    obj = SysGraph.from_dict(ring_data(LENGTHS))
    other = SysGraph.from_igraph(obj.to_igraph())
    assert other.distance is not None
    assert bond_length_map(other) == bond_length_map(obj)
    assert other.hash == obj.hash
    assert other.get_canonical_key(
        "bliss", distance_digits=2
    ) == obj.get_canonical_key("bliss", distance_digits=2)


def test_distance_recomputed_on_update_geometry():
    plain_obj = SysGraph.from_dict(ring_data())
    # distances consistent with the geometry
    obj = SysGraph.from_dict(
        {
            **plain_obj.to_dict(),
            "distance": plain_obj.get_bond_distance_from_positions(),
        }
    )
    other = obj.update_geometry(obj.positions * 1.01)
    assert other.distance is not None and obj.distance is not None
    assert np.allclose(other.distance, obj.distance * 1.01, atol=1e-4)
    # An object without `distance` stays without it.
    assert (
        plain_obj.update_geometry(plain_obj.positions * 1.01).distance is None
    )


def test_distance_serialization_roundtrip(tmp_path):
    obj = SysGraph.from_dict(ring_data(LENGTHS))
    assert obj.distance is not None and obj.pair is not None
    # json / str
    other = SysGraph.from_str(obj.to_str())
    assert other.distance is not None and other.pair is not None
    assert np.array_equal(other.distance, obj.distance)
    assert np.array_equal(other.pair, obj.pair)
    # npz
    path = obj.write_npz(tmp_path / "graph.npz")
    from_npz = SysGraph.read_npz(path)
    assert from_npz.distance is not None and from_npz.pair is not None
    assert np.array_equal(from_npz.distance, obj.distance)
    assert np.array_equal(from_npz.pair, obj.pair)
    assert from_npz.get_canonical_key(
        "bliss", distance_digits=2
    ) == obj.get_canonical_key("bliss", distance_digits=2)


def test_cluster_selection_keeps_distance_aligned():
    # 6 atoms / 6 bonds: per-atom and per-bond lengths coincide, so a length
    # based discriminator would slice `distance` as an atom array.
    big = SysGraph.from_dict({**ring_data(LENGTHS), "is_fix": [False] * 6})
    cluster = Cluster.from_dict(Cluster.select2dct(big, np.asarray([0, 1, 2])))
    assert cluster.nbonds == 2
    assert cluster.distance is not None
    assert cluster.distance.shape == (2,)
    assert np.allclose(cluster.distance, [1.34, 1.47], atol=1e-5)


def test_distance_key_does_not_poison_hashes():
    # The distance aware WL run must not overwrite the cached topology-only
    # `hashes` field, otherwise `hash` would silently become geometry aware.
    obj = SysGraph.from_dict(ring_data(LENGTHS))
    topology_hashes = list(obj.get_weisfeiler_lehman_hashes())
    topology_key = obj.hash
    obj.get_canonical_key("weisfeiler_lehman", distance_digits=2)
    obj.get_canonical_key("bliss", distance_digits=2)
    assert obj.hashes == topology_hashes
    assert obj.hash == topology_key


def test_edge_weighted_key_keeps_legacy_bytes_and_handles_overflow() -> None:
    from ase.build import fcc111, molecule

    from graphatoms.system import System
    from graphatoms.system._canonical import canonical_key_from_arrays

    # Ordinary distance_digits keep the historical integer edge colours.
    etoh = System.from_ase(molecule("CH3CH2OH"))
    etoh = etoh.model_copy(
        update={"distance": etoh.get_bond_distance_from_positions()}
    )
    slab = System.from_ase(fcc111("Pt", size=(3, 3, 3), vacuum=10.0))
    slab = slab.model_copy(
        update={"distance": slab.get_bond_distance_from_positions()}
    )
    for s, digits, legacy in (
        (etoh, 2, "60e34dea66df6ea15a654fbd8c9685fe"),
        (etoh, 6, "8890a16c164cffd3512837f6d29b04d2"),
        (slab, 2, "d6595d201a5327fee49f721d5ad5f044"),
    ):
        key = s.get_canonical_key(
            "bliss", distance_digits=digits, distance_mode="edge"
        )
        assert key == legacy

    # Very large distance_digits (previous int64 overflow) still separate
    # distinct bond lengths.
    nums = np.array([6, 8], dtype=np.int32)
    pair = np.array([[0, 1]], dtype=np.int32)
    keys = [
        canonical_key_from_arrays(
            nums,
            pair,
            distances=np.array([d]),
            distance_digits=20,
            distance_mode="edge",
        )
        for d in (1.13, 2.50)
    ]
    assert keys[0] != keys[1]
    for bad in (-1.0, float("nan")):
        with pytest.raises(ValueError, match="finite and non-negative"):
            canonical_key_from_arrays(
                nums,
                pair,
                distances=np.array([bad]),
                distance_digits=2,
                distance_mode="edge",
            )
