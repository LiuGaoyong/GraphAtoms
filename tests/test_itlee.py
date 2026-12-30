import numpy as np
import pytest
from ase.cluster import Octahedron
from scipy.spatial.transform import Rotation as Rot

from graphatoms.geometry.itlee import (
    delta_from_energy_error,
    itlee_check_permutation,
    itlee_equiv,
    max_safe_delta,
)
from graphatoms.system import Cluster, System
from graphatoms.system.bonds import matchmode2nmatch


@pytest.fixture(scope="module")
def system() -> System:
    return System.from_ase(
        Octahedron("Pd", 8),
        parse_atoms_is_outer_or_not=True,
    )


@pytest.fixture(scope="module")
def cluster(system: System) -> Cluster:
    return Cluster.from_select(
        system,
        np.array([0]),
        method="hop",
        max_moved_threshold=1,
        env_threshold=2,
    )


def _random_cloud(
    n: int = 8,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    ref = rng.normal(size=(n, 3))
    cur = ref + rng.normal(scale=0.002, size=ref.shape)
    rotation = Rot.random(rng=np.random.default_rng(seed)).as_matrix()
    cur = cur @ rotation.T + np.array([1.0, 2.0, 3.0])
    return ref, cur, rotation


class Test_ITLEECore:
    def test_rotation_translation_permutation(self) -> None:
        ref, cur, _ = _random_cloud()
        rng = np.random.default_rng(1)
        permutation = rng.permutation(len(ref))
        result = itlee_equiv(ref, cur[permutation], 0.05)
        assert result is not None
        assert result.l2 <= 0.05
        assert np.array_equal(result.permutation, np.argsort(permutation))

    def test_noise_threshold(self) -> None:
        ref, cur, _ = _random_cloud()
        assert itlee_equiv(ref, cur, 0.05) is not None
        rng = np.random.default_rng(2)
        bad = cur + rng.normal(scale=0.5, size=cur.shape)
        assert itlee_equiv(ref, bad, 0.02) is None

    def test_colors_reject(self) -> None:
        ref, cur, _ = _random_cloud()
        colors = np.array([0, 0, 0, 0, 1, 1, 1, 1])
        bad = colors.copy()
        bad[0] = 1
        result = itlee_equiv(
            ref,
            cur,
            0.05,
            ref_colors=colors,
            cur_colors=bad,
        )
        assert result is None

    def test_reflection(self) -> None:
        ref, cur, _ = _random_cloud()
        mirrored = cur.copy()
        mirrored[:, 0] *= -1.0
        assert itlee_equiv(ref, mirrored, 0.05) is None
        assert (
            itlee_equiv(
                ref,
                mirrored,
                0.05,
                allow_reflection=True,
            )
            is not None
        )

    def test_check_permutation(self) -> None:
        ref, cur, _ = _random_cloud()
        result = itlee_check_permutation(
            ref,
            cur,
            np.arange(len(ref)),
            0.05,
        )
        assert result is not None
        assert result.l2 <= 0.05
        assert result.transform(cur).shape == ref.shape

    def test_bounds_and_energy_error(self) -> None:
        ref, _, _ = _random_cloud()
        assert max_safe_delta(ref) > 0
        assert delta_from_energy_error(10.0, 0.05) == pytest.approx(
            np.sqrt(2 * 0.05 / 10.0)
        )
        with pytest.raises(ValueError):
            delta_from_energy_error(0.0, 0.05)

    def test_unequal_sizes(self) -> None:
        ref, cur, _ = _random_cloud()
        assert itlee_equiv(ref, cur[:-1], 0.05) is None

    def test_ambiguous_delta(self) -> None:
        ref = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
        with pytest.warns(RuntimeWarning, match="ambiguous"):
            result = itlee_equiv(ref, ref, 2.0)
        assert result is not None
        assert result.ambiguous is True


class Test_SysGraphEquivalence:
    def test_graph_and_itlee(self, cluster: Cluster) -> None:
        rotation = Rot.random(rng=np.random.default_rng(3)).as_matrix()
        dct = cluster.to_dict()
        dct.pop("hashes", None)
        dct["positions"] = cluster.positions @ rotation.T + np.array([1, 2, 3])
        other = Cluster.model_validate(dct)

        assert cluster.is_equivalent(other, method="graph")
        assert cluster.is_equivalent(
            other,
            method="itlee",
            tolerance=0.01,
            use_hash_bucket=False,
        )

    def test_hash_veto_and_geometry(self, cluster: Cluster) -> None:
        dct = cluster.to_dict()
        dct.pop("hashes", None)
        dct["coordination"] = (cluster.CN_MATRIX + 1).astype("uint8")
        other = Cluster.model_validate(dct)
        assert other.hash != cluster.hash

        # L0 hash veto reports a false-new environment.
        assert not cluster.is_equivalent(
            other,
            method="itlee",
            tolerance=0.05,
            use_hash_bucket=True,
        )
        # Bypassing the veto recovers the geometric equivalence.
        assert cluster.is_equivalent(
            other,
            method="itlee",
            tolerance=0.05,
            use_hash_bucket=False,
        )
        # The graphs themselves differ.
        assert not cluster.is_equivalent(
            other,
            method="graph",
            use_hash_bucket=False,
        )

    def test_tolerance_min(self, cluster: Cluster) -> None:
        dct = cluster.to_dict()
        dct.pop("hashes", None)
        rng = np.random.default_rng(4)
        dct["positions"] = cluster.positions + rng.normal(
            scale=0.01, size=cluster.positions.shape
        )
        other = Cluster.model_validate(dct)
        result = cluster.get_itlee_equiv(
            other,
            0.2,
            other_tolerance=0.001,
        )
        assert result is None

    def test_unequal_graph(self, cluster: Cluster) -> None:
        assert not cluster.is_equivalent(
            System.from_ase(Octahedron("Pd", 2)),
            method="graph",
        )


class Test_MatchTolerance:
    def test_exact_unchanged(self, system: System, cluster: Cluster) -> None:
        with pytest.warns(UserWarning, match="tolerance=None"):
            matching = system.get_match_mode(
                cluster, algorithm="lad", use_itlee=True
            )
        assert isinstance(matching, np.ndarray)
        assert matching.shape == (48, len(cluster))
        assert matchmode2nmatch(matching) == 6

    def test_stale_coordination(self, system: System, cluster: Cluster) -> None:
        dct = cluster.to_dict()
        dct.pop("hashes", None)
        dct["coordination"] = (cluster.CN_MATRIX + 1).astype("uint8")
        pattern = Cluster.model_validate(dct)
        with pytest.warns(UserWarning, match="tolerance=None"):
            assert system.get_match_mode(pattern, use_itlee=True) is None
        matching = system.get_match_mode(
            pattern,
            tolerance=0.05,
            return_metrics=True,
            use_itlee=True,
        )
        assert isinstance(matching, list)
        assert len(matching) > 0
        assert all(np.isfinite(rmsd) for _, rmsd in matching)
        assert min(rmsd for _, rmsd in matching) < 0.05

    def test_geometry_reject(self, system: System, cluster: Cluster) -> None:
        dct = cluster.to_dict()
        dct.pop("hashes", None)
        positions = cluster.positions.copy()
        positions[0] += np.array([5.0, 0.0, 0.0])
        dct["positions"] = positions
        pattern = Cluster.model_validate(dct)
        assert (
            system.get_match_mode(
                pattern,
                tolerance=0.05,
                return_metrics=True,
                use_itlee=True,
            )
            is None
        )

    def test_negative_tolerance(self, system: System, cluster: Cluster) -> None:
        with pytest.raises(ValueError):
            system.get_match_mode(cluster, tolerance=-0.1, use_itlee=True)

    def test_tolerant_return_options(
        self, system: System, cluster: Cluster
    ) -> None:
        dct = cluster.to_dict()
        dct.pop("hashes", None)
        dct["coordination"] = (cluster.CN_MATRIX + 1).astype("uint8")
        pattern = Cluster.model_validate(dct)

        count = system.get_match_mode(
            pattern,
            tolerance=0.05,
            only_count=True,
            return_match_target=False,
            use_itlee=True,
        )
        assert isinstance(count, int) and count >= 1

        mapping = system.get_match_mode(
            pattern,
            tolerance=0.05,
            return_match_target=False,
            use_itlee=True,
        )
        assert isinstance(mapping, np.ndarray)
        assert mapping.shape[1] == len(pattern)

        vf2 = system.get_match_mode(
            pattern,
            tolerance=0.05,
            algorithm="vf2",
            return_metrics=True,
            use_itlee=True,
        )
        assert isinstance(vf2, list) and len(vf2) > 0


if __name__ == "__main__":
    pytest.main([__file__, "-s"])


def test_itlee_match_counts_ignore_cell_boundary() -> None:
    # Regression: ITLEE used raw Cartesian coordinates, so a site whose
    # cluster crosses the periodic boundary looked distorted and matched
    # fewer times than an equivalent site in the middle of the cell.
    from ase.build import fcc111

    slab = System.from_ase(fcc111("Pt", (4, 4, 4), vacuum=8.0))
    counts = set()
    for i in np.flatnonzero(slab.CN == 9):
        sub = np.array(
            sorted({int(i), *slab.get_neighbors(np.array([i])).tolist()})
        )
        pattern = Cluster.select(
            slab, sub_idxs=sub, movefixtag=np.zeros(len(sub), dtype=int)
        )
        counts.add(
            slab.get_match_mode(
                pattern,
                use_itlee=True,
                tolerance=0.1,
                only_count=True,
                relax_coordination=False,
            )
        )
    assert len(counts) == 1


def test_itlee_search_has_no_recursion_limit() -> None:
    # Regression: the permutation search recursed once per atom and hit
    # RecursionError for clusters above ~1000 atoms.
    a = Octahedron("Pt", 12).positions  # 1156 atoms
    perm = np.random.default_rng(5).permutation(len(a))
    b = a[perm] + 1.0
    res = itlee_equiv(a, b, 0.05)
    assert res is not None
    # The octahedron is symmetric, so any symmetry-equivalent mapping is a
    # valid answer; it must be a bijection that aligns the two clouds.
    assert sorted(res.permutation.tolist()) == list(range(len(a)))
    assert res.rmsd < 1e-6


@pytest.mark.parametrize("allow_reflection", [False, True])
def test_itlee_check_rows_matches_scalar(allow_reflection) -> None:
    from graphatoms.geometry.itlee import itlee_check_rows

    rng = np.random.default_rng(1)
    ref = rng.normal(size=(10, 3)) * 2
    cur = np.stack(
        [
            Rot.random(rng=np.random.default_rng(i)).apply(ref)
            * (-1 if i % 7 == 0 else 1)
            + rng.normal(scale=s, size=ref.shape)
            for i, s in enumerate(rng.uniform(0, 0.08, 100))
        ]
    )
    valid, rmsd = itlee_check_rows(
        ref, cur, 0.1, allow_reflection=allow_reflection
    )
    for v, r, c in zip(valid, rmsd, cur, strict=True):
        one = itlee_check_permutation(
            ref, c, np.arange(10), 0.1, allow_reflection=allow_reflection
        )
        assert v == (one is not None)
        if one is not None:
            assert r == pytest.approx(one.rmsd, abs=1e-12)


def test_itlee_normal_guard_handles_rank_degenerate_point_clouds() -> None:
    from graphatoms.geometry.itlee import (
        itlee_check_permutation,
        itlee_check_rows,
        itlee_equiv,
    )

    # Rank-0 (single atom): shortest-arc aligns arbitrary normals.
    p1 = np.array([[0.0, 0.0, 0.0]])
    res1 = itlee_equiv(
        p1,
        p1 + 1.0,
        delta=0.1,
        normal_ref=[0.0, 0.0, 1.0],
        normal_cur=[0.0, 0.0, -1.0],
        max_normal_angle=30.0,
    )
    assert res1 is not None
    assert (
        float(np.dot([0.0, 0.0, 1.0], res1.rotation @ [0.0, 0.0, -1.0])) > 0.999
    )

    # Rank-1 bond along z cannot flip -z -> +z with a fixed permutation.
    p_z = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 2.0]])
    assert (
        itlee_check_permutation(
            p_z,
            p_z,
            [0, 1],
            delta=0.1,
            normal_ref=[0.0, 0.0, 1.0],
            normal_cur=[0.0, 0.0, -1.0],
            max_normal_angle=60.0,
        )
        is None
    )
    # Rank-1 bond along x: a 180-degree axial spin aligns -z -> +z.
    p_x = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    res_x = itlee_check_permutation(
        p_x,
        p_x,
        [0, 1],
        delta=0.1,
        normal_ref=[0.0, 0.0, 1.0],
        normal_cur=[0.0, 0.0, -1.0],
        max_normal_angle=30.0,
    )
    assert res_x is not None
    assert (
        float(np.dot([0.0, 0.0, 1.0], res_x.rotation @ [0.0, 0.0, -1.0]))
        > 0.999
    )

    # Near-planar rank-3 ripple under O(3): the opposite-handed solution
    # satisfies the normal guard while staying within delta.
    ref_np = np.array(
        [
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [1.0, 1.8, 0.01],
            [1.0, -1.2, -0.01],
        ]
    )
    cur_np = ref_np.copy()
    cur_np[:, 1] *= -1.0
    cur_np[:, 2] *= -1.0
    kwargs = {
        "allow_reflection": True,
        "normal_ref": [0.0, 0.0, 1.0],
        "normal_cur": [0.0, 0.0, 1.0],
        "max_normal_angle": 45.0,
    }
    res_np = itlee_check_permutation(
        ref_np, cur_np, [0, 1, 2, 3], delta=0.2, **kwargs
    )
    assert res_np is not None
    assert (
        float(np.dot([0.0, 0.0, 1.0], res_np.rotation @ [0.0, 0.0, 1.0])) > 0.99
    )
    valid_batch, _ = itlee_check_rows(
        ref_np, cur_np[None, :, :], delta=0.2, **kwargs
    )
    assert valid_batch.tolist() == [True]


def test_itlee_check_rows_warns_when_candidate_collapses_below_delta() -> None:
    from graphatoms.geometry.itlee import itlee_check_rows

    ref = np.array([[0.0, 0.0, 0.0], [2.5, 0.0, 0.0], [0.0, 2.5, 0.0]])
    collapsed = np.array(
        [
            ref,
            [[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.0, 2.5, 0.0]],
        ]
    )
    with pytest.warns(RuntimeWarning, match="ambiguous"):
        ok, _ = itlee_check_rows(ref, collapsed, delta=0.3)
    assert bool(ok[0]) and not bool(ok[1])
