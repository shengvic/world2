"""main_cluster: the bounded grid-cell method returns exactly what the pair-list method returned."""

from __future__ import annotations

import tracemalloc

import numpy as np
import pytest

from world2.proxy.objects import main_cluster


def _reference_main_cluster(pts: np.ndarray, radius: float) -> np.ndarray:
    """Verbatim copy of main_cluster before the bounded method (the pair-list version)."""
    if pts.shape[0] < 8:
        return pts
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree

    pairs = cKDTree(pts).query_pairs(radius, output_type="ndarray")
    if pairs.shape[0] == 0:
        return pts
    n = pts.shape[0]
    g = coo_matrix((np.ones(pairs.shape[0]), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    _, labels = connected_components(g, directed=False)
    best = int(np.argmax(np.bincount(labels)))
    return pts[labels == best]


def _assert_equal(p: np.ndarray, r: float) -> np.ndarray:
    ref = _reference_main_cluster(p, r)
    assert np.array_equal(main_cluster(p, r, max_pairs=0), ref)
    assert np.array_equal(main_cluster(p, r), ref)
    return ref


@pytest.mark.slow
def test_bounded_path_equals_reference_on_clusters() -> None:
    for seed in range(10):
        for r in (0.03, 0.05, 0.11, 0.3):
            rng = np.random.default_rng(seed)
            parts = [
                rng.normal(c, 0.08, (m, 3))
                for c, m in [((0, 0, 0), 300), ((1.0, 0.2, 0), 180), ((-50.3, 20.7, -3.1), 120)]
            ]
            parts.append(rng.uniform(-2, 2, (40, 3)))
            p = np.concatenate(parts)
            p = p[rng.permutation(p.shape[0])]
            _assert_equal(p, r)


def test_tie_between_equal_components_matches_reference() -> None:
    for seed in range(10):
        rng = np.random.default_rng(100 + seed)
        base = rng.normal(0, 0.05, (60, 3))
        p = np.concatenate([base, base + [5.0, 0, 0], base[:30] + [0, 5.0, 0]])
        p = p[rng.permutation(p.shape[0])]
        _assert_equal(p, 0.1)


def test_points_exactly_at_the_radius() -> None:
    for scale in (1.0, 0.5, 0.25, 2.0):
        line = (
            np.array(
                [[i, 0, 0] for i in range(12)] + [[13, 0, 0], [14, 0, 0], [15, 0, 0]] + [[0, 3, k] for k in range(9)],
                dtype=np.float64,
            )
            * scale
        )
        assert _assert_equal(line, 1 * scale).shape[0] == 12
        assert _assert_equal(line, 2 * scale).shape[0] == 15
        assert main_cluster(line, 0.999 * scale, max_pairs=0) is line


def test_duplicates_and_planar_points() -> None:
    rng = np.random.default_rng(7)
    p = np.concatenate([np.repeat(rng.normal(0, 0.05, (20, 3)), 5, axis=0), rng.normal(3, 0.05, (30, 3))])
    _assert_equal(p, 0.1)
    q = np.column_stack([rng.uniform(-1, 1, (400, 2)), np.zeros(400)])
    _assert_equal(q, 0.15)


def test_early_returns_keep_the_input() -> None:
    few = np.zeros((7, 3))
    assert main_cluster(few, 0.5) is few
    assert main_cluster(few, 0.5, max_pairs=0) is few
    far = np.arange(10)[:, None] * np.array([[10.0, 0, 0]])
    assert main_cluster(far, 0.5) is far
    assert main_cluster(far, 0.5, max_pairs=0) is far


def test_dense_blob_stays_in_bounded_memory() -> None:
    pts = np.random.default_rng(3).normal(0, 0.01, (6000, 3))
    tracemalloc.start()
    out = main_cluster(pts, 0.11)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert peak < 64 * 1024 * 1024
    assert np.array_equal(out, pts)
