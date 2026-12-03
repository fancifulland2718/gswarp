"""Seed footprints, odd alpha-mask edges, unknown views, and occupied mip cells."""
import os
from itertools import product

import numpy as np
import pytest

from gswarp._internal.silhouette import integral_seed_mask, silhouette_queries


def ortho():
    p = np.eye(4)
    p[3, 2] = .5
    return p


def test_perspective_cover_contains_projected_corners():
    rng = np.random.default_rng(82)
    points = rng.uniform(-.5, .5, (45, 3))
    p = ortho()
    p[2, 3] = .25
    p[1, 0], p[0, 1], p[2, 2] = -.12, .18, .15
    size = np.array([137, 103])
    extent = .07
    _, cells = next(silhouette_queries(points, [(p, np.zeros(size[::-1], np.uint8))], extent))
    assert (cells[:, 4] >= 0).all()
    side = (1 << cells[:, 4:5])
    for signs in product((-1, 1), repeat=3):
        corner = points + extent * np.array(signs)
        clip = corner @ p[:3] + p[3]
        pixel = ((clip[:, :2] / clip[:, 3:4] + 1) * size - 1) / 2
        assert (np.floor(pixel) >= cells[:, :2] * side).all()
        assert (np.ceil(pixel) < (cells[:, 2:4] + 1) * side).all()


def odd_edge_case():
    h, w = 193, 257
    alpha = np.zeros((h, w), dtype=np.uint8)
    alpha[-1, -1] = 1
    points = np.array([[1-1/w, 1-1/h, 0], [0, 0, 0], [1.1, 0, 0], [0, 0, -1]])
    return points, [(ortho(), alpha)], [True, False, True, True]


def test_integral_includes_last_texel_and_preserves_unknown_views():
    pts, views, expected = odd_edge_case()
    np.testing.assert_array_equal(integral_seed_mask(pts, views, half_extent=.001, device="cpu"), expected)
    assert integral_seed_mask(pts[:0], views, half_extent=.001, device="cpu").size == 0
    with pytest.raises(ValueError, match="at least one"):
        integral_seed_mask(pts, [], half_extent=.001, device="cpu")


def test_vulkan_spd_selects_the_reference_ids():
    ti = pytest.importorskip("taichi_forge")
    headers, compiler = os.getenv("TI_TEST_SPD_SOURCE"), os.getenv("TI_TEST_SPD_GLSLANG")
    if not (headers and compiler and ti.lang.misc.is_arch_supported(ti.vulkan)):
        pytest.skip("requires Vulkan and the configured standalone SPD compiler inputs")
    from gswarp.forge import silhouette_seed_mask
    ti.init(arch=ti.vulkan, enable_fallback=False)
    try:
        pts, views, expected = odd_edge_case()
        select = lambda xyz, masks, radius: silhouette_seed_mask(
            xyz, masks, half_extent=radius, source_path=headers, compiler_path=compiler)
        np.testing.assert_array_equal(select(pts, views, .001), expected)
        rng = np.random.default_rng(12)
        pts = rng.uniform(-1.1, 1.1, (400, 3))
        views = [(ortho(), (rng.random((h, w)) > .998).astype(np.uint8)) for h, w in ((97, 129), (97, 129), (65, 1))]
        views.append((ortho(), np.ones((1, 1), dtype=np.uint8)))
        ref = integral_seed_mask(pts, views, half_extent=.031, device="cpu")
        assert 0 < ref.sum() < len(pts)
        np.testing.assert_array_equal(select(pts, views, .031), ref)
    finally:
        ti.reset()
