import numpy as np


def test_auto_budget_requires_usable_alpha_and_preserves_point_count():
    from examples.fit_multiview import budget_seed_ids, has_object_masks
    mixed = np.array([[0, 1]], np.uint8)
    assert has_object_masks([(None, mixed)])
    for alpha in (None, np.zeros_like(mixed), np.ones_like(mixed)):
        assert not has_object_masks([(None, alpha)])
    assert not has_object_masks([(None, mixed), (None, None)])
    keep = np.array([False, True, False, True, True])
    ids, facts = budget_seed_ids(5, keep, 2, "silhouette", 64, preserve_budget=True)
    np.testing.assert_array_equal(ids, [1, 3])
    assert facts["mode"] == "silhouette"
    ids, facts = budget_seed_ids(5, keep, 4, "silhouette", 64, preserve_budget=True)
    np.testing.assert_array_equal(ids, [0, 1, 2, 3])
    assert facts["fallback"] == "insufficient_survivors" and facts["admitted_before_cap"] == 3
    ids, facts = budget_seed_ids(5, keep, 4, "silhouette", 64, preserve_budget=False)
    np.testing.assert_array_equal(ids, [1, 3, 4])
