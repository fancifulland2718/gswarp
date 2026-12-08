"""Point-capacity retirement preserves model, semantic and active-lease boundaries."""

from collections import Counter
from contextlib import contextmanager
import os
from pathlib import Path
import sys
import unittest

import test_forge_private_scratch as fixtures


class PointRetirementTests(fixtures.PrivateScratchTests):
    @contextmanager
    def points(self, domain, count, *values):
        bindings = self.storage._PointBindings(domain, count)
        bindings.declare(values)
        token = self.storage._point_bindings.set(bindings)
        try:
            yield bindings
        finally:
            self.storage._point_bindings.reset(token)

    def lease(self, domain, count, *, declared=True):
        import torch

        value = torch.zeros(count, 2)
        leases = {}
        with self.points(domain, count, *((value,) if declared else ())):
            row = self.pool.lease_tensor(value, self.storage.ti.math.vec2, (count,), Counter(), leases)
        return row, leases

    def test_retire_only_idle_old_capacity_of_one_model(self):
        a, b = self.storage._PointCacheDomain(), self.storage._PointCacheDomain()
        old, old_leases = self.lease(a, 8)
        current, current_leases = self.lease(a, 16)
        other, other_leases = self.lease(b, 8)
        self.pool.release(old_leases)
        self.pool.release(current_leases)
        self.pool.release(other_leases)
        result = a.retire(16)
        self.assertEqual((result['owners'], result['bytes']), (1, 64))
        old.owner.close.assert_called_once_with()
        current.owner.close.assert_not_called()
        other.owner.close.assert_not_called()

    def test_same_shape_unmarked_pair_use_makes_owner_ineligible(self):
        domain = self.storage._PointCacheDomain()
        row, leases = self.lease(domain, 8)
        self.pool.release(leases)
        pair, leases = self.lease(domain, 8, declared=False)
        self.assertIs(pair.owner, row.owner)
        self.pool.release(leases)
        self.assertEqual(domain.retire(16)['bytes'], 0)
        row.owner.close.assert_not_called()

    def test_cross_model_reuse_does_not_retire_either_models_hot_owner(self):
        a, b = self.storage._PointCacheDomain(), self.storage._PointCacheDomain()
        row, leases = self.lease(a, 8)
        self.pool.release(leases)
        other, leases = self.lease(b, 8)
        self.assertIs(other.owner, row.owner)
        self.pool.release(leases)
        self.assertEqual(a.retire(16)['bytes'], 0)
        self.assertEqual(b.retire(16)['bytes'], 0)
        row.owner.close.assert_not_called()

    def test_active_old_lease_survives_phase_until_returned(self):
        domain = self.storage._PointCacheDomain()
        row, leases = self.lease(domain, 8)
        self.assertEqual(domain.retire(16)['bytes'], 0)
        row.owner.close.assert_not_called()
        self.pool.release(leases)
        row.owner.close.assert_called_once_with()
        self.assertEqual(domain.retired_bytes, 64)

    def test_topology_change_resumes_small_capacity_reuse(self):
        domain = self.storage._PointCacheDomain()
        row, leases = self.lease(domain, 8)
        domain.retire(16)
        domain.resume()
        self.pool.release(leases)
        resumed, leases = self.lease(domain, 8)
        self.assertIs(resumed.owner, row.owner)
        self.pool.release(leases)
        self.assertEqual(domain.retire(8)['bytes'], 0)
        row.owner.close.assert_not_called()

    def test_retired_capacity_is_prepared_once_per_layout(self):
        from unittest.mock import patch

        domain = self.storage._PointCacheDomain()
        row, leases = self.lease(domain, 8)
        self.pool.release(leases)
        with patch.object(self.pool, 'allocation_shape', wraps=self.pool.allocation_shape) as shape:
            result = domain.retire(8)
            for _ in range(5):
                self.assertFalse(self.pool._obsolete_point_owner(row.owner))
            self.assertEqual(shape.call_count, 1)
        self.assertEqual(result['idle_bytes_before'], result['idle_bytes_after'])
        self.assertEqual(result['points'], 8)
        self.assertGreaterEqual(result['finished_at_s'], result['started_at_s'])
        domain.resume()
        self.assertFalse(domain.capacities)

    def test_declared_storage_views_and_native_private_scratch(self):
        import torch

        domain = self.storage._PointCacheDomain()
        value = torch.zeros(8, 2)
        with self.points(domain, 8, value) as bindings:
            self.assertIs(bindings.domain_for(value.detach().reshape(8, 2)), domain)
            self.assertIsNone(bindings.domain_for(torch.zeros_like(value)))
            with self.pool.temporary(self.storage.ti.math.vec3, (8,), 12,
                                     point_bindings=bindings):
                pass
        self.assertEqual(domain.retire(16)['bytes'], 96)

    def test_close_failure_keeps_owner_and_drops_internal_view_leases(self):
        domain = self.storage._PointCacheDomain()
        row, leases = self.lease(domain, 8)
        self.pool.release(leases)
        self.pool.views[row.owner] = object()
        self.pool.saved_reads[row.owner] = self.storage.SavedRead(row.tensor)
        row.owner.close.side_effect = RuntimeError('retirement failed')
        with self.assertRaisesRegex(RuntimeError, 'retirement failed'):
            domain.retire(16)
        self.assertIn(row.owner, self.pool.failed_retirements)
        self.assertNotIn(row.owner, self.pool.idle)
        self.assertNotIn(row.owner, self.pool.views)
        self.assertNotIn(row.owner, self.pool.saved_reads)
        row.owner.close.side_effect = None
        self.pool._invalidate_runtime()
        self.assertFalse(self.pool.failed_retirements)


def run_worker():
    """Real native leases: two models, old autograd graphs, resume and reset."""
    import gc
    import json
    from weakref import ref
    from unittest.mock import patch

    os.environ.update(GSWARP_DSL='forge', GSWARP_ARCH='vulkan', GSWARP_FORGE_RESIDENT_FRAME='1')
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import torch
    from gswarp import GaussianRasterizer
    from gswarp.forge import VulkanSHStorage
    from gswarp._internal.backends.forge import runtime, shared_storage, standard
    from test_forge_cuda import scene, settings

    ti = runtime.ti
    if not torch.cuda.is_available() or not ti.lang.misc.is_arch_supported(ti.vulkan):
        sys.exit(77)
    device = torch.device('cuda:0')
    if runtime.resolve_target(device).device != device or not standard.shared_bins_available():
        sys.exit(77)
    config = settings()._replace(sh_degree=1, depth_mode='none')
    frames = []
    finish = shared_storage.ResidentFrame.finish

    def record(frame, result):
        frames.append(ref(frame))
        return finish(frame, result)

    def optimizer(count):
        data = scene(sh=True, count=count)
        values = dict(xyz=data['means3D'], opacity=data['opacities'], scaling=data['scales'],
                      rotation=data['rotations'], f_dc=data['sh'][:, :1], f_rest=data['sh'][:, 1:])
        return torch.optim.Adam([dict(name=n, params=[torch.nn.Parameter(t.detach().clone())])
                                 for n, t in values.items()], lr=.001)

    def forward(values):
        color, radii, _ = GaussianRasterizer(config)(
            means3D=values['xyz'], means2D=torch.zeros_like(values['xyz']),
            opacities=values['opacity'], scales=values['scaling'], rotations=values['rotation'],
            dc=values['f_dc'], shs=values['f_rest'])
        return color, radii

    def gradients(image, values, *, retain=False):
        return tuple(g.detach().clone() for g in
                     torch.autograd.grad(image.square().sum(), tuple(values.values()), retain_graph=retain))

    def compare(actual, expected):
        for a, b in zip(actual, expected, strict=True):
            torch.testing.assert_close(a, b, atol=2e-5, rtol=3e-5)

    def step(storage):
        values = storage.parameters
        image, radii = forward(values)
        return image.detach().clone(), radii.detach().clone(), gradients(image, values)

    def compare_step(a, b):
        compare(a[:2], b[:2])
        compare(a[2], b[2])

    with patch.object(shared_storage.ResidentFrame, 'finish', record):
        with VulkanSHStorage(optimizer(65536), share_rest_gradient=True) as a, \
                VulkanSHStorage(optimizer(69632), share_rest_gradient=True) as b:
            old_values = a.parameters
            old_image, _ = forward(old_values)
            old_frame = frames[-1]()
            assert old_frame is not None and old_frame.point_bindings.domain is a._point_domain
            expected_old = gradients(old_image, old_values, retain=True)
            a.append({name: p[:8192].detach() for name, p in old_values.items()})
            current = step(a)
            other = step(b)
            gc.collect()
            pool = old_frame.pool
            old_active = {owner for owner, _ in old_frame.leases.values()}
            old_active_points = {owner for owner in old_active if (use := pool.point_uses.get(owner)) is not None
                                 and use[0]() is a._point_domain}
            old_idle = {owner for owner in pool.idle if (use := pool.point_uses.get(owner)) is not None
                        and use[0]() is a._point_domain and use[1] != 73728}
            other_idle = {owner for owner in pool.idle if (use := pool.point_uses.get(owner)) is not None
                          and use[0]() is b._point_domain}
            assert old_idle and other_idle, 'must exercise actual obsolete and other-model owners'
            result = a.retire_point_scratch()
            assert result['bytes'] > 0 and result['owners'] == len(old_idle)
            assert not old_idle.intersection(pool.idle) and other_idle.issubset(pool.idle)
            assert old_active == {owner for owner, _ in old_frame.leases.values()}
            compare_step(step(a), current)
            compare_step(step(b), other)
            # Freeze cannot invalidate an old forward or retained repeated backward.
            compare(gradients(old_image, old_values, retain=True), expected_old)
            compare(gradients(old_image, old_values), expected_old)
            del old_image, old_values, old_frame
            gc.collect()
            remaining = old_active_points.intersection(pool.point_uses)
            assert not remaining, [(pool.point_uses.get(owner), owner in pool.idle) for owner in remaining]
            # A later topology edit reopens normal capacity caching, even at an
            # earlier small extent that the preceding phase deliberately retired.
            a.select(torch.arange(a.count, device=device) < 65536)
            assert a._point_domain.count is None
            small = step(a)
            compare_step(step(a), small)
            a.retire_point_scratch()
            compare_step(step(a), small)
            # Same-count replacement preserves the prepared current capacity.
            a.replace(a.parameters['opacity'].detach().clone(), 'opacity')
            compare_step(step(a), small)
            pending_values = a.parameters
            pending, _ = forward(pending_values)
            pending_frame = frames[-1]()
            expected_pending = gradients(pending, pending_values, retain=True)
        # Public SH ownership may end before an escaped forward. Reset must
        # publish its private checkpoint and allow the established Torch fallback.
        ti.reset()
        assert pending_frame.closed and pool.bytes == 0 and not pool.failed_retirements
        compare(gradients(pending, pending_values), expected_pending)
    print(json.dumps(dict(point_retirement=result, checks='models/retained_graph/resume/reset passed')))


if __name__ == '__main__':
    if '--worker' in sys.argv:
        run_worker()
    else:
        unittest.main()
