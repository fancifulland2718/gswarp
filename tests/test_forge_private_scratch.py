"""Private backward buffers retain capacity without retaining Torch destinations."""

import importlib.util
from collections import Counter
from contextlib import ExitStack, contextmanager
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, PropertyMock, patch


@unittest.skipUnless(importlib.util.find_spec("taichi_forge"), "requires Forge")
class PrivateScratchTests(unittest.TestCase):
    def setUp(self):
        from gswarp._internal.backends.forge import shared_storage

        self.storage = shared_storage
        self.runtime = SimpleNamespace(prog=SimpleNamespace(fill_int=Mock()), register_runtime_object=Mock())
        self.owners = []

        def allocate(dtype, shape, *, device):
            class Owner:
                pass

            owner = Owner()
            owner.ndarray = SimpleNamespace(dtype=dtype, shape=shape, arr=object())
            owner.close = Mock()
            self.owners.append(owner)
            return owner

        for replacement in (
            patch.object(shared_storage.ti.lang.impl, "get_runtime", return_value=self.runtime),
            patch.object(shared_storage.ti.interop, "TorchVulkanBuffer", side_effect=allocate),
        ):
            replacement.start()
            self.addCleanup(replacement.stop)
        # Prefix-view availability enables the same capacity policy as real shared buffers.
        self.pool = shared_storage._Pool("cuda:0", prefix_view=object())

    def test_dynamic_capacity_and_simultaneous_users(self):
        dtype = self.storage.ti.math.vec3
        with self.pool.temporary(dtype, (65537,), 12, zero=True) as first:
            self.assertGreater(first.shape[0], 65537)
            self.runtime.prog.fill_int.assert_called_once_with(first.arr, 0)
            with self.pool.temporary(dtype, (65563,), 12) as second:
                self.assertIsNot(first, second)
                self.assertEqual(first.shape, second.shape)
            self.assertEqual(self.pool.bytes, second.shape[0] * 12)
            with self.pool.temporary(dtype, (65539,), 12) as reused:
                self.assertIs(reused, second)
                self.assertIsNot(reused, first)
        self.assertEqual(len(self.owners), 2)
        self.assertEqual(self.pool.bytes, first.shape[0] * 24)
        for owner in self.owners:
            owner.close.assert_not_called()

    def test_exception_releases_without_closing_or_reusing_another_type(self):
        with self.assertRaisesRegex(RuntimeError, "submission failed"):
            with self.pool.temporary(self.storage.ti.math.vec2, (8,), 8, zero=True) as failed:
                raise RuntimeError("submission failed")
        with self.pool.temporary(self.storage.ti.math.vec3, (8,), 12) as different:
            self.assertIsNot(different, failed)
        with self.pool.temporary(self.storage.ti.math.vec2, (8,), 8, zero=True) as reused:
            self.assertIs(reused, failed)
        self.assertEqual(self.runtime.prog.fill_int.call_count, 2)
        self.assertEqual(self.pool.bytes, 8 * (8 + 12))
        self.pool._invalidate_runtime()
        self.assertEqual(self.pool.bytes, 0)
        for owner in self.owners:
            owner.close.assert_called_once_with()

    def test_borrow_invalidates_saved_read_and_returns_original_slot(self):
        import torch

        source = torch.ones(8, 2)
        leases = {}
        row = self.pool.lease_tensor(source, self.storage.ti.math.vec2, (8,), Counter(), leases)
        key = next(iter(leases))
        token = self.storage.SavedRead(source)
        self.pool.saved_reads[row.owner] = token
        self.pool.release(leases)
        with self.pool.temporary(self.storage.ti.math.vec2, (8,), 8, zero=True, slot=0) as private:
            self.assertIs(private, row.native)
            self.assertNotIn(row.owner, self.pool.saved_reads)
            self.assertNotIn(key, self.pool.free)
        self.assertIn(row.owner, self.pool.free[key])
        self.assertEqual(len(self.owners), 1)
        self.assertTrue(token.matches(source))  # Same source/version, but its native contents changed.
        second = {}
        fresh = self.pool.lease_tensor(source, self.storage.ti.math.vec2, (8,), Counter(), second)
        self.assertIs(fresh.owner, row.owner)
        self.assertIsNone(fresh.previous)
        self.pool.release(second)

    def test_active_ordinary_lease_cannot_be_borrowed(self):
        import torch

        source = torch.ones(8, 2)
        leases = {}
        row = self.pool.lease_tensor(source, self.storage.ti.math.vec2, (8,), Counter(), leases)
        token = self.storage.SavedRead(source)
        self.pool.saved_reads[row.owner] = token
        with self.pool.temporary(self.storage.ti.math.vec2, (8,), 8, zero=True, slot=0) as private:
            self.assertIsNot(private, row.native)
            self.assertIs(self.pool.saved_reads[row.owner], token)
        self.pool.release(leases)
        # Once returned, either owner is available to the ordinary slot again.
        with self.pool.temporary(self.storage.ti.math.vec2, (8,), 8, slot=0) as reused:
            self.assertIs(reused, row.native)
            self.assertNotIn(row.owner, self.pool.saved_reads)

    def test_private_capacity_changes_do_not_create_ordinals(self):
        import torch

        dtype = self.storage.ti.math.vec2
        for n in (8, 9, 10):
            with self.pool.temporary(dtype, (n,), 8, slot=0) as private:
                self.assertEqual(private.shape, (n,))
            key = ((str(dtype), (n,)), 0)
            self.assertIn(key, self.pool.free)
            leases = {}
            row = self.pool.lease_tensor(torch.zeros(n, 2), dtype, (n,), Counter(), leases)
            self.assertIs(row.native, private)
            self.pool.release(leases)
        self.assertEqual(len(self.owners), 3)

    def test_evaluation_reuses_backward_owner_while_another_frame_is_live(self):
        import torch

        dtype = self.storage.ti.math.vec2
        source = torch.ones(8, 2)
        training = {}
        forward = self.pool.lease_tensor(source, dtype, (8,), Counter(), training)
        with self.pool.temporary(dtype, (8,), 8, zero=True, slot=0) as backward:
            self.assertIsNot(backward, forward.native)
        self.pool.release(training)
        self.assertEqual(len(self.owners), 2)
        first, second = {}, {}
        a = self.pool.lease_tensor(source, dtype, (8,), Counter(), first)
        b = self.pool.lease_tensor(source.clone(), dtype, (8,), Counter(), second)
        self.assertIsNot(a.owner, b.owner)
        self.assertEqual(len(self.owners), 2)
        self.pool.release(first)
        self.pool.release(second)


@unittest.skipUnless(importlib.util.find_spec("taichi_forge"), "requires Forge")
class BackwardScratchRoutingTests(unittest.TestCase):
    def run_backward(self, *, precomputed=False, shared=True, metadata_only=False, depth=False, fail=False):
        import torch
        from gswarp._internal.backends.forge import standard

        n = 8
        means = torch.zeros(n, 3)
        colors = torch.zeros(n if precomputed else 0, 3)
        covariance = torch.zeros(n if precomputed else 0, 6)
        scales = torch.ones(0 if precomputed else n, 3)
        rotations = torch.zeros(len(scales), 4)
        sh = torch.zeros(n, 4, 3) if not precomputed else torch.empty(0)
        opacity = torch.ones(n, 1)
        alpha = torch.ones(1, 2, 2)
        state = SimpleNamespace(
            device_checkpoint=None, cov=torch.zeros(n, 6), depth=torch.ones(n),
            raster_regions=torch.zeros(1, 2, dtype=torch.int32), point_list=torch.arange(n),
            last=torch.ones(2, 2, dtype=torch.int32), transmittance=torch.ones(2, 2),
            features=torch.zeros(n, 3), proj_2d=torch.zeros(n, 2), conic_2d=torch.zeros(n, 3),
            conic_2d_inv=torch.zeros(n, 3), rgb_mask=None, raw_rgb=torch.zeros(n, 3), sh_read=None,
        )
        active, leased, batches = [], [], []

        @contextmanager
        def temporary(dtype, shape, element_bytes, *, zero=False, slot=None, point_bindings=None):
            array = SimpleNamespace(dtype=dtype, shape=shape, element_bytes=element_bytes, zero=zero, slot=slot)
            active.append(array)
            leased.append(array)
            try:
                yield array
            finally:
                active.remove(array)

        def submit(commands, results, *, zeroed, saved_read):
            self.assertTrue(all(isinstance(t, torch.Tensor) for t in (*results, *zeroed)))
            self.assertEqual(len(active), len(leased))
            batches.append(commands)
            if fail:
                raise RuntimeError("submission failed")

        with ExitStack() as patches:
            for replacement in (
                patch.object(torch.Tensor, "is_cuda", new_callable=PropertyMock, return_value=shared),
                patch.object(standard, "active_arch", return_value=standard.ti.vulkan),
                patch.object(standard, "available_pool", return_value=SimpleNamespace(temporary=temporary)),
                patch.object(standard, "get_active_compute_depth", return_value=depth),
                patch.object(standard, "get_active_binning_sort_mode", return_value="warp_radix"),
                patch.object(standard.tiles, "raster_kernels", return_value=(None, "raster")),
                patch.object(standard.tiles, "prefer_sparse_sh", return_value=False),
                patch.object(standard.geometry, "projection_adjoint", return_value="projection"),
                patch.object(standard.geometry, "covariance_adjoint", return_value="covariance"),
                patch.object(standard.appearance, "backward_kernel", return_value="appearance"),
                patch.object(standard, "launch_batch", side_effect=submit),
                patch.object(standard, "use_device_outputs", return_value=False),
            ):
                patches.enter_context(replacement)
            kwargs = dict(
                bg=torch.zeros(3), means=means, radii=torch.ones(n, dtype=torch.int32), colors=colors,
                opacity=opacity, scales=scales, rotations=rotations, modifier=1.0, cov=covariance,
                view=torch.eye(4), proj=torch.eye(4), tanx=1.0, tany=1.0,
                gc=None if metadata_only else torch.ones(3, 2, 2),
                gz=torch.ones(1, 2, 2) if depth else None, ga=None,
                gxy=torch.ones(n, 2) if metadata_only else None, gconic=None, gfoot=None,
                sh=sh, degree=1, camera=torch.zeros(3), _geom=None, pair_count=n, _bins=None,
                _img=None, alpha=alpha, forward_state=state,
            )
            if fail:
                with self.assertRaisesRegex(RuntimeError, "submission failed"):
                    standard.rasterize_gaussians_backward_typed(**kwargs)
            else:
                results = standard.rasterize_gaussians_backward_typed(**kwargs)
                self.assertTrue(all(t is None or isinstance(t, torch.Tensor) for t in results))
        self.assertFalse(active)
        return {kernel: args for kernel, args, _, _ in batches[0]}, leased

    def test_only_private_gradients_use_native_capacity(self):
        import torch

        commands, leased = self.run_backward()
        self.assertEqual(sorted(t.element_bytes for t in leased), [8, 12, 12, 24])
        for gradient in (commands["raster"][14], commands["raster"][15], commands["raster"][17],
                         commands["projection"][19]):
            self.assertNotIsInstance(gradient, torch.Tensor)
        self.assertIs(commands["projection"][19], commands["covariance"][3])
        self.assertFalse(commands["projection"][19].zero)
        self.assertEqual(commands["raster"][14].slot, 0)
        self.assertTrue(all(t.slot is None for t in leased if t is not commands["raster"][14]))
        self.assertIs(commands["raster"][17], commands["appearance"][5])

    def test_public_colors_and_covariance_keep_torch_storage(self):
        import torch

        commands, leased = self.run_backward(precomputed=True)
        self.assertEqual(sorted(t.element_bytes for t in leased), [8, 12])
        self.assertIsInstance(commands["raster"][17], torch.Tensor)
        self.assertIsInstance(commands["projection"][19], torch.Tensor)

    def test_missing_raster_gradients_fallback_and_failure(self):
        commands, leased = self.run_backward(metadata_only=True)
        self.assertNotIn("raster", commands)
        self.assertEqual(sorted(t.element_bytes for t in leased), [8, 12, 24])
        _, leased = self.run_backward(shared=False)
        self.assertFalse(leased)
        self.run_backward(fail=True)

    def test_depth_accumulator_is_private_and_zeroed(self):
        commands, leased = self.run_backward(depth=True)
        self.assertEqual(sorted(t.element_bytes for t in leased), [4, 8, 12, 12, 24])
        self.assertIs(commands["raster"][18], commands["projection"][12])
        self.assertTrue(commands["projection"][12].zero)


if __name__ == "__main__":
    unittest.main()
