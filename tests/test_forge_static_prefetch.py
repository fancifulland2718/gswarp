"""Known later reads share the first upload without extending native access scopes."""

from contextlib import nullcontext
import importlib.util
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, PropertyMock, patch
import weakref

import test_forge_private_scratch as fixtures


@unittest.skipUnless(importlib.util.find_spec('taichi_forge'), 'requires Forge')
class StaticPrefetchTests(unittest.TestCase):
    def setUp(self):
        import torch

        fixtures.PrivateScratchTests.setUp(self)
        self.torch = torch
        self.device = torch.device('cpu')
        self.transfers = []
        self.submissions = []
        self.frames = []
        self.direct = {}

        def transfer(rows, stream, upload):
            if rows:
                self.transfers.append((upload, [row.tensor.data_ptr() for row in rows]))

        def submit(kernel, args, device, native):
            self.submissions.append(native.copy())

        self.submit = submit
        for replacement in (
            patch.object(self.storage, 'available_pool', return_value=self.pool),
            patch.object(self.storage.ti.lang.impl, 'runtime_generation', return_value=17),
            patch.object(torch.cuda, 'current_stream', return_value=SimpleNamespace(cuda_stream=0)),
            patch.object(self.storage.ti.interop, 'torch_vulkan_view',
                         side_effect=lambda tensor, **kw: self.direct.get(tensor.data_ptr())),
            patch.object(self.storage.ti.interop, 'vulkan_access', side_effect=lambda _: nullcontext()),
            patch.object(self.storage, '_transfer', side_effect=transfer),
        ):
            replacement.start()
            self.addCleanup(replacement.stop)
        self.addCleanup(lambda: [frame.close() for frame in reversed(self.frames)])

    def frame(self, parent=None):
        frame = self.storage.ResidentFrame(self.device, parent=parent)
        self.frames.append(frame)
        return frame

    def prepare(self, frame, *tensors):
        frame.prepare_reads((tensor, self.storage.ti.f32, tuple(tensor.shape)) for tensor in tensors)

    def consume(self, tensor, *, writes=False):
        def kernel(value):
            pass
        kernel._primal = SimpleNamespace(arguments=[SimpleNamespace(
            name='value', annotation=SimpleNamespace(dtype=self.storage.ti.f32, ndim=tensor.ndim))])
        command = kernel, (tensor,), ('value',) if writes else (), ()
        self.storage.submit_batch((command,), self.device, self.submit, None, ())

    def test_later_camera_and_background_share_first_upload_and_versions(self):
        projection, camera, background = (self.torch.ones(n) for n in (8, 3, 3))
        frame = self.frame()
        self.prepare(frame, camera, background)
        self.assertFalse(self.owners)  # Declaration alone does no allocation or transfer.
        with frame.activate():
            self.consume(projection)
            self.consume(camera)
            self.consume(background)
            self.assertEqual(self.transfers, [(True, [t.data_ptr() for t in (projection, camera, background)])])
            self.assertFalse(frame.prepared_reads)
            camera.add_(1)
            self.consume(camera)
            self.assertEqual(self.transfers[-1], (True, [camera.data_ptr()]))
        self.assertEqual(len(self.owners), 3)

    def test_actual_access_policy_wins_and_duplicate_reads_upload_once(self):
        value = self.torch.ones(3)
        frame = self.frame()
        self.prepare(frame, value, value)
        with frame.activate():
            self.consume(value, writes=True)
        self.assertEqual(self.transfers, [])
        self.assertFalse(frame.prepared_reads)
        self.assertEqual(len(self.owners), 1)

    def test_shared_session_inputs_keep_direct_binding_without_a_staging_owner(self):
        projection, camera = self.torch.ones(8), self.torch.ones(3)
        direct = self.direct[camera.data_ptr()] = object()
        frame = self.frame()
        self.prepare(frame, camera)
        with frame.activate():
            self.consume(projection)
            self.consume(camera)
        self.assertEqual(self.transfers, [(True, [projection.data_ptr()])])
        self.assertEqual(len(self.owners), 1)
        self.assertIs(self.submissions[-1][0], direct)

    def test_noncontiguous_reads_keep_consumer_staging(self):
        camera = self.torch.ones(6)[::2]
        frame = self.frame()
        self.prepare(frame, camera)
        self.assertFalse(frame.prepared_reads)
        self.assertFalse(self.owners)

    def test_nested_frames_do_not_consume_each_others_pending_reads(self):
        outer_value, inner_value = self.torch.ones(3), self.torch.ones(3)
        outer, inner = self.frame(), self.frame()
        self.prepare(outer, outer_value)
        self.prepare(inner, inner_value)
        with outer.activate():
            with inner.activate():
                self.consume(inner_value)
                self.assertTrue(outer.prepared_reads)
            self.assertIs(self.storage._resident.get(), outer)
            self.consume(outer_value)
        self.assertEqual(self.transfers, [(True, [inner_value.data_ptr()]), (True, [outer_value.data_ptr()])])
        self.assertEqual(len(self.owners), 2)

    def test_active_frames_keep_independent_owners_and_reset_clears_pending_reads(self):
        source = self.torch.ones(3)
        frames = [self.frame(), self.frame()]
        for frame in frames:
            self.prepare(frame, source)
            with frame.activate():
                self.consume(source)
        self.assertEqual(len(self.owners), 2)
        self.assertIsNot(next(iter(frames[0].rows.values())).owner, next(iter(frames[1].rows.values())).owner)
        pending = self.torch.ones(3)
        pending_ref = weakref.ref(pending)
        frame = self.frame()
        self.prepare(frame, pending)
        del pending
        self.assertIsNotNone(pending_ref())
        frame._invalidate_runtime()
        self.assertIsNone(pending_ref())
        with self.assertRaisesRegex(RuntimeError, 'closed resident frame'):
            self.prepare(frame, source)


@unittest.skipUnless(importlib.util.find_spec('taichi_forge'), 'requires Forge')
class StaticPrefetchRoutingTests(unittest.TestCase):
    def test_only_unchanged_resident_protocol_prepares_known_reads(self):
        import torch
        from gswarp._internal.backends.forge import standard as s

        stages = SimpleNamespace(preprocess=s.preprocess_stage, binning=s._build_binning_state,
                                 features=s.feature_stage, render=s.render_stage, build_state=s.build_state_stage,
                                 backward=s.rasterize_gaussians_backward_typed)
        plan = SimpleNamespace(stages=stages)
        inputs = SimpleNamespace(means3d=torch.ones(8, 3), background=torch.ones(3), colors=torch.empty(0),
                                 campos=torch.ones(3), opacities=torch.ones(8, 1), scales=torch.ones(8, 3),
                                 rotations=torch.ones(8, 4), cov3d_precomp=torch.empty(0),
                                 viewmatrix=torch.eye(4), projmatrix=torch.eye(4), sh=torch.ones(8, 4, 3))
        prepared = []
        frame = SimpleNamespace(activate=lambda: nullcontext(),
                                prepare_reads=lambda reads: prepared.append(tuple(reads)), close=Mock())
        with (patch.object(torch.Tensor, 'is_cuda', new_callable=PropertyMock, return_value=True),
              patch.object(s, 'active_arch', return_value=s.ti.vulkan),
              patch.object(s, '_uses_shared_bins', return_value=True),
              patch.object(s, 'shared_bins_available', return_value=True),
              patch.object(s, 'ResidentFrame', return_value=frame),
              patch.object(s, 'declare_points'),
              patch.object(torch._C._autograd, '_top_saved_tensors_default_hooks', return_value=None),
              patch.dict('os.environ', GSWARP_FORGE_RESIDENT_FRAME='1', GSWARP_FORGE_PREFETCH_STATIC='1')):
            with s.forward_scope(plan, inputs):
                pass
            self.assertEqual([id(read[0]) for read in prepared[-1]], [id(inputs.campos), id(inputs.background)])
            with patch.object(inputs, 'colors', torch.ones(8, 3)), s.forward_scope(plan, inputs):
                pass
            self.assertEqual([id(read[0]) for read in prepared[-1]], [id(inputs.background)])
            for replacement in (patch.dict('os.environ', GSWARP_FORGE_PREFETCH_STATIC='0'),
                                patch.object(stages, 'features', lambda *a: None),
                                patch.object(s, 'active_arch', return_value=s.ti.cpu)):
                before = len(prepared)
                with replacement, s.forward_scope(plan, inputs):
                    pass
                self.assertEqual(len(prepared), before)


if __name__ == '__main__':
    unittest.main()
