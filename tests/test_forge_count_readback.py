"""Pinned count tickets and deferred binning without a CUDA device or GPU work."""

import gc
import importlib.util
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import weakref


class _Counts:
    def __init__(self, values, device=0):
        self.values = tuple(values)
        self.device = SimpleNamespace(index=device)


@unittest.skipUnless(importlib.util.find_spec('taichi_forge'), 'requires Forge')
class CountSnapshotTests(unittest.TestCase):
    def setUp(self):
        from gswarp._internal.backends.forge import count_readback

        self.module = count_readback
        self.module._slots.cache_clear()
        self.stream = SimpleNamespace(cuda_stream=0)
        self.hosts, self.events = [], []
        self.last_copy = None
        self.fail_record = self.fail_synchronize = False
        test = self

        class Host:
            def copy_(self, source, *, non_blocking):
                test.assertTrue(non_blocking)
                self.pending_values = source.values
                test.last_copy = self
                return self

            def tolist(self):
                return list(self.values)

        class Event:
            def __init__(self):
                self.ready = True  # A new/unrecorded event cannot prove our copy completed.
                self.record_calls = self.query_calls = self.synchronize_calls = 0

            def record(self, stream):
                self.record_calls += 1
                if test.fail_record:
                    raise RuntimeError('event record failed')
                self.host = test.last_copy
                self.stream = stream.cuda_stream
                self.ready = False

            def complete(self):
                self.host.values = self.host.pending_values
                self.ready = True

            def query(self):
                self.query_calls += 1
                return self.ready

            def synchronize(self):
                self.synchronize_calls += 1
                if test.fail_synchronize:
                    raise RuntimeError('event wait failed')
                self.complete()

        def allocate(count, *, dtype, pin_memory):
            self.assertEqual(count, 2)
            self.assertEqual(dtype, self.module.torch.int64)
            self.assertTrue(pin_memory)
            host = Host()
            self.hosts.append(host)
            return host

        def event():
            ready = Event()
            self.events.append(ready)
            return ready

        for replacement in (patch.object(self.module.torch, 'empty', side_effect=allocate),
                            patch.object(self.module.torch.cuda, 'Event', side_effect=event),
                            patch.object(self.module.torch.cuda, 'current_stream', side_effect=lambda _: self.stream)):
            replacement.start()
            self.addCleanup(replacement.stop)
        self.addCleanup(self.module._slots.cache_clear)

    def test_simultaneous_tickets_keep_independent_snapshots_and_wait_is_idempotent(self):
        first = self.module.CountSnapshot(_Counts((11, 13)))
        second = self.module.CountSnapshot(_Counts((17, 19)))
        self.assertIsNot(first._slot[0], second._slot[0])
        self.assertEqual(second.wait(), (17, 19))
        self.assertEqual(first.wait(), (11, 13))
        third = self.module.CountSnapshot(_Counts((23, 29)))
        self.assertEqual(third.wait(), (23, 29))
        self.assertEqual(first.wait(), (11, 13))
        self.assertEqual(second.wait(), (17, 19))
        self.assertEqual(len(self.hosts), 2)
        self.assertEqual(sum(event.synchronize_calls for event in self.events), 3)
        self.assertEqual(sum(event.query_calls for event in self.events), 0)

    def test_abandoned_ticket_retains_source_and_is_recycled_only_after_query_completion(self):
        source = _Counts((31, 37))
        source_ref = weakref.ref(source)
        abandoned = self.module.CountSnapshot(source)
        host, ready = abandoned._slot
        del source
        try:
            raise RuntimeError('feature submission failed')
        except RuntimeError:
            del abandoned
        gc.collect()
        free, pending = self.module._slots(0, 0)
        self.assertEqual(len(free), 0)
        self.assertEqual(len(pending), 1)
        self.assertIsNotNone(source_ref())
        self.assertEqual(ready.synchronize_calls, 0)
        active = self.module.CountSnapshot(_Counts((41, 43)))
        self.assertIsNot(active._slot[0], host)
        self.assertEqual(ready.query_calls, 1)
        self.assertEqual(len(pending), 1)
        ready.complete()
        reclaimed = self.module.CountSnapshot(_Counts((47, 53)))
        self.assertIs(reclaimed._slot[0], host)
        self.assertEqual(len(pending), 0)
        self.assertIsNone(source_ref())
        self.assertEqual(reclaimed.wait(), (47, 53))
        self.assertEqual(active.wait(), (41, 43))

    def test_failed_wait_does_not_publish_a_free_slot(self):
        ticket = self.module.CountSnapshot(_Counts((59, 61)))
        host, ready = ticket._slot
        self.fail_synchronize = True
        with self.assertRaisesRegex(RuntimeError, 'event wait failed'):
            ticket.wait()
        self.assertIs(ticket._slot[0], host)
        self.assertEqual(self.module._slots(0, 0)[0], [])
        del ticket
        other = self.module.CountSnapshot(_Counts((67, 71)))
        self.assertIsNot(other._slot[0], host)
        self.assertFalse(ready.ready)
        self.fail_synchronize = False
        other.wait()

    def test_failed_event_record_cannot_recycle_using_an_old_completion(self):
        previous = self.module.CountSnapshot(_Counts((73, 79)))
        old_host = previous._slot[0]
        previous.wait()  # The reused event is signaled for its previous copy.
        self.fail_record = True
        with self.assertRaisesRegex(RuntimeError, 'event record failed'):
            self.module.CountSnapshot(_Counts((83, 89)))
        gc.collect()
        self.fail_record = False
        following = self.module.CountSnapshot(_Counts((97, 101)))
        self.assertIsNot(following._slot[0], old_host)
        self.assertEqual(following.wait(), (97, 101))

    def test_pool_is_partitioned_by_stream_and_device_and_bounds_idle_slots(self):
        first = self.module.CountSnapshot(_Counts((1, 2)))
        original = first._slot[0]
        first.wait()
        self.stream = SimpleNamespace(cuda_stream=7)
        second = self.module.CountSnapshot(_Counts((3, 4)))
        self.assertIsNot(second._slot[0], original)
        second.wait()
        self.stream = SimpleNamespace(cuda_stream=0)
        third = self.module.CountSnapshot(_Counts((5, 6), device=1))
        self.assertIsNot(third._slot[0], original)
        third.wait()
        tickets = [self.module.CountSnapshot(_Counts((i, i + 1))) for i in range(3)]
        for ticket in reversed(tickets):
            ticket.wait()
        self.assertEqual(len(self.module._slots(0, 0)[0]), 2)


@unittest.skipUnless(importlib.util.find_spec('taichi_forge'), 'requires Forge')
class DeferredCountStageTests(unittest.TestCase):
    def setUp(self):
        from gswarp._internal.backends.forge import standard

        self.standard = standard
        self.stages = SimpleNamespace(preprocess=standard.preprocess_stage, binning=standard._build_binning_state,
                                      features=standard.feature_stage, render=standard.render_stage,
                                      build_state=standard.build_state_stage,
                                      backward=standard.rasterize_gaussians_backward_typed)
        self.plan = SimpleNamespace(stages=self.stages)
        self.inputs = SimpleNamespace(means3d=SimpleNamespace(is_cuda=True, device='cuda:0'),
                                      colors=SimpleNamespace(numel=lambda: 0), degree=1)
        self.stream = SimpleNamespace(cuda_stream=0)
        self.workspace = None
        self.sort = 'auto'
        token = standard._cuda_defer_counts.set(False)
        self.addCleanup(standard._cuda_defer_counts.reset, token)
        for replacement in (patch.object(standard, 'active_arch', return_value=standard.ti.cuda),
                            patch.object(standard.torch.cuda, 'current_stream', side_effect=lambda _: self.stream),
                            patch.object(standard, 'current_tile_sort_workspace', side_effect=lambda: self.workspace),
                            patch.object(standard, 'get_active_binning_sort_mode', side_effect=lambda: self.sort),
                            patch.dict('os.environ', GSWARP_FORGE_DEFER_COUNTS='1')):
            replacement.start()
            self.addCleanup(replacement.stop)

    def test_scope_eligibility_and_exception_restore(self):
        s = self.standard
        with self.assertRaisesRegex(RuntimeError, 'failed feature'):
            with s.forward_scope(self.plan, self.inputs):
                self.assertTrue(s._cuda_defer_counts.get())
                raise RuntimeError('failed feature')
        self.assertFalse(s._cuda_defer_counts.get())
        for degree in (1, 2, 3):
            for mode in ('auto', 'warp_radix'):
                self.inputs.degree, self.sort = degree, mode
                with s.forward_scope(self.plan, self.inputs):
                    self.assertTrue(s._cuda_defer_counts.get())
        for attribute, value in (('degree', 0), ('colors', SimpleNamespace(numel=lambda: 12)),
                                 ('means3d', SimpleNamespace(is_cuda=False, device='cpu'))):
            with patch.object(self.inputs, attribute, value), s.forward_scope(self.plan, self.inputs):
                self.assertFalse(s._cuda_defer_counts.get())
        for mode in ('torch', 'warp_depth_stable_tile', 'global_depth'):
            self.sort = mode
            with s.forward_scope(self.plan, self.inputs):
                self.assertFalse(s._cuda_defer_counts.get())
        self.sort = 'auto'
        self.workspace = object()
        with s.forward_scope(self.plan, self.inputs):
            self.assertFalse(s._cuda_defer_counts.get())
        self.workspace = None
        with patch.dict('os.environ', GSWARP_FORGE_DEFER_COUNTS='0'), s.forward_scope(self.plan, self.inputs):
            self.assertFalse(s._cuda_defer_counts.get())

    def test_nested_nondefault_stream_and_custom_stages_do_not_inherit_eligibility(self):
        s = self.standard
        with s.forward_scope(self.plan, self.inputs):
            self.assertTrue(s._cuda_defer_counts.get())
            self.stream = SimpleNamespace(cuda_stream=7)
            with s.forward_scope(self.plan, self.inputs):
                self.assertFalse(s._cuda_defer_counts.get())
            self.assertTrue(s._cuda_defer_counts.get())
            self.stream = SimpleNamespace(cuda_stream=0)
            for name in vars(self.stages):
                with patch.object(self.stages, name, lambda *a: None):
                    with s.forward_scope(self.plan, self.inputs):
                        self.assertFalse(s._cuda_defer_counts.get())
                self.assertTrue(s._cuda_defer_counts.get())
            with patch.object(self.inputs, 'degree', 0), s.forward_scope(self.plan, self.inputs):
                self.assertFalse(s._cuda_defer_counts.get())
        self.assertFalse(s._cuda_defer_counts.get())

    def test_binning_observes_its_snapshot_only_on_resolution_and_only_once(self):
        from gswarp._internal.backends.forge import count_readback
        s = self.standard
        events = []
        rect = Mock(is_cuda=True)
        rect.__len__ = Mock(return_value=8)
        projected = SimpleNamespace(rect=rect)
        record_ends, records, counts, order, ends = [11], object(), object(), object(), [13]
        state = s.BinningState(2, 3, object(), object(), 13)
        ticket = SimpleNamespace(wait=Mock(side_effect=lambda: events.append('observe') or (11, 13)))
        with (patch.object(s, '_prepare_coverage', return_value=(record_ends, records, counts)),
              patch.object(s, '_pair_prefix', return_value=(order, ends)),
              patch.object(s.torch, 'stack', return_value=object()),
              patch.object(count_readback, 'CountSnapshot', side_effect=lambda _: events.append('snapshot') or ticket),
              patch.object(s, '_finish_known_size_bins', return_value=state) as finish):
            deferred = s._build_known_size_bins(projected, 2, 3, 'auto', defer=True)
            self.assertEqual(events, ['snapshot'])
            finish.assert_not_called()
            events.append('feature-submitted')
            self.assertEqual(deferred.num_rendered, 13)
            self.assertIs(deferred.ranges, state.ranges)
            self.assertIs(deferred.point_list, state.point_list)
            self.assertIs(deferred.resolve(), state)
            self.assertEqual(events, ['snapshot', 'feature-submitted', 'observe'])
            ticket.wait.assert_called_once_with()
            finish.assert_called_once_with(projected, 2, 3, 'auto', 16, record_ends, records,
                                           counts, order, ends, (11, 13))

    def test_observed_totals_preserve_zero_count_and_recount_on_record_overflow(self):
        import torch
        s = self.standard
        projected = SimpleNamespace(rect=torch.empty((8, 4), dtype=torch.int32),
                                    depth=torch.ones(8), radii=torch.ones(8, dtype=torch.int32), coverage_mode=0)
        record_ends, records, counts, order, ends = object(), object(), object(), object(), object()
        with patch.object(s.tiles, 'native_tile_sort') as sort:
            empty = s._finish_known_size_bins(projected, 2, 3, 'auto', 16, record_ends, records,
                                              counts, order, ends, (0, 0))
            self.assertEqual(empty.num_rendered, 0)
            self.assertEqual(empty.point_list.numel(), 0)
            self.assertEqual(torch.count_nonzero(empty.ranges).item(), 0)
            sort.assert_not_called()
        rebuilt, rebuilt_order, rebuilt_ends = object(), object(), torch.tensor([17], dtype=torch.int64)
        with (patch.object(s, '_count_coverage', return_value=rebuilt) as coverage,
              patch.object(s, '_pair_prefix', return_value=(rebuilt_order, rebuilt_ends)) as prefix,
              patch.object(s.tiles, 'use_native_tile_sort', return_value=True),
              patch.object(s.tiles, 'native_tile_sort') as sort,
              patch.object(s.VulkanRasterCheckpoint, 'for_device', return_value=None)):
            result = s._finish_known_size_bins(projected, 2, 3, 'auto', 16, record_ends, records,
                                               counts, order, ends, (99, 13))
            self.assertEqual(result.num_rendered, 17)
            self.assertEqual(len(result.point_list), 17)
            coverage.assert_called_once_with(projected, projected.rect, record_ends, counts, 99)
            prefix.assert_called_once_with(projected, counts, False)
            emitted = sort.call_args.args[0]
            self.assertIs(emitted[1], rebuilt_ends)
            self.assertIs(emitted[4], rebuilt)
            self.assertIs(emitted[7], rebuilt_order)


def cuda_worker():
    """Run only this module's explicit real-CUDA cases; never benchmark timings."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    os.environ.update(GSWARP_DSL='forge', GSWARP_ARCH='cuda')
    import torch
    from gswarp._internal.backends.forge import count_readback, standard
    from gswarp._internal.backends.forge.runtime import execution_context, ti

    if not torch.cuda.is_available() or not ti.lang.misc.is_arch_supported(ti.cuda):
        print('CUDA count-readback worker requires Torch CUDA and Forge CUDA', flush=True)
        return 77
    device = torch.device('cuda', 0)
    default = torch.cuda.default_stream(device)
    if default.cuda_stream != 0:
        raise RuntimeError('The deferred standard path requires the default CUDA stream')
    print('CUDA count-readback device:', torch.cuda.get_device_name(device),
          'uuid:', getattr(torch.cuda.get_device_properties(device), 'uuid', None), flush=True)

    def projected(rectangles, counts=None, depths=(1., 2.)):
        return SimpleNamespace(rect=torch.tensor(rectangles, dtype=torch.int32, device=device),
                               proj_2d=torch.zeros(2, 2, device=device),
                               conic_2d=torch.zeros(2, 3, device=device),
                               opacity=torch.ones(2, device=device),
                               depth=torch.tensor(depths, device=device),
                               radii=torch.ones(2, dtype=torch.int32, device=device), coverage_mode=2,
                               counts=None if counts is None else torch.tensor(counts, dtype=torch.int32, device=device))

    class RealCudaCountTests(unittest.TestCase):
        def setUp(self):
            torch.cuda.synchronize(device)
            count_readback._slots.cache_clear()

        def tearDown(self):
            ti.sync()
            torch.cuda.synchronize(device)
            count_readback._slots.cache_clear()

        def test_unconsumed_tickets_reverse_wait_and_reuse(self):
            first = count_readback.CountSnapshot(torch.tensor([11, 13], device=device, dtype=torch.int64))
            second = count_readback.CountSnapshot(torch.tensor([17, 19], device=device, dtype=torch.int64))
            self.assertIsNot(first._slot[0], second._slot[0])
            self.assertEqual(second.wait(), (17, 19))
            self.assertEqual(first.wait(), (11, 13))
            reused = count_readback.CountSnapshot(torch.tensor([23, 29], device=device, dtype=torch.int64))
            self.assertEqual(reused.wait(), (23, 29))
            self.assertEqual(first.wait(), (11, 13))
            self.assertEqual(second.wait(), (17, 19))

        def test_delayed_abandoned_ticket_following_snapshot_and_reclamation(self):
            # Prepare the two pinned slots and source tensors before the delay.
            warm = [count_readback.CountSnapshot(torch.tensor([i, i + 1], device=device, dtype=torch.int64))
                    for i in (1, 3)]
            for ticket in reversed(warm):
                ticket.wait()
            sources = [torch.tensor(pair, device=device, dtype=torch.int64)
                       for pair in ((101, 103), (107, 109), (113, 127))]
            torch.cuda.synchronize(device)
            # This is a bounded dependency delay, not a performance measurement.
            torch.cuda._sleep(20_000_000)
            abandoned = count_readback.CountSnapshot(sources[0])
            original_host = abandoned._slot[0]
            del abandoned
            free, pending = count_readback._slots(device.index, default.cuda_stream)
            self.assertEqual(len(pending), 1)
            self.assertIs(pending[0][0], original_host)
            self.assertTrue(all(slot[0] is not original_host for slot in free))
            following = count_readback.CountSnapshot(sources[1])
            self.assertEqual(following.wait(), (107, 109))
            torch.cuda.synchronize(device)
            reclaimed = count_readback.CountSnapshot(sources[2])
            self.assertIs(reclaimed._slot[0], original_host)
            self.assertEqual(reclaimed.wait(), (113, 127))
            self.assertEqual(len(pending), 0)

        def test_deferred_zero_and_long_sweep_overflow_match_synchronous_bins(self):
            fixtures = (
                ('zero', projected([[0, 0, 0, 0], [0, 0, 0, 0]], [0, 0]), 0, [4]),
                ('mask_and_sweep', projected([[0, 0, 8, 8], [1, 0, 3, 40]]), 144, [4]),
                ('overflow', projected([[0, 0, 8, 40], [0, 0, 8, 40]], [320, 320], (2., 1.)), 640, [4, 16]),
            )
            for name, value, expected_count, capacities in fixtures:
                with self.subTest(fixture=name):
                    reference = standard._build_known_size_bins(value, 8, 40, 'warp_radix')
                    with patch.object(standard, '_count_coverage', wraps=standard._count_coverage) as coverage:
                        deferred = standard._build_known_size_bins(value, 8, 40, 'warp_radix', defer=True)
                        self.assertIsInstance(deferred, standard._DeferredBins)
                        self.assertIsNone(deferred._bins)
                        actual = deferred.resolve()
                        self.assertIs(deferred.resolve(), actual)
                        self.assertEqual([call.args[-1] for call in coverage.call_args_list], capacities)
                    self.assertEqual(actual.num_rendered, expected_count)
                    self.assertEqual(actual.num_rendered, reference.num_rendered)
                    torch.testing.assert_close(actual.point_list, reference.point_list, rtol=0, atol=0)
                    torch.testing.assert_close(actual.ranges, reference.ranges, rtol=0, atol=0)
                    if name == 'zero':
                        self.assertEqual(torch.count_nonzero(actual.ranges).item(), 0)
                    elif name == 'overflow':
                        self.assertEqual(actual.point_list.tolist(), [1, 0] * 320)

        def test_stale_supplied_counts_throw_before_and_after_record_capacity_retry(self):
            fixtures = (
                projected([[0, 0, 8, 8], [1, 0, 3, 40]], [65, 80]),
                projected([[0, 0, 8, 40], [0, 0, 8, 40]], [319, 320]),
            )
            for index, value in enumerate(fixtures):
                with self.subTest(fixture=index):
                    with self.assertRaises(OverflowError):
                        standard._build_known_size_bins(value, 8, 40, 'warp_radix')
                    deferred = standard._build_known_size_bins(value, 8, 40, 'warp_radix', defer=True)
                    self.assertIsInstance(deferred, standard._DeferredBins)
                    with self.assertRaises(OverflowError):
                        deferred.resolve()
                    count_readback.CountSnapshot(torch.tensor([7, 11], device=device, dtype=torch.int64)).wait()
                    with self.assertRaises(OverflowError):
                        deferred.resolve()

    with torch.cuda.device(device), torch.cuda.stream(default), execution_context(device, execution_arch='cuda'):
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(RealCudaCountTests)
        result = unittest.TextTestRunner(verbosity=2, stream=sys.stdout).run(suite)
    return 0 if result.wasSuccessful() else 1


if __name__ == '__main__':
    if sys.argv[1:] == ['--worker', 'cuda']:
        raise SystemExit(cuda_worker())
    unittest.main()
