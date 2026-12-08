"""Exact-size sort scratch must be fully emitted before its first read."""

import importlib.util
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch


@unittest.skipUnless(importlib.util.find_spec('taichi_forge'), 'requires Forge')
class SortScratchTests(unittest.TestCase):
    def test_scratch_is_written_before_sort_with_independent_lengths(self):
        self._check_written_scratch()

    def test_legacy_allocator_without_zero_fill_still_sorts_correctly(self):
        from gswarp._internal.backends.forge import tiles

        with patch.dict(tiles._sort_scratch_kwargs, {}, clear=True):
            self._check_written_scratch(legacy_signature=True)

    def _check_written_scratch(self, *, legacy_signature=False):
        from gswarp._internal.backends.forge import runtime, tiles

        allocations = []
        sentinel = object()

        def allocate(dtype, count, *, zero_fill=None):
            if 'zero_fill' in tiles._sort_scratch_kwargs:
                self.assertIs(zero_fill, False)
            else:
                self.assertIsNone(zero_fill)
            array = SimpleNamespace(dtype=dtype, shape=(count,), data=[sentinel] * count)
            allocations.append(array)
            return array

        def legacy_allocate(dtype, count):
            # Its old signature rejects even zero_fill=None, proving omission.
            return allocate(dtype, count)

        def emit(kernel, payload, packed, keys, values, *, outputs):
            self.assertIs(kernel, tiles.emit)
            self.assertEqual(outputs, ())
            self.assertEqual(keys.shape, (len(payload),))
            self.assertEqual(values.shape, keys.shape)
            self.assertIsNot(keys, values)
            for index, (key, value) in enumerate(payload):
                keys.data[index], values.data[index] = key, value

        def sort(keys, values, packed, ranges, ids, checkpoint):
            self.assertFalse(any(value is sentinel for value in keys.data + values.data))
            ids[:] = [value for _, value in sorted(zip(keys.data, values.data), key=lambda pair: pair[0])]
            self.assertIs(checkpoint, checkpoint_token)

        checkpoint_token = object()
        allocator = legacy_allocate if legacy_signature else allocate
        with patch.object(tiles.ti, 'ndarray', allocator), patch.object(runtime, 'launch', emit), \
                patch.object(tiles, 'sort_and_export', sort):
            for packed in (True, False):
                for count in (1, 7, 33, 7):
                    with self.subTest(packed=packed, count=count):
                        # Equal keys also exercise the stable payload ordering contract.
                        payload = [((index * 5) % 3, index) for index in range(count)]
                        ids = [sentinel] * count
                        tiles.native_tile_sort((payload,), ids, object(), packed=packed,
                                               checkpoint=checkpoint_token)
                        self.assertEqual(ids, sorted(range(count), key=lambda index: payload[index][0]))
                        self.assertEqual(allocations[-2].dtype, tiles.ti.i64 if packed else tiles.ti.i32)
                        self.assertEqual(allocations[-1].dtype, tiles.ti.i32)

    def test_failed_emission_never_sorts_partial_contents(self):
        from gswarp._internal.backends.forge import runtime, tiles

        with patch.object(tiles.ti, 'ndarray', side_effect=lambda *a, **kw: object()), \
                patch.object(runtime, 'launch', side_effect=RuntimeError('emit failed')), \
                patch.object(tiles, 'sort_and_export') as sort:
            with self.assertRaisesRegex(RuntimeError, 'emit failed'):
                tiles.native_tile_sort((), [0], object(), packed=True)
            sort.assert_not_called()


def run_worker(arch):
    """Real emit/sort, poisoned buffers, and zero-filled image/gradient oracle."""
    os.environ.update(GSWARP_DSL='forge', GSWARP_ARCH=arch)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import numpy as np
    import torch
    from gswarp import set_tile_coverage_mode
    from gswarp._internal.backends.forge import runtime, tiles
    from test_forge_cuda import parameters, render, scene, settings

    if tiles._sort_scratch_kwargs.get('zero_fill') is not False:
        raise RuntimeError('The poison worker requires local Forge ndarray(zero_fill=False) support')
    if not torch.cuda.is_available() or not runtime.ti.lang.misc.is_arch_supported(getattr(runtime.ti, arch)):
        sys.exit(77)
    runtime.resolve_target(torch.device('cuda:0'))
    ndarray = tiles.ti.ndarray
    native_tile_sort = tiles.native_tile_sort
    launch = runtime.launch
    sort_and_export = tiles.sort_and_export
    checks = []

    def evaluate(data, config, *, check=False):
        def tested_sort(*args, **kwargs):
            scratch, poisoned = [], set()

            def allocate(dtype, shape, **options):
                # Only the two explicit allocations at this function's entry
                # are under test. Runtime/plan allocations pass through intact.
                if len(scratch) >= 2 or options.get('zero_fill') is not False:
                    return ndarray(dtype, shape, **options)
                value = ndarray(dtype, shape, **(options if check else options | {'zero_fill': True}))
                scratch.append(value)
                return value

            def emit(kernel, *arguments, **options):
                if kernel is tiles.emit:
                    assert len(scratch) == 2
                    assert all(actual is target for actual, target in zip(arguments[-2:], scratch, strict=True))
                    if check:
                        for value in scratch:
                            value.fill(-1)
                            poisoned.add(id(value))
                return launch(kernel, *arguments, **options)

            def checked_sort(keys, values, packed, ranges, ids, checkpoint=None):
                assert len(scratch) == 2 and keys is scratch[0] and values is scratch[1]
                if check:
                    assert poisoned == {id(keys), id(values)}
                    # Test-only readback catches gaps before sort can hide poison.
                    key_data, value_data = keys.to_numpy(), values.to_numpy()
                    assert keys.shape == values.shape == (len(ids),)
                    assert np.all(key_data >= 0) and np.all(value_data >= 0)
                    checks.append((packed, len(ids)))
                return sort_and_export(keys, values, packed, ranges, ids, checkpoint)

            with patch.object(tiles.ti, 'ndarray', allocate), patch.object(runtime, 'launch', emit), \
                    patch.object(tiles, 'sort_and_export', checked_sort):
                return native_tile_sort(*args, **kwargs)

        with patch.object(tiles, 'native_tile_sort', tested_sort):
            radii, outputs = render(data, config)
            image = outputs[0]
            grads = torch.autograd.grad(image.square().sum(), parameters(data)) if len(data['means3D']) else ()
            return radii.detach().clone(), tuple(t.detach().clone() for t in outputs), grads

    for coverage in ('snugbox', 'accutile_sweep', 'conic_rect'):
        set_tile_coverage_mode(coverage)
        for mode, packed in (('warp_radix', True), ('warp_depth_stable_tile', False)):
            config = settings()._replace(binning_sort_mode=mode)
            for count in (0, 1, 47, 83, 47):
                data = scene(count=count)
                before = len(checks)
                expected = evaluate(data, config)
                actual = evaluate(data, config, check=True)
                assert all(is_packed == packed for is_packed, _ in checks[before:])
                if count == 0:
                    assert len(checks) == before, 'empty scenes must not allocate native sort scratch'
                elif count > 1:
                    assert len(checks) > before, 'must exercise real nonempty native sorting'
                torch.testing.assert_close(actual[0], expected[0], atol=0, rtol=0)
                for got, want in zip(actual[1], expected[1], strict=True):
                    torch.testing.assert_close(got, want, atol=0, rtol=0)
                for got, want in zip(actual[2], expected[2], strict=True):
                    torch.testing.assert_close(got, want, atol=2e-5, rtol=3e-5)
    assert {packed for packed, _ in checks} == {True, False}
    assert len({count for _, count in checks}) > 1
    print(f'{arch} sort scratch: {len(checks)} poisoned emits; all coverage modes, lengths and gradients passed')


if __name__ == '__main__':
    if '--worker' in sys.argv:
        run_worker(sys.argv[sys.argv.index('--worker') + 1])
    else:
        unittest.main()
