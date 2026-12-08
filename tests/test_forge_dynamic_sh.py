"""Topology edits, Adam semantics and storage retirement on a real Vulkan GPU."""
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import unittest


@unittest.skipUnless(importlib.util.find_spec('taichi_forge'), 'requires Forge')
class DynamicSHTests(unittest.TestCase):
    def test_dynamic_storage(self):
        env = dict(os.environ, GSWARP_DSL='forge', GSWARP_ARCH='vulkan')
        worker = subprocess.run([sys.executable, __file__, '--worker'], env=env,
                                capture_output=True, text=True, timeout=180)
        if worker.returncode == 77:
            self.skipTest('requires matching Torch CUDA / Forge Vulkan')
        self.assertEqual(worker.returncode, 0, worker.stdout + worker.stderr)


def run():
    import gc
    import torch
    import pytest
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from gswarp.forge import VulkanSHStorage
    from gswarp._internal.backends.forge import runtime
    ti = runtime.ti
    if not torch.cuda.is_available() or not ti.lang.misc.is_arch_supported(ti.vulkan):
        sys.exit(77)
    device = torch.device('cuda:0')
    if runtime.resolve_target(device).device != device:
        sys.exit(77)
    torch.manual_seed(712)

    def optimizer(count=19):
        def leaf(shape):
            value = torch.randn((count, *shape), device=device)
            if shape == (15, 3):
                value = value.transpose(1, 2).contiguous().transpose(1, 2)
            return torch.nn.Parameter(value)
        return torch.optim.Adam([
            dict(name=name, params=[leaf(shape)])
            for name, shape in (('xyz', (3,)), ('f_dc', (1, 3)), ('f_rest', (15, 3)), ('opacity', (1,)))
        ], lr=0.001, fused=True, amsgrad=True)

    def parameters(opt):
        return {g['name']: g['params'][0] for g in opt.param_groups}

    def compare(a, b):
        for name, x in parameters(a).items():
            y = parameters(b)[name]
            torch.testing.assert_close(x, y, rtol=0, atol=0)
            assert (x.grad is None) == (y.grad is None)
            if x.grad is not None:
                torch.testing.assert_close(x.grad, y.grad, rtol=0, atol=0)
            assert a.state.get(x, {}).keys() == b.state.get(y, {}).keys()
            for key, value in a.state.get(x, {}).items():
                torch.testing.assert_close(value, b.state[y][key], rtol=0, atol=0)

    def step(a, b):
        for name, x in parameters(a).items():
            y = parameters(b)[name]
            x.grad = torch.randn_like(x)
            y.grad = torch.empty_like(y).copy_(x.grad)
        a.step(); b.step()

    def reference(opt, operation, argument):
        with torch.no_grad():
            for group in opt.param_groups:
                name, old = group['name'], group['params'][0]
                if operation == 'replace' and name != argument[0]:
                    continue
                def transform(value, state=False):
                    if operation == 'append':
                        tail = torch.zeros_like(argument[name]) if state else argument[name]
                        return torch.cat((value, tail))
                    if operation == 'select':
                        return value[argument]
                    return torch.zeros_like(argument[1]) if state else argument[1]
                value = torch.nn.Parameter(transform(old), requires_grad=old.requires_grad)
                state = opt.state.pop(old, {})
                for key in ('exp_avg', 'exp_avg_sq', 'max_exp_avg_sq'):
                    if key in state:
                        state[key] = transform(state[key], True)
                group['params'][0] = value
                if state:
                    opt.state[value] = state

    a, b = optimizer(), optimizer()
    with torch.no_grad():
        for x, y in zip(parameters(a).values(), parameters(b).values()):
            y.copy_(x)
    step(a, b)
    with VulkanSHStorage(b) as storage:
        compare(a, b)  # Enrollment preserves existing gradients and Adam step.
        # Enrollment may normalize noncontiguous leaves, grads and moments.
        a.step(); b.step()
        compare(a, b)
        for operation in ('append', 'select', 'replace', 'rewrite', 'empty_rewrite', 'empty_append', 'all_true', 'empty_select', 'append'):
            if operation in ('append', 'empty_append'):
                argument = {n: torch.randn((0 if operation == 'empty_append' else 5, *p.shape[1:]), device=device)
                            for n, p in parameters(a).items()}
                reference(a, 'append', argument); storage.append(argument)
            elif operation in ('rewrite', 'empty_rewrite'):
                n = len(parameters(a)['xyz'])
                mask = torch.arange(n, device=device) % 2 == 0
                if operation == 'empty_rewrite':
                    mask.fill_(False)
                rows = {name: torch.randn((0 if operation == 'empty_rewrite' else 7, *p.shape[1:]), device=device)
                        for name, p in parameters(a).items()}
                retained = storage.parameters['f_rest'].detach()
                retained_values = retained.clone()
                reference(a, 'select', mask)
                reference(a, 'append', rows)
                storage.rewrite(mask, rows)
                torch.testing.assert_close(retained, retained_values, atol=0, rtol=0)
                del retained, retained_values
            elif operation in ('select', 'all_true', 'empty_select'):
                n = len(parameters(a)['xyz'])
                argument = torch.arange(n, device=device) % 3 != 0
                if operation != 'select':
                    argument.fill_(operation == 'all_true')
                reference(a, 'select', argument); storage.select(argument)
            else:
                for name in ('opacity', 'f_rest'):
                    argument = (name, torch.randn_like(parameters(a)[name]))
                    reference(a, operation, argument); storage.replace(argument[1], name)
                    compare(a, b)
            compare(a, b)
            step(a, b)
            compare(a, b)
        before = storage.parameters
        with pytest.raises(ValueError):
            storage.append({'f_rest': torch.zeros((1, 15, 3), device=device)})
        with pytest.raises(ValueError):
            storage.select(torch.ones(storage.count, device=device))
        assert all(storage.parameters[n] is p for n, p in before.items())
        with torch.cuda.stream(torch.cuda.Stream()):
            with pytest.raises(RuntimeError, match='stream'):
                storage.collect()

    # Retained autograd graphs, detached aliases and native bindings independently
    # pin generations. Empty appends must still clear gradients/create fresh leaves.
    opt = optimizer(17)
    with VulkanSHStorage(opt, idle_bytes=1024**2) as storage:
        old = storage.parameters['f_rest']
        expected = old.detach().clone()
        loss = old.square().sum()
        alias = old.detach()[::2]
        native = ti.interop.from_external(old, element_shape=(3,))
        def edit():
            storage.append({n: p.detach()[:0] for n, p in storage.parameters.items()})
        for _ in range(3):
            edit()
            assert storage.parameters['f_rest'].data_ptr() != old.data_ptr()
        loss.backward()
        torch.testing.assert_close(old.grad, expected * 2)
        del old, loss
        gc.collect()
        assert storage.statistics()['pinned_bytes'] > 0
        torch.testing.assert_close(alias, expected[::2])
        del alias
        gc.collect()
        assert storage.statistics()['pinned_bytes'] > 0  # native binding alone
        del native
        gc.collect()
        assert storage.statistics()['pinned_bytes'] == 0
        allocations = storage.statistics()['allocations']
        for _ in range(30):
            edit()
        assert storage.statistics()['allocations'] == allocations
        assert storage.statistics()['reuses'] >= 30
        detached = storage.parameters['f_rest'].detach()
    torch.testing.assert_close(detached, expected)  # escaped CUDA data survives close
    with pytest.raises(RuntimeError, match='closed'):
        storage.collect()

    # Zero idle budget releases completed generations after graph references die.
    with VulkanSHStorage(optimizer(), idle_bytes=0) as storage:
        storage.select(torch.ones(storage.count, dtype=torch.bool, device=device))
        torch.cuda.synchronize()
        storage.collect()
        assert storage.statistics()['retired_bytes'] == 0
    print('dynamic SH: exact Adam/parameter equivalence and lifetime checks passed')

    # A phase change affects idle history only. Aliases/native views survive a
    # zero budget, current storage stays bound, and editing can resume later.
    with VulkanSHStorage(optimizer(23), share_rest_gradient=True) as storage:
        alias = storage.parameters['f_rest'].detach()
        expected = alias.clone()
        native = ti.interop.from_external(alias, element_shape=(3,))
        storage.select(torch.ones(storage.count, dtype=torch.bool, device=device))
        current = storage.parameters['f_rest']
        pointer = current.data_ptr()
        gradient_bytes = storage.statistics()['gradient_bytes']
        storage.set_idle_budget(0)
        assert storage.statistics()['pinned_bytes'] > 0
        torch.testing.assert_close(alias, expected, atol=0, rtol=0)
        del alias, native
        gc.collect()
        torch.cuda.synchronize()
        storage.collect()
        assert storage.statistics()['retired_bytes'] == 0
        assert storage.statistics()['gradient_bytes'] == gradient_bytes
        assert storage.parameters['f_rest'].data_ptr() == pointer
        torch.testing.assert_close(current, expected, atol=0, rtol=0)
        for invalid in (-1, 1.5):
            with pytest.raises(ValueError):
                storage.set_idle_budget(invalid)
        assert storage.statistics()['idle_budget_bytes'] == 0
        del current
        storage.set_idle_budget(1024**2)
        storage.select(torch.ones(storage.count, dtype=torch.bool, device=device))
        assert storage.statistics()['retired_bytes'] > 0
        torch.testing.assert_close(storage.parameters['f_rest'], expected, atol=0, rtol=0)
    print('dynamic SH: phase retention preserves loans/current data and resumes edits')

    from gswarp import GaussianRasterizer, GaussianRasterizationSettings
    from gswarp._internal.backends.forge.shared_storage import _sh_parameters
    opt = optimizer(37)
    with torch.no_grad():
        parameters(opt)['xyz'][:, :2].mul_(0.1)
        parameters(opt)['xyz'][:, 2].abs_().add_(2)
    config = GaussianRasterizationSettings(28, 33, 1., 1., torch.zeros(3, device=device), 1.,
        torch.eye(4, device=device), torch.eye(4, device=device), 3, torch.zeros(3, device=device), False, depth_mode='none')

    def image_for(values):
        means = values['xyz']
        n = len(means)
        return GaussianRasterizer(config)(means3D=means, means2D=torch.zeros_like(means),
            opacities=values['opacity'].sigmoid(), scales=means.new_full((n, 3), .08),
            rotations=means.new_tensor([1, 0, 0, 0]).repeat(n, 1),
            dc=values['f_dc'], shs=values['f_rest'])[0]

    with VulkanSHStorage(opt, share_rest_gradient=True) as storage:
        values = storage.parameters
        old_rest = values['f_rest']
        loss = image_for(values).sum()
        first, = torch.autograd.grad(loss, old_rest, retain_graph=True)
        assert ti.interop.torch_vulkan_view(first, element_shape=(3,)) is not None
        expected = first.clone()
        alias = torch.from_dlpack(first)[::2]
        del first
        second, = torch.autograd.grad(2 * loss, old_rest, retain_graph=True)
        assert ti.interop.torch_vulkan_view(second, element_shape=(3,)) is None
        torch.testing.assert_close(second, 2 * expected, atol=1e-5, rtol=2e-4)
        storage.append({name: p[:5].detach() for name, p in values.items()})
        torch.cuda.synchronize()
        storage.collect()
        assert storage.statistics()['retired_gradient_bytes'] > 0
        torch.testing.assert_close(alias, expected[::2], atol=0, rtol=0)
        del alias
        storage.collect()
        assert storage.statistics()['retired_gradient_bytes'] == 0
        # An old graph can borrow a smaller prefix of the new output capacity.
        small, = torch.autograd.grad(loss, old_rest)
        assert small.shape == old_rest.shape
        torch.testing.assert_close(small, expected, atol=1e-5, rtol=2e-4)
        view = ti.interop.from_external(small, element_shape=(3,))
        del small
        current = storage.parameters
        g, = torch.autograd.grad(image_for(current).sum(), current['f_rest'])
        assert ti.interop.torch_vulkan_view(g, element_shape=(3,)) is None
        del view, g
        ordinary = {name: p.detach().clone().requires_grad_(p.requires_grad) for name, p in current.items()}
        expected, = torch.autograd.grad(image_for(ordinary).sum(), ordinary['f_rest'])
        image_for(current).sum().backward()
        assert ti.interop.torch_vulkan_view(current['f_rest'].grad, element_shape=(3,)) is not None
        torch.testing.assert_close(current['f_rest'].grad, expected, atol=1e-5, rtol=2e-4)
        # Accumulation must not overwrite the previous shared gradient.
        image_for(current).sum().backward()
        torch.testing.assert_close(current['f_rest'].grad, 2 * expected, atol=2e-5, rtol=2e-4)
        assert storage.statistics()['cache_moments'] is False
    assert not _sh_parameters
    print('dynamic shared gradient: topology, retained views and accumulation passed')

    # Keeping capacity-backed moments remains an explicit, equivalent option.
    import copy
    a = optimizer(23)
    b = copy.deepcopy(a)
    step(a, b)
    with VulkanSHStorage(b, cache_moments=True) as storage:
        compare(a, b)
        mask = torch.arange(23, device=device) % 2 == 0
        reference(a, 'select', mask)
        storage.select(mask)
        step(a, b)
        compare(a, b)
        assert storage.statistics()['cache_moments'] is True

    # Failure after allocating the separate gradient must retire that session.
    from unittest.mock import patch
    from gswarp._internal.backends.forge.parameter_storage import _Generation, _GradientPool
    closed = []
    original_close = _GradientPool.close
    def close(pool):
        original_close(pool)
        closed.append(pool.current is None and not pool.retired)
    with patch.object(_GradientPool, 'close', close), patch.object(
            _Generation, 'bind_gradient', side_effect=RuntimeError('prepare failed')):
        with pytest.raises(RuntimeError, match='prepare failed'):
            VulkanSHStorage(optimizer(), share_rest_gradient=True)
    assert closed == [True] and not _sh_parameters


if __name__ == '__main__':
    if '--worker' in sys.argv:
        run()
    else:
        unittest.main()
