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
            y.grad = x.grad.clone()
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
        for operation in ('append', 'select', 'replace', 'empty_append', 'all_true', 'empty_select', 'append'):
            if operation in ('append', 'empty_append'):
                argument = {n: torch.randn((0 if operation == 'empty_append' else 5, *p.shape[1:]), device=device)
                            for n, p in parameters(a).items()}
                reference(a, 'append', argument); storage.append(argument)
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


if __name__ == '__main__':
    if '--worker' in sys.argv:
        run()
    else:
        unittest.main()
