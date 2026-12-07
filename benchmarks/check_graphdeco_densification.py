"""Check composed edits against an installed Graphdeco trainer, on one GPU."""
import argparse
import copy
import os
import sys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--trainer', required=True)
    args = parser.parse_args()
    os.environ.update(GSWARP_DSL='forge', GSWARP_ARCH='vulkan')
    sys.path.insert(0, args.trainer)
    import torch
    import train
    from gswarp.forge import VulkanSHStorage
    from _densification import ATTRIBUTES, install
    options = argparse.ArgumentParser()
    opt = train.OptimizationParams(options).extract(options.parse_args([]))
    torch.manual_seed(712)
    template = train.GaussianModel(3)
    shapes = dict(xyz=(3,), f_dc=(1, 3), f_rest=(15, 3),
                  opacity=(1,), scaling=(3,), rotation=(4,))
    for name, shape in shapes.items():
        setattr(template, ATTRIBUTES[name], torch.nn.Parameter(torch.randn((129, *shape), device='cuda')))
    template._exposure = torch.nn.Parameter(torch.eye(3, 4, device='cuda')[None])
    template.spatial_lr_scale = 1.
    template.training_setup(opt)
    for group in template.optimizer.param_groups:
        group['params'][0].grad = torch.randn_like(group['params'][0])
    template.optimizer.step()
    template.optimizer.zero_grad(set_to_none=True)
    with torch.no_grad():
        template._scaling[::2].fill_(-7)
        template._scaling[1::2].fill_(-3)
        template._opacity[::5].fill_(-10)
        template.xyz_gradient_accum.fill_(0.01)
        template.xyz_gradient_accum[::7] = float('nan')
        template.denom.fill_(1)
        template.max_radii2D = torch.full((129,), 100., device='cuda')
    captured = template.capture()

    def restore():
        model = train.GaussianModel(3)
        model._exposure = template._exposure
        # Adam step tensors are mutated in place by step(). Each oracle needs
        # independent counters even though topology edits themselves preserve them.
        model.restore(copy.deepcopy(captured), opt)
        return model

    def compare(a, b):
        for ga, gb in zip(a.optimizer.param_groups, b.optimizer.param_groups):
            x, y = ga['params'][0], gb['params'][0]
            torch.testing.assert_close(x, y, atol=0, rtol=0)
            assert (x.grad is None) == (y.grad is None)
            for key, value in a.optimizer.state[x].items():
                torch.testing.assert_close(value, b.optimizer.state[y][key], atol=0, rtol=0)
        for key in ('max_radii2D', 'xyz_gradient_accum', 'denom'):
            torch.testing.assert_close(getattr(a, key), getattr(b, key), atol=0, rtol=0)
        assert a.tmp_radii is b.tmp_radii is None

    # Mixed clone/split/prune, empty appends, complete pruning, and the
    # reference's zeroed screen-radius policy, including a negative threshold.
    cases = [(0.001, .005, 1., None), (0.001, .005, 1., 20),
             (float('inf'), .005, 1., 20), (0.001, 1., 1., 20),
             (0., .005, 1., -1)]
    for case in cases:
        a, b = restore(), restore()
        with VulkanSHStorage(b.optimizer, share_rest_gradient=True) as storage:
            for name, value in storage.parameters.items():
                setattr(b, ATTRIBUTES[name], value)
            install(b, storage)
            rng = torch.cuda.get_rng_state()
            radii = torch.ones(129, device='cuda')
            a.densify_and_prune(*case, radii)
            after = torch.cuda.get_rng_state()
            torch.cuda.set_rng_state(rng)
            b.densify_and_prune(*case, radii)
            assert torch.equal(after, torch.cuda.get_rng_state())
            compare(a, b)
            for ga, gb in zip(a.optimizer.param_groups, b.optimizer.param_groups):
                x, y = ga['params'][0], gb['params'][0]
                assert x.grad is y.grad is None
                x.grad = torch.randn_like(x)
                y.grad = x.grad.clone()
            a.optimizer.step()
            b.optimizer.step()
            compare(a, b)
    print('5 topology cases: exact parameters, Adam states, RNG, auxiliaries and next optimizer step')


if __name__ == '__main__':
    main()
