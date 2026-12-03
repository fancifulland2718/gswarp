"""A trainer-owned fixed-topology Adam capture for the phase benchmark."""

import math

import torch


class PersistentAdam:
    def __init__(self, groups, capture):
        params = [group["params"][0] for group in groups]
        for p in params:
            p.grad = torch.zeros_like(p)
        self.lr = torch.zeros((), device=params[0].device)
        groups[0]["lr"] = self.lr
        self.optimizer = torch.optim.Adam(groups, eps=1e-15, capturable=True)
        # Materialize moments before capture. A zero-gradient step leaves values
        # unchanged, then reset the counters to match an uninitialized optimizer.
        self.optimizer.step()
        for state in self.optimizer.state.values():
            state["step"].zero_()
        self.graph = None
        if capture:
            self.graph = torch.cuda.CUDAGraph()
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.graph(self.graph, stream=stream):
                self.optimizer.step()
                self.optimizer.zero_grad(set_to_none=False)

    def step(self):
        if self.graph is None:
            self.optimizer.step()
            self.optimizer.zero_grad(set_to_none=False)
        else:
            self.graph.replay()


def compare_updates():
    generator = torch.Generator(device="cuda").manual_seed(257)
    initial = [torch.randn((512, width), device="cuda", generator=generator) for width in (3, 48)]
    inputs = [[p.clone().requires_grad_() for p in initial] for _ in range(3)]

    def groups(params):
        return [dict(params=[p], lr=lr) for p, lr in zip(params, (0.001, 0.0025))]

    regular = torch.optim.Adam(groups(inputs[0]), eps=1e-15)
    eager = PersistentAdam(groups(inputs[1]), False)
    graph = PersistentAdam(groups(inputs[2]), True)
    for j in range(12):
        gradients = [torch.randn(p.shape, device="cuda", generator=generator) for p in initial]
        lr = 0.001 * math.exp(-j / 4)
        regular.param_groups[0]["lr"] = lr
        for owner in (eager, graph):
            owner.lr.fill_(lr)
        for p, g in zip(inputs[0], gradients):
            p.grad = g
        for params in inputs[1:]:
            for p, g in zip(params, gradients):
                p.grad.copy_(g)
        regular.step()
        regular.zero_grad(set_to_none=True)
        eager.step()
        graph.step()
    errors = {}
    for i, other in ((0, regular), (1, eager.optimizer)):
        diffs = []
        for a, b in zip(inputs[i], inputs[2]):
            for x, y in [
                (a, b),
                *((other.state[a][k], graph.optimizer.state[b][k]) for k in ("exp_avg", "exp_avg_sq")),
            ]:
                torch.testing.assert_close(x, y, atol=3e-6, rtol=2e-5)
                diffs.append(float((x - y).abs().max()))
            assert graph.optimizer.state[b]["step"].item() == 12
        errors["eager" if i == 0 else "persistent_eager"] = max(diffs)
    return errors
