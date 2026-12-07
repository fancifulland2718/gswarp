"""Diagnostic Graphdeco topology replay: freeze masks and split RNG, not parameters.

Mirrors the trainer's clone/split recipes. Recorded runs still derive masks from
the actual gradients. Replay keeps current parent attributes and scale-dependent
splits, while supplying the same selections and underlying random sequence.
This is a correctness diagnostic, never a scored throughput configuration.
"""
import torch


class TopologyReplay:
    def __init__(self, record=None, replay=None):
        self.record, self.replay = record, replay
        self.rows = torch.load(replay, weights_only=True, map_location='cpu') if replay else []
        self.index = 0

    def mask(self, kind, actual):
        if self.replay:
            row = self.rows[self.index]
            assert row['kind'] == kind and row['mask'].shape == actual.shape
            result = row['mask'].to(actual.device)
        else:
            self.rows.append(dict(kind=kind, mask=actual.cpu()))
            result = actual
        self.index += 1
        return result

    def split_rng(self, device):
        if self.replay:
            row = self.rows[self.index]
            assert row['kind'] == 'split_rng'
            torch.cuda.set_rng_state(row['state'], device)
        else:
            self.rows.append(dict(kind='split_rng', state=torch.cuda.get_rng_state(device)))
        self.index += 1

    def install(self, model):
        from utils.general_utils import build_rotation
        original_prune = model.prune_points

        def prune(mask):
            # Freeze before the model updates *both* leaves and density stats.
            # Freezing only _prune_optimizer would leave statistics on a
            # different point mapping when the live mask diverges.
            return original_prune(~self.mask('keep', ~mask))

        def clone(grads, threshold, extent):
            selected = torch.where(torch.norm(grads, dim=-1) >= threshold, True, False)
            selected = torch.logical_and(selected, model.get_scaling.max(dim=1).values <= model.percent_dense * extent)
            selected = self.mask('clone', selected)
            model.densification_postfix(model._xyz[selected], model._features_dc[selected],
                model._features_rest[selected], model._opacity[selected], model._scaling[selected],
                model._rotation[selected], model.tmp_radii[selected])

        def split(grads, threshold, extent, N=2):
            n = model.get_xyz.shape[0]
            padded = torch.zeros(n, device=model.get_xyz.device)
            padded[:grads.shape[0]] = grads.squeeze()
            selected = torch.where(padded >= threshold, True, False)
            selected = torch.logical_and(selected, model.get_scaling.max(dim=1).values > model.percent_dense * extent)
            selected = self.mask('split', selected)
            stds = model.get_scaling[selected].repeat(N, 1)
            means = torch.zeros((stds.size(0), 3), device=stds.device)
            self.split_rng(stds.device)
            samples = torch.normal(mean=means, std=stds)
            rots = build_rotation(model._rotation[selected]).repeat(N, 1, 1)
            xyz = torch.bmm(rots, samples.unsqueeze(-1)).squeeze(-1) + model.get_xyz[selected].repeat(N, 1)
            scaling = model.scaling_inverse_activation(model.get_scaling[selected].repeat(N, 1) / (0.8 * N))
            model.densification_postfix(xyz, model._features_dc[selected].repeat(N, 1, 1),
                model._features_rest[selected].repeat(N, 1, 1), model._opacity[selected].repeat(N, 1),
                scaling, model._rotation[selected].repeat(N, 1), model.tmp_radii[selected].repeat(N))
            model.prune_points(torch.cat((selected, torch.zeros(N * selected.sum(), device=selected.device, dtype=torch.bool))))

        model.prune_points = prune
        model.densify_and_clone = clone
        model.densify_and_split = split

    def finish(self):
        assert self.index == len(self.rows)
        if self.record:
            torch.save(self.rows, self.record)
        return len(self.rows)
