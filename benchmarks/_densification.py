"""Compose Graphdeco's clone/split/prune edits into one optimizer rewrite.

This is trainer integration, not a different densification policy. The callback
keeps old rows then appends new ones and publishes fresh gradient-free leaves.
"""
import torch

ATTRIBUTES = dict(xyz='_xyz', f_dc='_features_dc', f_rest='_features_rest',
                  opacity='_opacity', scaling='_scaling', rotation='_rotation')


@torch.no_grad()
def densify_and_prune(model, rewrite, max_grad, min_opacity, extent, max_screen_size, radii):
    from utils.general_utils import build_rotation
    grads = model.xyz_gradient_accum / model.denom
    grads[grads.isnan()] = 0.0
    scales = model.get_scaling
    largest = scales.max(dim=1).values
    clone = (torch.norm(grads, dim=-1) >= max_grad) & (largest <= model.percent_dense * extent)
    split = (grads.squeeze(-1) >= max_grad) & (largest > model.percent_dense * extent)
    old = {name: getattr(model, attr) for name, attr in ATTRIBUTES.items()}
    # Sample every split child before pruning, in the original repeat order.
    # Removing invisible children before this step would change later RNG draws.
    stds = scales[split].repeat(2, 1)
    samples = torch.normal(mean=torch.zeros_like(stds), std=stds)
    rots = build_rotation(old['rotation'][split]).repeat(2, 1, 1)
    children = {name: value[split].repeat(2, *([1] * (value.ndim - 1)))
                for name, value in old.items()}
    children['xyz'] = torch.bmm(rots, samples.unsqueeze(-1)).squeeze(-1) + children['xyz']
    children['scaling'] = model.scaling_inverse_activation(stds / 1.6)
    prune = (model.get_opacity < min_opacity).squeeze(-1)
    child_prune = (model.opacity_activation(children['opacity']) < min_opacity).squeeze(-1)
    if max_screen_size:
        # The reference resets max_radii2D at both append boundaries, including
        # empty appends. Preserve that behavior instead of changing its policy.
        prune |= (largest > 0.1 * extent) | (0 > max_screen_size)
        child_prune |= (model.scaling_activation(children['scaling']).max(dim=1).values > 0.1 * extent) | (0 > max_screen_size)
    clone &= ~prune
    rows = {name: torch.cat((value[clone], children[name][~child_prune]))
            for name, value in old.items()}
    parameters = rewrite(~(split | prune), rows)
    for name, value in parameters.items():
        setattr(model, ATTRIBUTES[name], value)
    n = len(model.get_xyz)
    model.xyz_gradient_accum = torch.zeros((n, 1), device=model.get_xyz.device)
    model.denom = torch.zeros((n, 1), device=model.get_xyz.device)
    model.max_radii2D = torch.zeros(n, device=model.get_xyz.device)
    model.tmp_radii = None
    torch.cuda.empty_cache()


def install(model, storage):
    rewrite = storage.rewrite
    model.densify_and_prune = lambda *args, **kwargs: densify_and_prune(model, rewrite, *args, **kwargs)
