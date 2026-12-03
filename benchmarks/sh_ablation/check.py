"""Exercise SH storage tails, side-stream retained graphs and the saved geometry values."""

import argparse
import os
from pathlib import Path
import sys

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--checkout", type=Path, required=True)
p.add_argument("--output", type=Path, required=True)
p.add_argument(
    "--modes",
    nargs="+",
    default=[
        "base",
        "direct",
        "cull",
        "both",
        "bwd_only",
        "direct_empty",
        "both_empty",
    ],
)
args = p.parse_args()
if args.modes[0] != "base":
    p.error("run the baseline first")
root = args.checkout.resolve()
sys.path[:0] = [str(root), str(root / "benchmarks")]
import json
import torch
from rasterizer_microbench import _make_inputs, _settings
from gswarp import rasterizer
from gswarp._rasterizer import rasterize_gaussians as raw
from gswarp._internal.frontend.standard_autograd import _forward_args
from gswarp._stream import execution_context
from gswarp._internal.backends.warp import preprocess_ops as po, backward_ops as bo
from importlib import import_module

os.environ["GSWARP_WARP_BACKEND"] = "advanced"
torch.set_num_threads(4)


def validate():
    gen = torch.Generator(device="cuda").manual_seed(832)
    summary = []
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        for degree, k, hidden, noncontig in [
            (0, 16, 0, False),
            (1, 16, 64, False),
            (2, 9, 71, False),
            (2, 16, 71, True),
            (3, 16, 0, False),
            (3, 16, 97, True),
            (3, 16, 73, True),
            (3, 20, 71, False),
        ]:
            n = 97
            inp = _make_inputs(n, 43)
            with torch.no_grad():
                inp["means3D"][:hidden, 2] = -1
            sh = (
                torch.randn((n, k, 6 if noncontig else 3), device="cuda", generator=gen)
                * 2
            )
            if noncontig:
                sh = sh[:, :, ::2]
            inp["sh"] = sh.requires_grad_()
            inp["colors_precomp"] = sh.new_empty(0)
            settings = _settings(65, 77)._replace(
                sh_degree=degree, backward_mode="deterministic"
            )
            leaves = tuple(v for v in inp.values() if v.requires_grad)
            cot = torch.randn(3, 65, 77, device="cuda", generator=gen)

            def render():
                o = rasterizer.rasterize_gaussians(**inp, raster_settings=settings)
                st = o[0].grad_fn.forward_state
                return (
                    o,
                    o[0].mul(cot).mean() + o[2].alpha.mean() + o[2].depth.mean(),
                    st,
                )

            records = {}
            for mode in args.modes:
                bo._C4_LAUNCH_CACHE_SH_V3.clear()
                po._C4_LAUNCH_CACHE_FWD_SH.clear()
                bo.TRIAL_DIRECT = mode in (
                    "direct",
                    "both",
                    "bwd_only",
                    "direct_empty",
                    "both_empty",
                )
                bo.TRIAL_EMPTY = mode.endswith("_empty")
                po.TRIAL_CULL = mode in ("cull", "both", "both_empty")
                bo.TRIAL_CULL = po.TRIAL_CULL or mode == "bwd_only"
                key = "direct" if mode == "direct_empty" else mode
                if mode == "bwd_only":
                    key = "both"
                bo.TRIAL_KERNEL = (
                    bo._backward_rgb_from_sh_v3_warp_kernel
                    if mode == "base"
                    else getattr(
                        import_module(bo.__package__ + ".trial_" + key), "trial_" + key
                    )
                )
                a, loss, st = render()
                b, other, _ = render()
                grads0 = torch.autograd.grad(other, leaves)
                grads1 = torch.autograd.grad(loss, leaves, retain_graph=True)
                grads2 = torch.autograd.grad(loss, leaves)
                for g, h, j in zip(grads0, grads1, grads2):
                    assert torch.equal(g.view(torch.int32), h.view(torch.int32))
                    assert torch.equal(h.view(torch.int32), j.view(torch.int32))
                rad = a[1]
                visible = rad > 0
                gradsh = grads1[next(i for i, t in enumerate(leaves) if t is sh)]
                assert torch.count_nonzero(gradsh[~visible]).item() == 0
                assert torch.count_nonzero(gradsh[:, (degree + 1) ** 2 :]).item() == 0
                outs = [v.detach().clone() for v in (a[0], rad, *a[2])]
                if mode == "base":
                    baseline = (
                        outs,
                        grads1,
                        st.preprocess.rgb.clone(),
                        st.preprocess.clamped.clone(),
                    )
                for x, y in zip(outs + list(grads1), baseline[0] + list(baseline[1])):
                    assert torch.equal(x, y), (degree, k, hidden, mode)
                rgb, clamp = st.preprocess.rgb, st.preprocess.clamped
                assert torch.equal(rgb[visible], baseline[2][visible]) and torch.equal(
                    clamp[visible], baseline[3][visible]
                )
                records[mode] = dict(
                    private_rgb_different=int((rgb != baseline[2]).any(dim=1).sum()),
                    private_clamp_different=int(
                        (clamp != baseline[3]).any(dim=1).sum()
                    ),
                )
                raw_args = _forward_args(
                    settings,
                    inp["means3D"],
                    inp["colors_precomp"],
                    inp["opacities"],
                    inp["scales"],
                    inp["rotations"],
                    inp["cov3Ds_precomp"],
                    sh,
                )
                with torch.no_grad(), execution_context(inp["means3D"].device):
                    raw_geom = raw(*raw_args)[5]
                if mode == "base":
                    baseline_geom = raw_geom.clone()
                records[mode]["raw_geometry_different_bytes"] = int(
                    (raw_geom != baseline_geom).sum()
                )
                if mode == "bwd_only":
                    assert not any(records[mode].values())
            summary.append(
                dict(
                    degree=degree,
                    coefficients=k,
                    behind=hidden,
                    noncontiguous=noncontig,
                    visible=int(visible.sum()),
                    modes=records,
                )
            )
    stream.synchronize()
    return summary


summary = validate()
rasterizer.clear_warp_caches()
args.output.write_text(json.dumps(summary, indent=2), encoding="utf8")
print("all cases passed")
