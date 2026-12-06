"""Public method parity, including Flow contributor order and grad-prep modes."""

import importlib.util
import os
import unittest
from contextlib import nullcontext
from unittest.mock import patch

import torch
from test_classic_variant_methods_cuda import (
    _inputs,
    _settings,
    _twod_inputs,
    _twod_settings,
)
from test_forge_cuda import dsl, parameters, scene, settings

from gswarp import rasterizer_flow as flow
from gswarp.methods.generated_3dgs import rasterize_gaussians as generated
from gswarp.methods.mip_3dgs import rasterize_gaussians as mip
from gswarp.methods.twodgs import rasterize_surfels


@unittest.skipUnless(
    torch.cuda.is_available() and importlib.util.find_spec("taichi_forge"), "Forge CUDA"
)
class MethodTests(unittest.TestCase):
    def compare(self, render, inputs, config, flat=False):
        values, grads = [], []
        for backend in ("warp", "forge"):
            guard = (
                patch("warp.launch", side_effect=AssertionError("Unexpected Warp launch"))
                if backend == "forge"
                else nullcontext()
            )
            with dsl(backend), guard:
                outputs = render(**inputs, raster_settings=config)
                if not flat:
                    image, radii, meta = outputs
                    outputs = (image, radii, *meta)
                values.append([x.detach().clone() for x in outputs])
                loss = sum(
                    (x * torch.cos(torch.arange(x.numel(), device=x.device)).reshape_as(x)).sum()
                    for x in outputs
                    if x.requires_grad
                )
                grads.append(torch.autograd.grad(loss, parameters(inputs)))
        for a, b in zip(*values):
            torch.testing.assert_close(a, b, atol=2e-5, rtol=3e-5)
        for a, b in zip(*grads):
            torch.testing.assert_close(a, b, atol=2e-3, rtol=8e-5)
            self.assertLess(float((a - b).norm()), 1.5e-5 * max(1.0, float(a.norm())))

    def test_variants(self):
        self.compare(generated, _inputs(), _settings())
        self.compare(mip, scene(count=31), _settings(mip_filter=1.25))
        self.compare(rasterize_surfels, _twod_inputs(), _twod_settings(), flat=True)

    def test_surfel_replay_keeps_forward_arch(self):
        inputs = _twod_inputs()
        with dsl("forge"), patch.dict(os.environ, GSWARP_FORGE_ARCH="cuda"):
            image = rasterize_surfels(**inputs, raster_settings=_twod_settings()).color
            expected = torch.autograd.grad(image.sum(), inputs["means3D"], retain_graph=True)[0]
        with dsl("warp"), patch.dict(os.environ, GSWARP_FORGE_ARCH="cpu"):
            actual = torch.autograd.grad(image.sum(), inputs["means3D"])[0]
        torch.testing.assert_close(actual, expected)

    def test_flow(self):
        config = flow.GaussianRasterizationSettings(**settings()._asdict())
        old_k = flow.get_flow_topk()
        try:
            flow.set_flow_topk(3)
            for grad in (True, False):
                for aux in (True, False):
                    with self.subTest(grad=grad, aux=aux):
                        self.compare(
                            flow.rasterize_gaussians,
                            scene(sh=True, cov=aux),
                            config._replace(enable_flow_grad=grad, compute_flow_aux=aux),
                            flat=True,
                        )
        finally:
            flow.set_flow_topk(old_k)

    def test_flow_empty_and_graph_reuse(self):
        config = flow.GaussianRasterizationSettings(**settings()._asdict())
        for count in (0, 15):
            d = scene(count=count)
            with dsl("forge"):
                out = flow.rasterize_gaussians(**d, raster_settings=config)
                if count == 0:
                    self.assertEqual(out[7].shape, (flow.get_flow_topk(), 35, 49))
                    self.assertTrue((out[7] == -1).all())
                    self.assertTrue(all(torch.count_nonzero(t) == 0 for t in out[8:]))
                loss = out[0].sum()
            with dsl("warp"):
                first = torch.autograd.grad(loss, parameters(d), retain_graph=True)
                second = torch.autograd.grad(loss, parameters(d))
            for a, b in zip(first, second):
                torch.testing.assert_close(a, b)
