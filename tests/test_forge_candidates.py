"""Compare intermediate camera-space outputs and conservative cull predicates."""

import importlib.util
import unittest

import torch
import warp as wp
from test_forge_cuda import scene, settings

from gswarp._internal.backends.warp import preprocess_kernels as warp
from gswarp._stream import execution_context as warp_context


@unittest.skipUnless(
    torch.cuda.is_available() and importlib.util.find_spec("taichi_forge"), "Forge CUDA"
)
class CandidateTests(unittest.TestCase):
    def test_projection(self):
        from gswarp._internal.backends.forge import geometry as f
        from gswarp._internal.backends.forge.runtime import execution_context, launch

        d, s = scene(count=150), settings()
        m, scales, rotations = d["means3D"], d["scales"], d["rotations"]
        cov = m.new_empty((len(m), 6))
        ref_cov = torch.empty_like(cov)

        def vec(x):
            return wp.from_torch(x, dtype=wp.vec3)

        with warp_context(m.device):
            wp.launch(
                warp._cov3d_from_scale_rotation_warp_kernel,
                dim=len(m),
                inputs=[
                    vec(scales),
                    wp.from_torch(rotations, dtype=wp.vec4),
                    1.2,
                    wp.from_torch(ref_cov.reshape(-1)),
                ],
                device=str(m.device),
            )
        with execution_context(m.device):
            launch(f.covariance, scales, rotations, 1.2, cov)
        torch.testing.assert_close(cov, ref_cov)
        for mode, kernel, extra in (
            ("none", warp._project_visible_points_warp_kernel, []),
            (
                "scale",
                warp._project_preprocess_visible_points_scale_warp_kernel,
                [vec(scales), 1.2],
            ),
            (
                "covariance",
                warp._project_preprocess_visible_points_cov_warp_kernel,
                [wp.from_torch(ref_cov.reshape(-1))],
            ),
        ):
            w, h = s.image_width, s.image_height
            args = [
                vec(m),
                *extra,
                wp.from_torch(s.viewmatrix.flatten()),
                wp.from_torch(s.projmatrix.flatten()),
            ]
            if mode != "none":
                args += [s.tanfovx, s.tanfovy, w, h, (w + 15) // 16, (h + 15) // 16]

            def buffers():
                return (
                    m.new_zeros(len(m), dtype=torch.int32),
                    torch.zeros_like(m),
                    m.new_zeros(len(m)),
                )

            rm, rn, rz = buffers()
            fm, fn, fz = buffers()
            with warp_context(m.device):
                wp.launch(
                    kernel,
                    dim=len(m),
                    inputs=[*args, wp.from_torch(rm), vec(rn), wp.from_torch(rz)],
                    device=str(m.device),
                )
            with execution_context(m.device):
                launch(
                    f.project_candidates,
                    m,
                    cov,
                    scales,
                    1.2,
                    s.viewmatrix,
                    s.projmatrix,
                    w,
                    h,
                    s.tanfovx,
                    s.tanfovy,
                    mode,
                    fm,
                    fn,
                    fz,
                )
            for a, b in ((fm, rm), (fn, rn), (fz, rz)):
                torch.testing.assert_close(a, b)

    def test_masked_preprocess_uses_supplied_projection(self):
        from gswarp._internal.backends.forge import standard
        from gswarp._internal.methods.contracts import RasterPipelineInputs

        for precomputed in (False, True):
            d, s = scene(count=16, cov=precomputed), settings()
            m = d["means3D"]
            args = RasterPipelineInputs(
                s.bg,
                m,
                d["colors_precomp"],
                d["opacities"],
                d["scales"],
                d["rotations"],
                s.scale_modifier,
                d["cov3Ds_precomp"],
                s.viewmatrix,
                s.projmatrix,
                s.tanfovx,
                s.tanfovy,
                s.image_height,
                s.image_width,
                d["sh"],
                s.sh_degree,
                s.campos,
                False,
            )
            mask = (m[:, 2] > 0.2).int()
            mask[::2] = 0
            ndc, depths = torch.zeros_like(m), torch.full_like(m[:, 2], 9.25)
            with standard.bind_target(standard.resolve_target(m.device)):
                result = standard.preprocess_stage(args, candidates=(mask, ndc, depths))
            active = mask.bool()
            torch.testing.assert_close(result.radii > 0, active)
            torch.testing.assert_close(
                result.proj_2d[active], m.new_tensor([24.0, 17.0]).expand(int(mask.sum()), 2)
            )
            torch.testing.assert_close(result.depth, depths * mask)

            if precomputed:
                kernel = warp._cov2d_preprocess_masked_pack_warp_kernel
                shape_inputs = [wp.from_torch(d["cov3Ds_precomp"].detach().reshape(-1))]
            else:
                kernel = warp._cov2d_preprocess_masked_pack_scale_rotation_warp_kernel
                shape_inputs = [
                    wp.from_torch(d["scales"], dtype=wp.vec3),
                    wp.from_torch(d["rotations"], dtype=wp.vec4),
                    s.scale_modifier,
                ]
            w, h, n = s.image_width, s.image_height, len(m)
            output = [
                torch.empty_like(x)
                for x in (
                    result.depth,
                    result.radii,
                    result.proj_2d,
                    result.conic_2d,
                    result.conic_2d_inv,
                    result.proj_2d,
                    result.counts,
                )
            ]
            output.append(m.new_empty((n, 4)))
            types = (wp.float32, wp.int32, wp.vec2, wp.vec3, wp.vec3, wp.vec2, wp.int32, wp.vec4)
            with warp_context(m.device):
                wp.launch(
                    kernel,
                    dim=n,
                    inputs=[
                        wp.from_torch(mask),
                        wp.from_torch(m, dtype=wp.vec3),
                        *shape_inputs,
                        wp.from_torch(s.viewmatrix.reshape(-1)),
                        wp.from_torch(ndc, dtype=wp.vec3),
                        wp.from_torch(depths),
                        wp.from_torch(d["opacities"].detach().reshape(-1)),
                        s.tanfovx,
                        s.tanfovy,
                        w / (2 * s.tanfovx),
                        h / (2 * s.tanfovy),
                        w,
                        h,
                        (w + 15) // 16,
                        (h + 15) // 16,
                        result.coverage_mode,
                        *(wp.from_torch(x, dtype=t) for x, t in zip(output, types, strict=True)),
                    ],
                    device=str(m.device),
                )
            for actual, ref in zip(
                (
                    result.depth,
                    result.radii,
                    result.proj_2d,
                    result.conic_2d,
                    result.conic_2d_inv,
                    result.proj_2d,
                    result.counts,
                ),
                output[:7],
                strict=True,
            ):
                torch.testing.assert_close(actual, ref, atol=3e-6, rtol=2e-5)
