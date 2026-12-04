"""Forward-only hardware splatting for evaluating standard fixed-topology RGB models."""

from contextlib import ExitStack
import math
from pathlib import Path

import numpy as np
import torch

from . import geometry as geo
from .runtime import _lock, launch, ti


u32s = ti.types.ndarray(ti.u32, ndim=1)


@ti.kernel
def _prepare(xy: geo.pairs, inverse: geo.points, covariance: geo.points, depth: geo.scalars,
             rect: ti.types.ndarray(ti.math.ivec4, ndim=1), colors: geo.points, opacity: geo.scalars,
             records: geo.quats, keys: u32s, ids: u32s, w: ti.i32, h: ti.i32):
    for i in depth:
        bounds = rect[i]
        keys[i] = ti.u32(0xffffffff)
        ids[i] = ti.u32(i)
        if bounds.z > bounds.x and bounds.w > bounds.y:
            keys[i] = ti.bit_cast(depth[i], ti.u32)
            a, b, c = covariance[i]
            mid = (a + c) * 0.5
            major = mid + ti.sqrt(0.25 * (a - c) * (a - c) + b * b)
            minor = ti.max(0.0, (a * c - b * b) / major)
            level = 2 * ti.log(255 * opacity[i])
            angle = 0.5 * ti.atan2(2 * b, a - c)
            direction = geo.vec2(ti.cos(angle), ti.sin(angle))
            # Enlarge the projected ellipse to cover rasterization edge rounding.
            u = direction * (ti.sqrt(level * major) + 1)
            v = geo.vec2(-direction.y, direction.x) * (ti.sqrt(level * minor) + 1)
            k = 5 * i
            records[k] = geo.vec4(xy[i].x, xy[i].y, 2.0 / w, 2.0 / h)
            records[k + 1] = geo.vec4(u.x, u.y, v.x, v.y)
            records[k + 2] = geo.vec4(inverse[i], opacity[i])
            records[k + 3] = geo.vec4(colors[i], 0.0)
            records[k + 4] = ti.cast(bounds, ti.f32)


@ti.kernel
def _draw_command(keys: u32s, command: u32s, vertices: ti.i32):
    lo, hi = 0, keys.shape[0]
    while lo < hi:
        mid = lo + (hi - lo) // 2
        if keys[mid] == ti.u32(0xffffffff):
            hi = mid
        else:
            lo = mid + 1
    command[0], command[1] = ti.cast(vertices, ti.u32), ti.cast(lo, ti.u32)
    command[2], command[3] = ti.u32(0), ti.u32(0)


@ti.kernel
def _resolve(image: ti.types.texture(2), bg: geo.scalars, out: ti.types.ndarray(ti.f32, ndim=3)):
    for y, x in ti.ndrange(out.shape[1], out.shape[2]):
        pixel = image.fetch(ti.math.ivec2(x, y), 0)
        for c in ti.static(range(3)):
            out[c, y, x] = pixel[c] + pixel.w * bg[c]


class _GraphicsView:
    def __init__(self, owners, sides, n, h, w, device):
        def shared(dtype, shape):
            return owners.enter_context(ti.interop.TorchVulkanBuffer(dtype, shape, device=device))

        self.inputs = [shared(dtype, n) for dtype in (geo.vec3, geo.vec3, ti.f32, geo.vec3, geo.vec4)]
        self.camera = [shared(ti.f32, shape) for shape in ((4, 4), (4, 4), 3)]
        self.image = shared(ti.f32, (3, h, w))
        self.xy, self.inv, self.foot = [ti.ndarray(t, n) for t in (geo.vec2, geo.vec3, geo.vec3)]
        self.cov = ti.ndarray(geo.vec6, n)
        self.depth, self.radii = ti.ndarray(ti.f32, n), ti.ndarray(ti.i32, n)
        self.rect = ti.ndarray(ti.math.ivec4, n)
        self.records = ti.ndarray(geo.vec4, 5 * n)
        self.keys, self.ids = ti.ndarray(ti.u32, n), ti.ndarray(ti.u32, n)
        self.sort = owners.enter_context(ti.algorithms.PreparedSortPlan(self.keys, self.ids))
        self.texture = ti.Texture(ti.Format.rgba32f, (w, h))
        angles = (2 * np.arange(sides) + 1) * np.pi / sides
        polygon = np.column_stack((np.cos(angles), np.sin(angles))) / np.cos(np.pi / sides)
        triangles = np.concatenate([polygon[[0, i, i + 1]] for i in range(1, sides - 1)])
        self.vertices = ti.ndarray(geo.vec2, len(triangles))
        self.vertices.from_numpy(triangles.astype(np.float32))
        self.command = ti.ndarray(ti.u32, 4)

        gfx = ti.hardware.graphics
        shaders = Path(__file__).with_name("shaders")
        blend = gfx.ColorTarget(True, src_color_factor="dst_alpha", dst_color_factor="one",
                                src_alpha_factor="zero", dst_alpha_factor="one_minus_src_alpha")
        pipeline = owners.enter_context(gfx.VulkanGraphicsPipeline(
            (shaders / "splat.vert.spv").read_bytes(), (shaders / "splat.frag.spv").read_bytes(),
            topology="triangles", vertex_bindings=(gfx.VertexBinding(0, 8),),
            vertex_attributes=(gfx.VertexAttribute(0, 0, ti.Format.rg32f, 0),),
            shader_buffer_bindings=tuple(gfx.ShaderBufferBinding(0, i, "storage", "read") for i in range(2)),
            color_targets=(blend,), name="Oriented Gaussian RGB splats"))
        draw = pipeline.pass_draw(gfx.IndirectDraw(1, len(triangles), instance_record_limit=n),
                                  vertex_buffers={0: "vertices"}, indirect_buffer="command",
                                  shader_buffers={(0, 0): "records", (0, 1): "ids"})
        recording = pipeline.record_pass((draw,), colors=(gfx.ColorAttachment("image", clear_value=(0, 0, 0, 1)),))
        builder = ti.graph.GraphBuilder()
        builder.append_native(recording, admission="auto")
        arg, kind = ti.graph.Arg, ti.graph.ArgKind
        builder.dispatch(_resolve, arg(kind.TEXTURE, "image", ndim=2),
                         arg(kind.NDARRAY, "bg", ti.f32, ndim=1), arg(kind.NDARRAY, "out", ti.f32, ndim=3))
        self.graph = builder.compile()
        owners.callback(self.graph.close)
        self.bindings = self.graph.bind(dict(vertices=self.vertices, command=self.command, records=self.records,
                                             ids=self.ids, image=self.texture, bg=self.camera[2].ndarray,
                                             out=self.image.ndarray))

    def run(self, camera, params):
        stream = torch.cuda.current_stream(params[0].device)
        src = (*params[:2], params[2].reshape(-1), *params[3:], camera.viewmatrix, camera.projmatrix, camera.bg)
        with ti.interop.torch_access((*self.inputs, *self.camera), stream) as aliases:
            for dest, source in zip(aliases, src, strict=True):
                source.record_stream(stream)
                dest.copy_(source)
        xyz, rgb, opacity, scales, rotations = (b.ndarray for b in self.inputs)
        view, proj, _ = (b.ndarray for b in self.camera)
        w, h = camera.image_width, camera.image_height
        # Candidate arrays and counts are unused in this projection specialization.
        launch(geo.project, xyz, self.cov, scales, rotations, camera.scale_modifier, True, False, False,
               self.radii, xyz, self.depth, opacity, view, proj, w, h, camera.tanfovx, camera.tanfovy, 0, 0.,
               self.xy, self.inv, self.foot, self.depth, self.radii, self.rect, self.radii)
        launch(_prepare, self.xy, self.inv, self.foot, self.depth, self.rect, rgb, opacity,
               self.records, self.keys, self.ids, w, h)
        self.sort.run()
        launch(_draw_command, self.keys, self.command, self.vertices.shape[0])
        self.graph.run(self.bindings)
        with self.image.torch_access(stream) as tensor:
            return tensor.clone()


class VulkanGraphicsRGB:
    """Evaluate activated FP32 CUDA Gaussians using ordered Vulkan RGBA32F blending.

    Accumulates the full alpha-thresholded list without per-pixel early termination.
    Each returned CUDA image owns its storage. Use within a context manager.
    """
    def __init__(self, sides=4):
        if type(sides) is not int or sides not in (4, 8):
            raise ValueError("Choose a four- or eight-sided proxy")
        self.program = ti.lang.impl.get_runtime().prog
        if self.program is None or self.program.config().arch != ti.vulkan or not ti.hardware.graphics.is_indirect_available():
            raise RuntimeError("Initialize a Vulkan graphics device with indirect drawing")
        self.sides = sides
        self.owners = ExitStack()
        self.view = self.key = None
        self.closed = False

    def render(self, cameras, means, colors, opacity, scales, rotations):
        params = (means, colors, opacity, scales, rotations)
        n, device = len(means), means.device
        if n > (2**31 - 1) // 5:
            raise OverflowError("Splat records exceed int32 indexing")
        shapes = [(n, 3), (n, 3), (n, 1) if opacity.ndim == 2 else (n,), (n, 3), (n, 4)]
        if device.type != "cuda" or any(t.device != device or t.dtype != torch.float32 or t.shape != shape
                                        for t, shape in zip(params, shapes)):
            raise ValueError("Expected activated FP32 CUDA position, RGB, opacity, scale and rotation tensors")
        result = []
        with _lock, torch.cuda.device(device):
            if self.closed or ti.lang.impl.get_runtime().prog is not self.program:
                raise RuntimeError("Vulkan graphics workspace is closed or its program has been reset")
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("Graphics interop requires an eager CUDA stream")
            for c in cameras:
                key = (n, c.image_height, c.image_width, device)
                if min(key[1:3]) < 1 or not all(math.isfinite(v) and v > 0 for v in (c.tanfovx, c.tanfovy)):
                    raise ValueError("Camera dimensions and fields of view must be positive")
                if c.antialiasing or c.prefiltered or c.binning_sort_mode not in (None, "auto", "warp_radix"):
                    raise ValueError("Graphics evaluation expects standard RGB camera settings")
                camera = (c.viewmatrix, c.projmatrix, c.bg)
                if any(t.device != device or t.dtype != torch.float32 or t.shape != s
                       for t, s in zip(camera, ((4, 4), (4, 4), (3,)))):
                    raise ValueError("Expected matching FP32 CUDA camera tensors")
                if torch.is_grad_enabled() and any(t.requires_grad for t in (*params, *camera)):
                    raise ValueError("Graphics splatting is forward-only; use torch.no_grad() for evaluation")
                if not n:
                    result.append(c.bg[:, None, None].expand(3, *key[1:3]).clone())
                    continue
                if self.key != key:
                    self._release()
                    with ExitStack() as owners:
                        self.view = _GraphicsView(owners, self.sides, *key)
                        self.owners = owners.pop_all()
                    self.key = key
                result.append(self.view.run(c, params))
        return tuple(result)

    def _release(self):
        if self.view is not None and ti.lang.impl.get_runtime().prog is self.program:
            ti.sync()
        self.owners.close()
        self.view = self.key = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        with _lock:
            self._release()
            self.closed = True
