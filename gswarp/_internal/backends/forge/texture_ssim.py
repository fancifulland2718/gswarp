"""Valid-window RGB SSIM for evaluating CUDA images with Vulkan linear samplers."""

from contextlib import ExitStack

import torch

from .runtime import _lock, ti
from .ssim import weights


rgb = ti.types.ndarray(ti.f32, ndim=3)
rw = ti.types.rw_texture(2, fmt=ti.Format.rgba32f)
window = tuple(weights[5 - abs(i)] for i in range(-5, 6))
# An adjacent pair with positive weights is one weighted linear lookup.
taps = tuple((i + window[i + 1] / (window[i] + window[i + 1]), window[i] + window[i + 1])
             for i in range(0, 10, 2)) + ((10.0, window[10]),)


@ti.kernel
def _moments(x: rgb, y: rgb, image: rw):
    for c, row, col in x:
        a, b = x[c, row, col], y[c, row, col]
        image.store(ti.math.ivec2(col, c*x.shape[1]+row), ti.math.vec4(a, b, a*a+b*b, a*b))


@ti.func
def _sum(image: ti.template(), origin, direction, inv_size):
    total = ti.math.vec4(0)
    for i in ti.static(range(6)):
        offset, weight = ti.static(taps[i])
        total += weight * image.sample_lod((origin + offset*direction) * inv_size, 0.)
    return total


@ti.kernel
def _horizontal(src: ti.types.texture(2), dst: rw, w: ti.i32, h: ti.i32):
    for row, col in ti.ndrange(3*h, w-10):
        values = _sum(src, ti.math.vec2(col+.5, row+.5), ti.math.vec2(1, 0), ti.math.vec2(1./w, 1./(3*h)))
        dst.store(ti.math.ivec2(col, row), values)


@ti.kernel
def _scores(src: ti.types.texture(2), out: rgb, w: ti.i32, h: ti.i32):
    for c, row, col in out:
        m = _sum(src, ti.math.vec2(col+.5, c*h+row+.5), ti.math.vec2(0, 1), ti.math.vec2(1./(w-10), 1./(3*h)))
        mu = m.x*m.x + m.y*m.y
        cross = m.x*m.y
        out[c, row, col] = ((2*cross+.0001) * (2*(m.w-cross)+.0009)
                            / ((mu+.0001) * (m.z-mu+.0009)))


class VulkanTextureSSIM:
    """Forward-only mean SSIM on matching [1, 3, H, W] FP32 CUDA tensors, H,W >= 11."""

    def __init__(self, height, width, device):
        self.owners = ExitStack()
        self.device = torch.device(device)
        if self.device.type != "cuda" or min(height, width) < 11:
            raise ValueError("Texture SSIM requires CUDA images at least 11 pixels on each axis")
        if self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        self.shape = (1, 3, height, width)
        self.program = ti.lang.impl.get_runtime().prog
        if self.program is None or self.program.config().arch != ti.vulkan:
            raise RuntimeError("Initialize Forge Vulkan before creating a texture SSIM workspace")
        self.closed = False
        with ExitStack() as scope:
            def shared(shape):
                return scope.enter_context(ti.interop.TorchVulkanBuffer(ti.f32, shape, device=self.device))

            self.x, self.y = (shared(self.shape[1:]) for _ in range(2))
            self.out = shared((3, height-10, width-10))
            self.textures = [ti.Texture(ti.Format.rgba32f, (w, 3*height)) for w in (width, width-10)]
            builder = ti.graph.GraphBuilder()
            arg, kind = ti.graph.Arg, ti.graph.ArgKind
            w, h = (arg(kind.SCALAR, name, ti.i32) for name in ("width", "height"))
            source, intermediate = (arg(kind.TEXTURE, name, ndim=2) for name in ("source", "intermediate"))
            writes = [arg(kind.RWTEXTURE, name, fmt=ti.Format.rgba32f, ndim=2) for name in ("write_src","write_tmp")]
            x, y, out = (arg(kind.NDARRAY, name, ti.f32, ndim=3) for name in ("x", "y", "out"))
            builder.dispatch(_moments, x, y, writes[0])
            builder.dispatch(_horizontal, source, writes[1], w, h)
            builder.dispatch(_scores, intermediate, out, w, h)
            self.graph = builder.compile()
            scope.callback(self.graph.close)
            src, tmp = self.textures
            self.bindings = self.graph.bind(dict(width=width, height=height, source=src, write_src=src,
                                                 intermediate=tmp, write_tmp=tmp, x=self.x.ndarray,
                                                 y=self.y.ndarray, out=self.out.ndarray))
            self.owners = scope.pop_all()

    def __call__(self, x, y):
        if any(t.shape != self.shape or t.device != self.device or t.dtype != torch.float32 for t in (x, y)):
            raise ValueError("SSIM images must match the CUDA workspace device, shape and FP32 dtype")
        if torch.is_grad_enabled() and (x.requires_grad or y.requires_grad):
            raise ValueError("Texture SSIM is an evaluation metric; use torch.no_grad()")
        with _lock, torch.cuda.device(self.device):
            if self.closed or ti.lang.impl.get_runtime().prog is not self.program:
                raise RuntimeError("SSIM workspace is closed or its program has been reset")
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("Texture SSIM requires an eager CUDA stream")
            stream = torch.cuda.current_stream()
            with ti.interop.torch_access((self.x, self.y), stream) as (a, b):
                for dst, image in ((a, x), (b, y)):
                    image.record_stream(stream)
                    dst.copy_(image[0])
            self.graph.run(self.bindings)
            with self.out.torch_access(stream) as values:
                return values.mean().reshape(1)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        with _lock:
            if not self.closed and ti.lang.impl.get_runtime().prog is self.program:
                ti.sync()
            self.closed = True
            self.owners.close()
            self.bindings = self.textures = None
