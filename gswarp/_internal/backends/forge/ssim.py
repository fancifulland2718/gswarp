"""Separable 11-tap SSIM and its first-image adjoint."""

import torch

from .runtime import execution_context, launch, ti

weights = (
    0.001028380123898387,
    0.0075987582094967365,
    0.036000773310661316,
    0.10936068743467331,
    0.21300552785396576,
    0.26601171493530273,
)
image = ti.types.ndarray(ti.f32, ndim=3)
moments = ti.types.ndarray(ti.math.vec4, ndim=3)
partials = ti.types.ndarray(ti.math.vec3, ndim=3)


@ti.func
def gaussian_weight(k: ti.template()):
    return ti.static(weights[5 - abs(k)])


@ti.kernel
def _horizontal(x: image, y: image, out: moments):
    for p, h, w in out:
        total = ti.math.vec4(0)
        for k in ti.static(range(-5, 6)):
            if 0 <= w + k < x.shape[2]:
                a, b = x[p, h, w + k], y[p, h, w + k]
                total += gaussian_weight(k) * ti.math.vec4(a, b, a * a + b * b, a * b)
        out[p, h, w] = total


@ti.kernel
def _vertical(tmp: moments, crop: ti.i32, out: image, grad: partials, train: ti.template()):
    for p, h, w in out:
        total = ti.math.vec4(0)
        for k in ti.static(range(-5, 6)):
            row = h + crop + k
            if 0 <= row < tmp.shape[1]:
                total += gaussian_weight(k) * tmp[p, row, w + crop]
        x, y, s, xy = total
        a = x * x + y * y + 0.0001
        b = s - x * x - y * y + 0.0009
        c = 2 * x * y + 0.0001
        d = 2 * (xy - x * y) + 0.0009
        inv = 1 / (a * b)
        value = c * d * inv
        out[p, h, w] = value
        if ti.static(train):
            grad[p, h, w] = ti.math.vec3(
                2 * (y * (d - c) * inv + x * value * (1 / b - 1 / a)), -value / b, 2 * c * inv
            )


@ti.kernel
def _adjoint_x(grad: partials, crop: ti.i32, out: partials):
    for p, h, w in out:
        total = ti.math.vec3(0)
        for k in ti.static(range(-5, 6)):
            src = w + k - crop
            if 0 <= src < grad.shape[2]:
                total += gaussian_weight(k) * grad[p, h, src]
        out[p, h, w] = total


@ti.kernel
def _adjoint_y(
    tmp: partials,
    x: image,
    y: image,
    crop: ti.i32,
    scale: ti.types.ndarray(ti.f32, ndim=1),
    out: image,
):
    for p, h, w in out:
        total = ti.math.vec3(0)
        for k in ti.static(range(-5, 6)):
            src = h + k - crop
            if 0 <= src < tmp.shape[1]:
                total += gaussian_weight(k) * tmp[p, src, w]
        out[p, h, w] = scale[0] * (total.x + 2 * x[p, h, w] * total.y + y[p, h, w] * total.z)


class ForgeSSIM(torch.autograd.Function):
    @staticmethod
    def forward(ctx, img1, img2, padding, train):
        with execution_context(img1.device):
            ctx.shape = img1.shape
            b, c, h, w = img1.shape
            crop = 5 if padding == "valid" else 0
            ctx.crop = crop
            ctx.train = train
            x, y = (t.reshape(b * c, h, w).contiguous() for t in (img1, img2))
            tmp = x.new_empty((*x.shape, 4))
            out = x.new_empty((b * c, h - 2 * crop, w - 2 * crop))
            grad = x.new_empty((*out.shape, 3) if train else (1, 1, 1, 3))
            if out.numel():
                launch(_horizontal, x, y, tmp)
                launch(_vertical, tmp, crop, out, grad, train)
            if train:
                ctx.save_for_backward(x, y, grad)
            return out.mean()

    @staticmethod
    def backward(ctx, upstream):
        if not ctx.train:
            return None, None, None, None
        x, y, grad = ctx.saved_tensors
        with execution_context(x.device):
            out = torch.empty_like(x)
            if out.numel():
                tmp = x.new_empty((x.shape[0], grad.shape[1], x.shape[2], 3))
                launch(_adjoint_x, grad, ctx.crop, tmp)
                scale = upstream.reshape(1) / (grad.numel() // 3)
                launch(_adjoint_y, tmp, x, y, ctx.crop, scale, out)
            return out.reshape(ctx.shape), None, None, None
