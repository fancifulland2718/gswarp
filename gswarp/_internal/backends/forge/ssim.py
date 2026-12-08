"""Separable 11-tap SSIM and its first-image adjoint."""

import torch

from .runtime import bind_target, launch, resolve_target, ti

weights = (
    0.001028380123898387,
    0.0075987582094967365,
    0.036000773310661316,
    0.10936068743467331,
    0.21300552785396576,
    0.26601171493530273,
)
image = ti.types.ndarray(ti.f32, ndim=3)
partials = ti.types.ndarray(ti.math.vec3, ndim=3)


@ti.func
def gaussian_weight(k: ti.template()):
    return ti.static(weights[5 - abs(k)])


# A 32 x 8 output tile needs 18 horizontally filtered rows. Keep
# those rows in block-local memory until the vertical convolution finishes.
_TILE_W, _TILE_H = 32, 8
_THREADS = _TILE_W * _TILE_H


@ti.func
def _tile_origin(t, height, width):
    nx, ny = (width + _TILE_W - 1) // _TILE_W, (height + _TILE_H - 1) // _TILE_H
    tile = t // _THREADS
    return tile // (nx * ny), (tile // nx % ny) * _TILE_H, (tile % nx) * _TILE_W


@ti.func
def _horizontal(x: ti.template(), y: ti.template(), p, row, col):
    total = ti.math.vec4(0)
    if 0 <= row < x.shape[1]:
        for k in ti.static(range(-5, 6)):
            if 0 <= col + k < x.shape[2]:
                a, b = x[p, row, col + k], y[p, row, col + k]
                difference = a - b
                total += gaussian_weight(k) * ti.math.vec4(a, b, a * a + b * b, difference * difference)
    return total


@ti.kernel
def _vertical(xi: image, yi: image, crop: ti.i32, out: image, grad: partials, train: ti.template()):
    height, width = out.shape[1], out.shape[2]
    tiles = ((height + 7) // 8) * ((width + 31) // 32) * out.shape[0]
    ti.loop_config(block_dim=_THREADS)
    for t in range(tiles * _THREADS):
        shared = ti.simt.block.SharedArray((4, _TILE_H + 10, _TILE_W), ti.f32)
        p, row, col = _tile_origin(t, height, width)
        r, c = t // _TILE_W % _TILE_H, t % _TILE_W
        for j in ti.static(range(3)):
            i = r + j * _TILE_H
            if i < _TILE_H + 10:
                row_sum = _horizontal(xi, yi, p, row + i + crop - 5, col + c + crop)
                for axis in ti.static(range(4)):
                    shared[axis, i, c] = row_sum[axis]
        ti.simt.block.sync()
        h, w = row + r, col + c
        if h < height and w < width:
            total = ti.math.vec4(0)
            for k in ti.static(range(-5, 6)):
                for axis in ti.static(range(4)):
                    total[axis] += gaussian_weight(k) * shared[axis, r + k + 5, c]
            x, y, s, difference_square = total
            a = x * x + y * y + 0.0001
            b = s - x * x - y * y + 0.0009
            difference = x - y
            inverse_a, inverse_b = 1 / a, 1 / b
            # SSIM = (1 - (mu_x-mu_y)^2/A) * (1 - Var(x-y)/B).
            # Accumulating squared differences avoids subtracting two nearly
            # equal covariance moments. Identical inputs give exactly one,
            # without higher precision or another intermediate buffer.
            luminance_error = difference * difference * inverse_a
            contrast_error = (difference_square - difference * difference) * inverse_b
            luminance, contrast = 1 - luminance_error, 1 - contrast_error
            value = luminance * contrast
            out[p, h, w] = value
            if ti.static(train):
                # Partials with respect to E[x], E[x^2+y^2], E[(x-y)^2].
                grad[p, h, w] = ti.math.vec3(
                    2 * (contrast * inverse_a * (x * luminance_error - difference)
                         + luminance * inverse_b * (difference - x * contrast_error)),
                    luminance * contrast_error * inverse_b, -luminance * inverse_b
                )
        ti.simt.block.sync()


@ti.func
def _adjoint_x(grad: ti.template(), p, row, col):
    total = ti.math.vec3(0)
    if 0 <= row < grad.shape[1]:
        for k in ti.static(range(-5, 6)):
            if 0 <= col + k < grad.shape[2]:
                total += gaussian_weight(k) * grad[p, row, col + k]
    return total


@ti.kernel
def _adjoint_y(
    grad: partials,
    x: image,
    y: image,
    crop: ti.i32,
    scale: ti.types.ndarray(ti.f32, ndim=1),
    inverse_count: ti.f32,
    out: image,
):
    height, width = out.shape[1], out.shape[2]
    tiles = ((height + 7) // 8) * ((width + 31) // 32) * out.shape[0]
    ti.loop_config(block_dim=_THREADS)
    for t in range(tiles * _THREADS):
        shared = ti.simt.block.SharedArray((3, _TILE_H + 10, _TILE_W), ti.f32)
        p, row, col = _tile_origin(t, height, width)
        r, c = t // _TILE_W % _TILE_H, t % _TILE_W
        for j in ti.static(range(3)):
            i = r + j * _TILE_H
            if i < _TILE_H + 10:
                row_sum = _adjoint_x(grad, p, row + i - crop - 5, col + c - crop)
                for axis in ti.static(range(3)):
                    shared[axis, i, c] = row_sum[axis]
        ti.simt.block.sync()
        h, w = row + r, col + c
        if h < height and w < width:
            total = ti.math.vec3(0)
            for k in ti.static(range(-5, 6)):
                for axis in ti.static(range(3)):
                    total[axis] += gaussian_weight(k) * shared[axis, r + k + 5, c]
            out[p, h, w] = (scale[0] * inverse_count) * (
                total.x + 2 * x[p, h, w] * total.y
                + 2 * (x[p, h, w] - y[p, h, w]) * total.z
            )
        ti.simt.block.sync()


def fused_ssim(img1, img2, padding, train):
    target = resolve_target(img1.device)
    if target.device == img1.device:
        return ForgeSSIM.apply(img1, img2, padding, train, target)
    result = ForgeSSIM.apply(img1.to(target.device), img2.to(target.device), padding, train, target)
    return result.to(img1.device)


class ForgeSSIM(torch.autograd.Function):
    @staticmethod
    def forward(ctx, img1, img2, padding, train, target):
        ctx.target = target
        with bind_target(target):
            ctx.shape = img1.shape
            b, c, h, w = img1.shape
            crop = 5 if padding == "valid" else 0
            ctx.crop = crop
            ctx.train = train
            x, y = (t.reshape(b * c, h, w).contiguous() for t in (img1, img2))
            shape = (b * c, h - 2 * crop, w - 2 * crop)
            grad = x.new_empty((*shape, 3) if train else (1, 1, 1, 3))
            outputs = ("out", "grad") if train else ("out",)
            if target.arch == "vulkan" and x.is_cuda and all(shape):
                from .shared_storage import available_pool

                pool = available_pool(ti.lang.impl.runtime_generation(), x.device)
                with pool.temporary_f32(shape) as scores:
                    launch(_vertical, x, y, crop, scores.ndarray, grad, train, outputs=outputs)
                    with scores.torch_access() as values:
                        mean = values.mean()
            else:
                out = x.new_empty(shape)
                if out.numel():
                    launch(_vertical, x, y, crop, out, grad, train, outputs=outputs)
                mean = out.mean()
            if train:
                ctx.save_for_backward(x, y, grad)
            return mean

    @staticmethod
    def backward(ctx, upstream):
        if not ctx.train:
            return None, None, None, None, None
        x, y, grad = ctx.saved_tensors
        with bind_target(ctx.target):
            out = torch.empty_like(x)
            if out.numel():
                launch(
                    _adjoint_y,
                    grad,
                    x,
                    y,
                    ctx.crop,
                    upstream.reshape(1),
                    1.0 / (grad.numel() // 3),
                    out, outputs=("out",),
                )
            return out.reshape(ctx.shape), None, None, None, None
