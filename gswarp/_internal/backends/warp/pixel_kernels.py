"""Independent pixels for targets without cooperative CUDA tile launches."""

# Warp uses explicit scalar constructors for mutable loop variables.
# ruff: noqa: UP018, RUF046

import warp as wp

from .constants import BLOCK_X, BLOCK_Y
from .math_kernels import _compute_alpha, _compute_power, depth_feature, depth_feature_grad


@wp.kernel
def render_pixels(
    ranges_flat: wp.array(dtype=wp.int32),
    point_list: wp.array(dtype=wp.int32),
    points_xy_image: wp.array(dtype=wp.vec2),
    features_flat: wp.array(dtype=wp.float32),
    depths: wp.array(dtype=wp.float32),
    conic_opacity: wp.array(dtype=wp.vec4),
    background: wp.array(dtype=wp.float32),
    image_width: wp.int32,
    image_height: wp.int32,
    grid_x: wp.int32,
    num_tiles: wp.int32,
    compute_depth: wp.int32,
    write_aux: wp.int32,
    top_k: wp.int32,
    out_color_flat: wp.array(dtype=wp.float32),
    out_depth_flat: wp.array(dtype=wp.float32),
    out_alpha_flat: wp.array(dtype=wp.float32),
    n_contrib: wp.array(dtype=wp.int32),
    gs_per_pixel_flat: wp.array(dtype=wp.int32),
    weight_per_gs_pixel_flat: wp.array(dtype=wp.float32),
    x_mu_flat: wp.array(dtype=wp.float32),
):
    pixel = wp.tid()
    x, y = pixel % image_width, pixel // image_width
    tile = (y // BLOCK_Y) * grid_x + x // BLOCK_X
    start, end = ranges_flat[2 * tile], ranges_flat[2 * tile + 1]
    plane = image_width * image_height
    trans, alpha_sum, depth_sum = float(1.0), float(0.0), float(0.0)
    color = wp.vec3(0.0)
    last, accepted = int(0), int(0)
    for j in range(start, end):
        i = point_list[j]
        delta = points_xy_image[i] - wp.vec2(float(x), float(y))
        q = conic_opacity[i]
        power = _compute_power(q, delta[0], delta[1])
        if power <= 0.0:
            a = _compute_alpha(q, power)
            if a >= 1.0 / 255.0:
                next_trans = trans * (1.0 - a)
                if next_trans < 0.0001:
                    break
                weight = a * trans
                color += weight * wp.vec3(
                    features_flat[3 * i], features_flat[3 * i + 1], features_flat[3 * i + 2]
                )
                alpha_sum += weight
                if compute_depth:
                    depth_sum += weight * depth_feature(depths[i], compute_depth)
                if write_aux and accepted < top_k:
                    slot = accepted * plane + pixel
                    gs_per_pixel_flat[slot] = i
                    weight_per_gs_pixel_flat[slot] = weight
                    x_mu_flat[slot] = delta[0]
                    x_mu_flat[top_k * plane + slot] = delta[1]
                    accepted += 1
                trans, last = next_trans, j - start + 1
    for c in range(3):
        out_color_flat[c * plane + pixel] = color[c] + trans * background[c]
    out_depth_flat[pixel] = depth_sum
    out_alpha_flat[pixel] = alpha_sum
    n_contrib[pixel] = last


@wp.kernel
def backward_pixels(
    ranges_flat: wp.array(dtype=wp.int32),
    point_list: wp.array(dtype=wp.int32),
    points_xy_image: wp.array(dtype=wp.vec2),
    features_flat: wp.array(dtype=wp.float32),
    depths: wp.array(dtype=wp.float32),
    conic_opacity: wp.array(dtype=wp.vec4),
    background: wp.array(dtype=wp.float32),
    out_alpha_flat: wp.array(dtype=wp.float32),
    n_contrib: wp.array(dtype=wp.int32),
    grad_color_flat: wp.array(dtype=wp.float32),
    grad_depth_flat: wp.array(dtype=wp.float32),
    grad_alpha_flat: wp.array(dtype=wp.float32),
    image_width: wp.int32,
    image_height: wp.int32,
    grid_x: wp.int32,
    num_tiles: wp.int32,
    compute_depth: wp.int32,
    has_alpha_grad: wp.int32,
    write_footprint: wp.int32,
    write_features: wp.int32,
    grad_points_xy: wp.array(dtype=wp.vec2),
    grad_depths: wp.array(dtype=wp.float32),
    grad_conic_opacity: wp.array(dtype=wp.vec4),
    grad_feature: wp.array(dtype=wp.vec3),
):
    pixel = wp.tid()
    x, y = pixel % image_width, pixel // image_width
    tile = (y // BLOCK_Y) * grid_x + x // BLOCK_X
    start = ranges_flat[2 * tile]
    plane = image_width * image_height
    gc = wp.vec3(
        grad_color_flat[pixel], grad_color_flat[plane + pixel], grad_color_flat[2 * plane + pixel]
    )
    gz = grad_depth_flat[pixel] if compute_depth != 0 else 0.0
    ga = grad_alpha_flat[pixel] if has_alpha_grad != 0 else 0.0
    behind = wp.dot(wp.vec3(background[0], background[1], background[2]), gc)
    trans = 1.0 - out_alpha_flat[pixel]
    last = n_contrib[pixel]
    for step in range(last):
        i = point_list[start + last - step - 1]
        delta = points_xy_image[i] - wp.vec2(float(x), float(y))
        dx, dy = delta[0], delta[1]
        q = conic_opacity[i]
        power = _compute_power(q, dx, dy)
        if power <= 0.0:
            a = _compute_alpha(q, power)
            if a >= 1.0 / 255.0:
                trans /= 1.0 - a
                if write_features != 0:
                    wp.atomic_add(grad_feature, i, trans * a * gc)
                if write_footprint == 0:
                    continue
                rgb = wp.vec3(
                    features_flat[3 * i], features_flat[3 * i + 1], features_flat[3 * i + 2]
                )
                value = depth_feature(depths[i], compute_depth)
                local = wp.dot(rgb, gc) + gz * value + ga
                da = trans * (local - behind)
                behind = a * local + (1.0 - a) * behind
                g = wp.exp(power)
                dp = -0.5 * q[3] * g * da
                if compute_depth:
                    wp.atomic_add(grad_depths, i, depth_feature_grad(value, compute_depth, trans * a * gz))
                wp.atomic_add(
                    grad_conic_opacity, i, wp.vec4(dp * dx * dx, dp * dx * dy, dp * dy * dy, g * da)
                )
                wp.atomic_add(
                    grad_points_xy,
                    i,
                    dp
                    * wp.vec2(
                        float(image_width) * (q[0] * dx + q[1] * dy),
                        float(image_height) * (q[1] * dx + q[2] * dy),
                    ),
                )
