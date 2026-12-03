"""Materialize an isolated SH ablation from the measured gswarp revision."""

import argparse
import io
from pathlib import Path
import re
import subprocess
import zipfile

REV = "105564c192994faf6dffb3c4bd0229b98d04413e"


def add_mapping(b):
    source = (b / "backward_kernels.py").read_text(encoding="utf8")
    start = source.index("    @wp.kernel\n    def _backward_render_tiles_warp32_kernel")
    end = source.index("    @wp.kernel", start + 10)
    source = source[: source.index("    @wp.kernel")] + source[start:end]
    source = source.replace("_backward_render_tiles_warp32_kernel", "map4x8")
    source = source.replace(
        "        pix_x = tile_x * BLOCK_X + (local_id % BLOCK_X)\n        pix_y = tile_y * BLOCK_Y + (local_id // BLOCK_X)",
        """        group = local_id // 32
        lane = local_id % 32
        pix_x = tile_x * BLOCK_X + (group % 2) * 8 + lane % 8
        pix_y = tile_y * BLOCK_Y + (group // 2) * 4 + lane // 8""",
    )
    assert "group = local_id // 32" in source
    (b / "trial_mapping.py").write_text(source, encoding="utf8")


def prepare(repo, dest):
    dest.mkdir(parents=True, exist_ok=False)
    data = subprocess.check_output(
        [
            "git",
            "-c",
            "safe.directory=" + repo.resolve().as_posix(),
            "-C",
            str(repo),
            "archive",
            "--format=zip",
            REV,
        ]
    )
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        z.extractall(dest)
    b = dest / "gswarp/_internal/backends/warp"
    add_mapping(b)

    def read(p):
        return (b / p).read_text(encoding="utf8")

    def write(p, s):
        (b / p).write_text(s, encoding="utf8")

    # Derive each kernel from the same pinned source. Only addressing and
    # inactive-point stores change. A different function name specializes each binary.
    def kernel(file, name):
        source = read(file)
        a = source.index("    @wp.kernel\n    def " + name + "(")
        end = source.index("    @wp.kernel", a + 10)
        return source[: source.index("    @wp.kernel")] + source[a:end]

    name = "_backward_rgb_from_sh_v3_warp_kernel"
    orig = kernel("backward_kernels.py", name)
    for mode in ("direct", "cull", "both", "both_empty"):
        s = orig.replace("def " + name + "(", "def trial_" + mode + "(")
        if mode != "cull":
            s = re.sub(
                r"((?:grad_)?shs?_v3)\[(\d+) \* _P \+ tid\]",
                r"\1[tid * coeff_count + \2]",
                s,
            )
            s = (
                s.replace("grad_sh_v3[_P + tid]", "grad_sh_v3[tid * coeff_count + 1]")
                .replace("shs_v3[_P + tid]", "shs_v3[tid * coeff_count + 1]")
                .replace("grad_sh_v3[tid]", "grad_sh_v3[tid * coeff_count]")
            )
            assert not any(
                re.search(r"(grad_sh_v3|shs_v3)\[[^\]]*_P", line)
                for line in s.splitlines()
                if not line.lstrip().startswith("#")
            )
        if mode != "direct":
            s = s.replace(
                "        grad_means: wp.array",
                "        radii: wp.array(dtype=wp.int32),\n        grad_means: wp.array",
            )
            skip = "        if radii[tid] <= 0:\n            grad_means[tid] = wp.vec3(0.0)\n"
            if mode == "both_empty":
                skip += "            for k in range(coeff_count):\n                grad_sh_v3[tid * coeff_count + k] = wp.vec3(0.0)\n"
            s = s.replace(
                "        tid = wp.tid()\n",
                "        tid = wp.tid()\n" + skip + "            return\n",
            )
        write("trial_" + mode + ".py", s)

    name = "_forward_rgb_from_sh_v3_warp_kernel"
    s = kernel("preprocess_kernels.py", name).replace(
        "def " + name + "(", "def trial_forward("
    )
    s = s.replace(
        "        rgb_v3: wp.array",
        "        radii: wp.array(dtype=wp.int32),\n        rgb_v3: wp.array",
    )
    s = s.replace(
        "        sh_base = tid * coeff_count",
        """        if radii[tid] <= 0:
            rgb_v3[tid] = wp.vec3(0.0)
            clamped_flat[tid * 3] = 0
            clamped_flat[tid * 3 + 1] = 0
            clamped_flat[tid * 3 + 2] = 0
            return
        sh_base = tid * coeff_count""",
    )
    write("trial_forward.py", s)

    s = read("preprocess_ops.py")
    s = s.replace(
        "def _compute_rgb_from_sh_warp(",
        "from .trial_forward import trial_forward\n\nTRIAL_CULL = False\n\ndef _compute_rgb_from_sh_warp(",
    )
    a = s.index("def _compute_rgb_from_sh_warp(")
    z = s.index("def preprocess_gaussians(", a)
    f = s[a:z].replace("    *,", "    *,\n    radii=None,", 1)
    f = f.replace(
        "    _out = [",
        "    if TRIAL_CULL:\n        _inp.append(torch_launch_array(radii, dtype=wp.int32))\n    _out = [",
        1,
    )
    f = f.replace(
        "kernel=_forward_rgb_from_sh_v3_warp_kernel",
        "kernel=trial_forward if TRIAL_CULL else _forward_rgb_from_sh_v3_warp_kernel",
    )
    s = s[:a] + f + s[z:]
    s = s.replace(
        "                degree,\n                capture_backward_interop=",
        "                degree,\n                radii=radii,\n                capture_backward_interop=",
    )
    write("preprocess_ops.py", s)

    s = read("backward_ops.py")
    a = s.index("def _backward_rgb_from_sh_warp(")
    z = s.index("def _backward_cov3d_from_scale_rotation_warp", a)
    f = s[a:z].replace(
        "    backward_interop=None,", "    backward_interop=None,\n    radii=None,", 1
    )
    f = f.replace(
        "shs.permute(1, 0, 2).contiguous()",
        "(shs if TRIAL_DIRECT else shs.permute(1, 0, 2)).contiguous()",
    )
    needle = "        grad_sh_soa = torch.zeros((coeff_count, point_count, 3), dtype=shs.dtype, device=means3D.device)"
    assert needle in f
    f = f.replace(
        needle,
        """        shape = shs.shape if TRIAL_DIRECT else (coeff_count, point_count, 3)
        allocate = torch.empty if TRIAL_EMPTY and degree == 3 and coeff_count == 16 else torch.zeros
        grad_sh_soa = allocate(shape, dtype=shs.dtype, device=means3D.device)""",
    )
    f = f.replace(
        "        _out = [_w_grad_means, _w_grad_sh_v3]",
        "        if TRIAL_CULL:\n            _inp.append(_dynamic_array(radii, dtype=wp.int32))\n        _out = [_w_grad_means, _w_grad_sh_v3]",
    )
    f = f.replace("kernel=_backward_rgb_from_sh_v3_warp_kernel", "kernel=TRIAL_KERNEL")
    f = f.replace(
        "grad_sh = grad_sh_soa.permute(1, 0, 2).contiguous()",
        "grad_sh = grad_sh_soa if TRIAL_DIRECT else grad_sh_soa.permute(1, 0, 2).contiguous()",
    )
    s = (
        s[:a]
        + "TRIAL_DIRECT = TRIAL_CULL = TRIAL_EMPTY = False\nTRIAL_KERNEL = _backward_rgb_from_sh_v3_warp_kernel\n\n"
        + f
        + s[z:]
    )
    s = s.replace(
        "                    sh_backward_interop,\n",
        "                    sh_backward_interop,\n                    radii=_radii,\n",
    )
    write("backward_ops.py", s)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("repo", type=Path)
    p.add_argument("dest", type=Path)
    args = p.parse_args()
    prepare(args.repo, args.dest)
