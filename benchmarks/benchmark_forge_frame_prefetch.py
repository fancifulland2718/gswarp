"""Compare per-frame Vulkan input prefetch on a fixed trained model and four cameras."""
import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
from time import perf_counter


ATTRIBUTES = dict(xyz='_xyz', f_dc='_features_dc', f_rest='_features_rest',
                  opacity='_opacity', scaling='_scaling', rotation='_rotation')
ATOL, RTOL = 2e-5, 3e-5


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--dsl', choices=('forge', 'warp'), required=True)
    parser.add_argument('--arch', choices=('cuda', 'vulkan'), required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--reverse', action='store_true')
    parser.add_argument('--compare', choices=('prefetch',), default='prefetch')
    parser.add_argument('--trainer', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=20)
    parser.add_argument('--warmup-per-view', type=int, default=2)
    parser.add_argument('--save-arrays', action=argparse.BooleanOptionalAction, default=False)
    args = parser.parse_args()
    if args.dsl == 'warp' and args.arch != 'cuda':
        parser.error('Warp diagnostic requires CUDA')
    if not 4 <= args.steps <= 200 or args.steps % 4 or args.warmup_per_view < 1:
        parser.error('steps must be a multiple of four in [4, 200] and warmup-per-view must be positive')
    if args.output.exists():
        parser.error('use a new output path')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.with_name(args.output.stem + '-worker-pid.txt').write_text(str(os.getpid()))
    os.environ.update(GSWARP_DSL=args.dsl, GSWARP_ARCH=args.arch)
    repository = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(repository))
    sys.path.insert(0, str(args.trainer.resolve()))
    import numpy as np
    import torch
    import train
    import gswarp
    from gswarp.fused_ssim import fused_ssim

    torch.set_num_threads(4)
    run = json.loads((args.model / 'standard_metrics.json').read_text())
    configuration = argparse.ArgumentParser()
    mp, op, pp = train.ModelParams(configuration), train.OptimizationParams(configuration), train.PipelineParams(configuration)
    parsed = configuration.parse_args(run['args'])
    parsed.model_path = str(args.model.resolve())
    if parsed.white_background:
        from PIL import Image
        from utils import camera_utils
        original_camera = camera_utils.Camera

        def white_camera(*a, image, **kw):
            if image.mode == 'RGBA':
                image = Image.alpha_composite(Image.new('RGBA', image.size, 'white'), image).convert('RGB')
            return original_camera(*a, image=image, **kw)

        camera_utils.Camera = white_camera
    train.safe_state(True)
    model = train.GaussianModel(parsed.sh_degree)
    with torch.no_grad():
        scene = train.Scene(mp.extract(parsed), model, load_iteration=30000, shuffle=False)
    pipeline = pp.extract(parsed)
    use_trained_exp = mp.extract(parsed).train_test_exp
    optimizer = torch.optim.Adam([dict(params=[getattr(model, attribute)], name=name)
                                  for name, attribute in ATTRIBUTES.items()], lr=0.0)
    manager = None
    if args.dsl == 'forge' and args.arch == 'vulkan':
        from gswarp.forge import VulkanSHStorage
        manager = VulkanSHStorage(optimizer, share_rest_gradient=True)
        for name, parameter in manager.parameters.items():
            setattr(model, ATTRIBUTES[name], parameter)
    leaves = {name: getattr(model, attribute) for name, attribute in ATTRIBUTES.items()}
    cameras = scene.getTrainCameras()
    if len(cameras) < 4:
        raise ValueError('need four distinct train cameras')
    indices = [i * len(cameras) // 4 for i in range(4)]
    cameras = [cameras[i] for i in indices]
    targets = [camera.original_image.cuda().contiguous() for camera in cameras]
    masks = [camera.alpha_mask.cuda() if camera.alpha_mask is not None else None for camera in cameras]
    background = torch.ones(3, device='cuda') if parsed.white_background else torch.zeros(3, device='cuda')
    weight = op.extract(parsed).lambda_dssim
    ti = None
    if args.dsl == 'forge':
        import taichi_forge as ti

    def fence():
        if ti is not None and ti.lang.impl.get_runtime().prog is not None:
            ti.sync()
        torch.cuda.synchronize()

    @contextmanager
    def route(name):
        key = 'GSWARP_FORGE_PREFETCH_STATIC'
        previous = os.environ.get(key)
        os.environ[key] = '0' if name == 'baseline' else '1'
        try:
            yield
        finally:
            if previous is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = previous

    def clear():
        optimizer.zero_grad(set_to_none=True)

    def step(index, capture=False):
        clear()
        if manager is not None:
            manager.collect()
        package = train.render(cameras[index], model, pipeline, background,
                               separate_sh=True, compute_depth=False,
                               use_trained_exp=use_trained_exp)
        image = package['render']
        if masks[index] is not None:
            image = image * masks[index]
        l1 = (image - targets[index]).abs().mean()
        ssim = fused_ssim(image.unsqueeze(0), targets[index].unsqueeze(0))
        loss = (1.0 - weight) * l1 + weight * (1.0 - ssim)
        loss.backward()
        if not capture:
            return None
        fence()
        values = dict(rgb=image.detach().cpu().numpy().copy(), loss=loss.detach().cpu().numpy().copy())
        for name, parameter in leaves.items():
            if parameter.grad is None:
                raise RuntimeError('missing parameter gradient: ' + name)
            values[name] = parameter.grad.detach().cpu().numpy().copy()
        return values

    def errors(actual, expected):
        result = {}
        for name in expected:
            x, y = actual[name].astype(np.float64), expected[name].astype(np.float64)
            difference = np.abs(x - y)
            tolerance = ATOL + RTOL * np.abs(y)
            finite = np.isfinite(x) & np.isfinite(y)
            failures = (~finite) | (difference > tolerance)
            result[name] = dict(shape=list(x.shape), max_abs=float(difference.max()),
                                relative_l1=float(difference.sum() / max(np.abs(y).sum(), 1e-30)),
                                max_tolerance_ratio=float((difference / tolerance).max()),
                                failed_elements=int(failures.sum()),
                                nonfinite_elements=int((~finite).sum()), passed=not bool(failures.any()))
        return result

    def selection():
        if ti is None:
            return None
        from gswarp._internal.backends.forge import tiles
        return tiles.last_raster_selection()

    model_path = args.model / 'point_cloud/iteration_30000/point_cloud.ply'
    result = dict(treatment='baseline uses prefetch=0; prefetch uses prefetch=1; both keep the same automatic raster route', compare=args.compare, scope='Frozen final PLY; RGB L1+DSSIM forward/backward including six raw model parameter gradients. No Adam, densification, exposure update, evaluation or logging in timed steps.',
                  dsl=args.dsl, arch=args.arch, model=str(args.model.resolve()),
                  ply_sha256=hashlib.sha256(model_path.read_bytes()).hexdigest(),
                  points=len(model.get_xyz), sh_degree=model.active_sh_degree,
                  lambda_dssim=weight, steps_per_block=args.steps, reverse=args.reverse,
                  camera_indices=indices, cameras=[dict(name=c.image_name, width=c.image_width, height=c.image_height) for c in cameras],
                  device=dict(name=torch.cuda.get_device_name(0), uuid=str(torch.cuda.get_device_properties(0).uuid)),
                  atol=ATOL, rtol=RTOL, diagnostics={}, blocks=[],
                  gswarp_source=str(Path(gswarp.__file__).resolve()),
                  gswarp_head=subprocess.check_output(['git', '-C', str(repository), 'rev-parse', 'HEAD'], text=True).strip(),
                  script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    routes = ['baseline', 'prefetch'] if args.dsl == 'forge' else ['baseline']
    saved_arrays = {}
    try:
        for name in reversed(routes) if args.reverse else routes:
            with route(name):
                for _ in range(args.warmup_per_view):
                    for index in range(4):
                        step(index)
                fence()
        for index in range(4):
            with route('baseline'):
                reference = step(index, True)
                repeated = step(index, True)
                entry = dict(baseline_repeat=errors(repeated, reference), baseline_selection=selection())
            del repeated
            if args.dsl == 'forge':
                with route('prefetch'):
                    candidate = step(index, True)
                    entry.update(prefetch=errors(candidate, reference), candidate_selection=selection())
                del candidate
            if args.save_arrays:
                saved_arrays.update({f'camera_{index}_{key}': value for key, value in reference.items()})
            result['diagnostics'][cameras[index].image_name] = entry
            del reference
            clear()
        order = ['baseline', 'prefetch', 'prefetch', 'baseline'] if args.dsl == 'forge' else ['baseline'] * 4
        if args.reverse and args.dsl == 'forge':
            order = ['prefetch', 'baseline', 'baseline', 'prefetch']
        for name in order:
            with route(name):
                clear()
                fence()
                torch.cuda.reset_peak_memory_stats()
                started = perf_counter()
                for iteration in range(args.steps):
                    step(iteration % 4)
                fence()
                elapsed = perf_counter() - started
                result['blocks'].append(dict(route=name, steps=args.steps, completed_wall_ms=elapsed * 1000,
                                             started_at_s=started, finished_at_s=started + elapsed, mean_ms=elapsed * 1000 / args.steps, last_selection=selection(),
                                             torch_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                                             torch_peak_reserved_bytes=torch.cuda.max_memory_reserved()))
            args.output.write_text(json.dumps(result, indent=2) + '\n')
        result['timing_mean_ms'] = {name: statistics.mean(b['mean_ms'] for b in result['blocks'] if b['route'] == name) for name in routes}
        result['all_comparisons_passed'] = all(v['passed'] for row in result['diagnostics'].values()
                                                for key, compare in row.items() if key in ('baseline_repeat', 'prefetch')
                                                for v in compare.values())
        if ti is not None:
            core = ti._lib.core
            native = Path(core.__file__)
            result['forge'] = dict(python=str(Path(ti.__file__).resolve()), native=str(native),
                                   native_sha256=hashlib.sha256(native.read_bytes()).hexdigest())
            if args.arch == 'vulkan':
                identity = json.loads(ti.lang.impl.get_runtime().prog._vulkan_runtime_diagnostics()['device_json'])
                result['forge']['vulkan'] = identity
                if identity['device_uuid'].replace('-', '').lower() != result['device']['uuid'].replace('-', '').lower():
                    raise RuntimeError('Vulkan and Torch physical device UUID differ')
        if saved_arrays:
            path = args.output.with_suffix('.npz')
            np.savez(path, **saved_arrays)
            result['baseline_arrays'] = str(path.resolve())
        args.output.write_text(json.dumps(result, indent=2) + '\n')
        print('completed', args.output, result['timing_mean_ms'], 'comparisons', result['all_comparisons_passed'], flush=True)
    finally:
        clear()
        fence()
        if manager is not None:
            manager.close()


if __name__ == '__main__':
    main()
