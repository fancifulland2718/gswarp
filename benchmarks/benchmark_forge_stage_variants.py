"""Compare Forge stage variants on a fixed model or checkpoint and four cameras."""
import argparse
from contextlib import contextmanager
import hashlib
import inspect
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
from time import perf_counter


from benchmark_forge_frame_prefetch import ATTRIBUTES, ATOL, RTOL

OPTIONS = dict(geometry='GSWARP_FORGE_GEOMETRY_FUSED',
               graph='GSWARP_FORGE_STAGE_GRAPH')


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--dsl', choices=('forge', 'warp'), required=True)
    parser.add_argument('--arch', choices=('cuda', 'vulkan'), required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--reverse', action='store_true')
    parser.add_argument('--compare', choices=(*OPTIONS, 'screen', 'combined', 'none'), default='combined',
                        help='screen compares requested vs omitted auxiliary screen gradients; '
                             'combined changes only geometry and graph, with identical gradient demand')
    parser.add_argument('--no-screen-grad', action='store_true',
                        help='omit auxiliary screen gradients in both routes; requires trainer support; '
                             'cannot be combined with --compare screen')
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--reference-npz', type=Path)
    parser.add_argument('--trainer', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=80)
    parser.add_argument('--warmup-per-view', type=int, default=2)
    parser.add_argument('--block-warmup-steps', type=int, default=80)
    parser.add_argument('--save-arrays', action=argparse.BooleanOptionalAction, default=False)
    args = parser.parse_args()
    if args.dsl == 'warp' and args.arch != 'cuda':
        parser.error('Warp diagnostic requires CUDA')
    if args.compare == 'screen' and args.no_screen_grad:
        parser.error('--compare screen needs baseline screen gradients; omit --no-screen-grad')
    if not 4 <= args.steps <= 200 or args.steps % 4 or args.warmup_per_view < 1:
        parser.error('steps must be a multiple of four in [4, 200] and warmup-per-view must be positive')
    if args.block_warmup_steps < 4 or args.block_warmup_steps % 4:
        parser.error('block-warmup-steps must be a positive multiple of four')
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

    screen_parameter = inspect.signature(train.render).parameters.get('compute_screen_grad')
    supports_screen_request = screen_parameter is not None and screen_parameter.kind in (
        inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    if not supports_screen_request and (args.no_screen_grad or args.compare == 'screen'):
        parser.error('this trainer render() does not explicitly support compute_screen_grad; '
                     'update the trainer before requesting omitted screen gradients')
    screen_options = {requested: {'compute_screen_grad': requested} if supports_screen_request else {}
                      for requested in (False, True)}

    setup_started = perf_counter()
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
    checkpoint_iteration = None
    if args.checkpoint is not None:
        if mp.extract(parsed).train_test_exp:
            raise ValueError('the model checkpoint does not contain trained exposure state')
        # Loading a PLY skips create_from_pcd(), which normally initializes
        # exposure parameters required by restore(). Exposure is unused in
        # this frozen-model comparison, but restore still creates its optimizer.
        if not hasattr(model, '_exposure'):
            model._exposure = torch.nn.Parameter(torch.eye(3, 4, device='cuda')[None].repeat(
                len(scene.getTrainCameras()), 1, 1))
            model.exposure_mapping = {camera.image_name: i for i, camera in enumerate(scene.getTrainCameras())}
            model.pretrained_exposures = None
        checkpoint_args, checkpoint_iteration = torch.load(args.checkpoint, map_location='cuda', weights_only=False)
        model.restore(checkpoint_args, op.extract(parsed))
        # This measures a frozen photometric step, not optimizer restoration or updates.
        model.optimizer = None
        model.exposure_optimizer = None
        del checkpoint_args
        torch.cuda.empty_cache()
    pipeline = pp.extract(parsed)
    use_trained_exp = mp.extract(parsed).train_test_exp
    optimizer = torch.optim.Adam([dict(params=[getattr(model, attribute)], name=name)
                                  for name, attribute in ATTRIBUTES.items()], lr=0.0)
    storage_started = perf_counter()
    manager = None
    if args.dsl == 'forge' and args.arch == 'vulkan':
        from gswarp.forge import VulkanSHStorage
        manager = VulkanSHStorage(optimizer, share_rest_gradient=True)
        for name, parameter in manager.parameters.items():
            setattr(model, ATTRIBUTES[name], parameter)
    torch.cuda.synchronize()
    storage_prepare_ms = (perf_counter() - storage_started) * 1000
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

    def configuration_for(name):
        enabled = set(OPTIONS) if args.compare == 'combined' else {args.compare}
        return {key: str(int(name == 'candidate' and option in enabled))
                for option, key in OPTIONS.items()}

    def screen_request_for(name):
        return not args.no_screen_grad and not (args.compare == 'screen' and name == 'candidate')

    @contextmanager
    def route(name):
        values = configuration_for(name)
        previous = {key: os.environ.get(key) for key in values}
        os.environ.update(values)
        try:
            yield screen_request_for(name)
        finally:
            for key, value in previous.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value

    def clear():
        optimizer.zero_grad(set_to_none=True)

    def step(index, screen_requested, capture=False):
        clear()
        if manager is not None:
            manager.collect()
        package = train.render(cameras[index], model, pipeline, background,
                               separate_sh=True, compute_depth=False,
                               use_trained_exp=use_trained_exp, **screen_options[screen_requested])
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
        screen = package.get('viewspace_points')
        screen_grad = screen.grad if screen is not None else None
        screen_diagnostic = dict(
            requested=screen_requested, keyword_passed=supports_screen_request,
            tensor_present=screen is not None,
            requires_grad=bool(screen.requires_grad) if screen is not None else None,
            tensor_shape=list(screen.shape) if screen is not None else None,
            grad_present=screen_grad is not None,
            grad_shape=list(screen_grad.shape) if screen_grad is not None else None,
            grad_dtype=str(screen_grad.dtype) if screen_grad is not None else None,
            passed=(screen is not None and bool(screen.requires_grad) == screen_requested
                    and (screen_grad is not None) == screen_requested))
        # Screen output is intentionally absent from the numerical oracle: the
        # screen comparison changes its availability, not the six model gradients.
        return values, screen_diagnostic

    def errors(actual, expected):
        result = {}
        for name in expected:
            x, y = actual[name].astype(np.float64), expected[name].astype(np.float64)
            if x.shape != y.shape:
                result[name] = dict(shape=list(x.shape), expected_shape=list(y.shape), passed=False)
                continue
            difference = np.abs(x - y)
            tolerance = ATOL + RTOL * np.abs(y)
            finite = np.isfinite(x) & np.isfinite(y)
            failures = (~finite) | (difference > tolerance)
            result[name] = dict(shape=list(x.shape), max_abs=float(difference.max(initial=0)),
                                relative_l1=float(difference.sum() / max(np.abs(y).sum(), 1e-30)),
                                max_tolerance_ratio=float((difference / tolerance).max(initial=0)),
                                failed_elements=int(failures.sum()),
                                nonfinite_elements=int((~finite).sum()), passed=not bool(failures.any()))
        return result

    def selection():
        if ti is None:
            return None
        from gswarp._internal.backends.forge import tiles
        return dict(raster=tiles.last_raster_selection(), tuning=gswarp.get_runtime_tuning_report())

    def graph_statistics():
        if ti is not None:
            try:
                from gswarp._internal.backends.forge import stage_graph
            except ImportError:
                return None
            if hasattr(stage_graph, 'statistics'):
                return stage_graph.statistics()
        return None

    def graph_delta(before, after):
        if before is None or after is None:
            return None
        return {key: after[key] - value for key, value in before.items()
                if isinstance(value, (int, float)) and isinstance(after.get(key), (int, float))}

    model_path = args.checkpoint or args.model / 'point_cloud/iteration_30000/point_cloud.ply'
    source_paths = [Path(__file__), repository / 'benchmarks/benchmark_forge_frame_prefetch.py',
                    args.trainer / 'train.py', args.trainer / 'gaussian_renderer/__init__.py',
                    args.trainer / 'scene/gaussian_model.py']
    source_paths += sorted((repository / 'gswarp').rglob('*.py'))
    treatment = ('All stage options disabled in both routes; baseline requests auxiliary screen gradients, '
                 'candidate omits them. RGB, loss and six model-gradient requests are identical.'
                 if args.compare == 'screen' else
                 'All stage options disabled in baseline; only selected geometry/graph options enabled '
                 'in candidate. Both routes use identical screen-gradient demand.')
    result = dict(treatment=treatment,
                  compare=args.compare, scope='Frozen model; complete RGB L1+DSSIM forward/backward and six model gradients. No Adam updates, densification or logging in timing. First completed call includes compilation/preparation; prepare-only Graph time is not independently instrumented.',
                  dsl=args.dsl, arch=args.arch, model=str(args.model.resolve()),
                  checkpoint=str(args.checkpoint) if args.checkpoint else None,
                  checkpoint_iteration=checkpoint_iteration,
                  model_sha256=sha256_file(model_path),
                  points=len(model.get_xyz), sh_degree=model.active_sh_degree,
                  lambda_dssim=weight, steps_per_block=args.steps, reverse=args.reverse,
                  block_warmup_steps=args.block_warmup_steps,
                  camera_indices=indices, cameras=[dict(name=c.image_name, width=c.image_width, height=c.image_height) for c in cameras],
                  device=dict(name=torch.cuda.get_device_name(0), uuid=str(torch.cuda.get_device_properties(0).uuid)),
                  atol=ATOL, rtol=RTOL, diagnostics={}, blocks=[], preparation={},
                  storage_prepare_ms=storage_prepare_ms, setup_ms=(perf_counter() - setup_started) * 1000,
                  configurations={name: configuration_for(name) for name in ('baseline', 'candidate')},
                  screen_gradient_requests={name: screen_request_for(name) for name in ('baseline', 'candidate')},
                  trainer_supports_screen_request=supports_screen_request,
                  array_oracle_fields=['rgb', 'loss', *ATTRIBUTES],
                  screen_gradient_note='Screen gradient presence is validated separately; its values are never included in the NPZ numerical oracle.',
                  gswarp_source=str(Path(gswarp.__file__).resolve()),
                  gswarp_head=subprocess.check_output(['git', '-C', str(repository), 'rev-parse', 'HEAD'], text=True).strip(),
                  source_sha256={str(path.resolve()): sha256_file(path)
                                 for path in source_paths})
    result['tuning_note'] = ('This harness does not run recipe search. Use benchmark_forge_recipe_stage.py '
                             'for measured Forge recipe tuning and its search/preparation evidence.')
    routes = ['baseline', 'candidate'] if args.dsl == 'forge' or args.compare == 'screen' else ['baseline']
    external = np.load(args.reference_npz, allow_pickle=False) if args.reference_npz else None
    if external is not None:
        result['reference_npz'] = str(args.reference_npz.resolve())
        result['reference_npz_sha256'] = sha256_file(args.reference_npz)
    saved_arrays = {}
    try:
        for name in reversed(routes) if args.reverse else routes:
            with route(name) as screen_requested:
                fence()
                graph_before = graph_statistics()
                started = perf_counter()
                step(0, screen_requested)
                fence()
                first_ms = (perf_counter() - started) * 1000
                started = perf_counter()
                for _ in range(args.warmup_per_view):
                    for index in range(4):
                        step(index, screen_requested)
                fence()
                warmup_ms = (perf_counter() - started) * 1000
                graph_after = graph_statistics()
                result['preparation'][name] = dict(first_completed_ms=first_ms,
                    screen_gradient_requested=screen_requested,
                    warmup_completed_ms=warmup_ms,
                    warmup_steps=args.warmup_per_view * 4, selection=selection(),
                    graph_before=graph_before, graph_after=graph_after,
                    graph_delta=graph_delta(graph_before, graph_after))
        for index in range(4):
            with route('baseline') as screen_requested:
                reference, reference_screen = step(index, screen_requested, capture=True)
                repeated, repeated_screen = step(index, screen_requested, capture=True)
                entry = dict(baseline_repeat=errors(repeated, reference), baseline_selection=selection(),
                             screen_gradients=dict(baseline=reference_screen, baseline_repeat=repeated_screen))
            del repeated
            expected = None
            if external is not None:
                expected = {key: external[f'camera_{index}_{key}'] for key in reference}
                entry['external_reference'] = errors(reference, expected)
            if 'candidate' in routes:
                with route('candidate') as screen_requested:
                    candidate, candidate_screen = step(index, screen_requested, capture=True)
                    entry.update(candidate=errors(candidate, reference), candidate_selection=selection())
                    entry['screen_gradients']['candidate'] = candidate_screen
                    if expected is not None:
                        entry['candidate_external_reference'] = errors(candidate, expected)
                del candidate
            del expected
            if args.save_arrays:
                saved_arrays.update({f'camera_{index}_{key}': value for key, value in reference.items()})
            result['diagnostics'][cameras[index].image_name] = entry
            del reference
            clear()
        order = ['baseline', 'candidate', 'candidate', 'baseline'] if 'candidate' in routes else ['baseline'] * 4
        if args.reverse and 'candidate' in routes:
            order = ['candidate', 'baseline', 'baseline', 'candidate']
        for name in order:
            with route(name) as screen_requested:
                clear()
                fence()
                # Array-oracle downloads leave the GPU idle. Re-establish the
                # same sustained workload before *each* timing window, so clock
                # ramp-up is not charged only to the first ABBA/BAAB arm.
                transition_started = perf_counter()
                for iteration in range(args.block_warmup_steps):
                    step(iteration % 4, screen_requested)
                fence()
                transition_finished = perf_counter()
                graph_before = graph_statistics()
                torch.cuda.reset_peak_memory_stats()
                started = perf_counter()
                for iteration in range(args.steps):
                    step(iteration % 4, screen_requested)
                fence()
                elapsed = perf_counter() - started
                graph_after = graph_statistics()
                result['blocks'].append(dict(route=name, steps=args.steps, completed_wall_ms=elapsed * 1000,
                                             screen_gradient_requested=screen_requested,
                                             transition_warmup_steps=args.block_warmup_steps,
                                             transition_started_at_s=transition_started,
                                             transition_finished_at_s=transition_finished,
                                             transition_warmup_ms=(transition_finished - transition_started) * 1000,
                                             started_at_s=started, finished_at_s=started + elapsed, mean_ms=elapsed * 1000 / args.steps, last_selection=selection(),
                                             graph_before=graph_before, graph_after=graph_after,
                                             graph_delta=graph_delta(graph_before, graph_after),
                                             torch_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                                             torch_peak_reserved_bytes=torch.cuda.max_memory_reserved()))
            args.output.write_text(json.dumps(result, indent=2) + '\n')
        result['timing_mean_ms'] = {name: statistics.mean(b['mean_ms'] for b in result['blocks'] if b['route'] == name) for name in routes}
        result['screen_gradient_checks_passed'] = all(
            check['passed'] for row in result['diagnostics'].values() for check in row['screen_gradients'].values())
        result['all_comparisons_passed'] = result['screen_gradient_checks_passed'] and all(v['passed'] for row in result['diagnostics'].values()
                                                for key, compare in row.items() if key in ('baseline_repeat', 'candidate', 'external_reference', 'candidate_external_reference')
                                                for v in compare.values())
        if ti is not None:
            core = ti._lib.core
            native = Path(core.__file__)
            result['forge'] = dict(python=str(Path(ti.__file__).resolve()), native=str(native),
                                   native_sha256=sha256_file(native))
            if args.arch == 'vulkan':
                identity = json.loads(ti.lang.impl.get_runtime().prog._vulkan_runtime_diagnostics()['device_json'])
                result['forge']['vulkan'] = identity
                if identity['device_uuid'].replace('-', '').lower() != result['device']['uuid'].replace('-', '').lower():
                    raise RuntimeError('Vulkan and Torch physical device UUID differ')
        if saved_arrays:
            path = args.output.with_suffix('.npz')
            np.savez(path, **saved_arrays)
            result['baseline_arrays'] = str(path.resolve())
        result['source_changed_during_run'] = [str(path.resolve()) for path in source_paths
                                               if sha256_file(path) != result['source_sha256'][str(path.resolve())]]
        args.output.write_text(json.dumps(result, indent=2) + '\n')
        print('completed', args.output, result['timing_mean_ms'], 'comparisons', result['all_comparisons_passed'], flush=True)
    finally:
        if external is not None:
            external.close()
        clear()
        fence()
        if manager is not None:
            manager.close()


if __name__ == '__main__':
    main()
