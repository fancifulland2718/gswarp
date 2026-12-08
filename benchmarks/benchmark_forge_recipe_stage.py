"""Offline Forge recipe search measured through a frozen complete photometric step."""

import argparse
from collections.abc import Mapping
from contextlib import contextmanager
import ctypes
from dataclasses import asdict, is_dataclass
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys
from time import perf_counter, perf_counter_ns

from benchmark_forge_frame_prefetch import ATTRIBUTES, ATOL, RTOL
from benchmark_forge_stage_variants import sha256_file
from forge_stage_tuning import prepare_stage, search_stage


def report_json(value):
    """Preserve diagnostic fields instead of hiding reports in repr strings."""
    to_dict = getattr(value, 'to_dict', None)
    if callable(to_dict):
        return to_dict()
    if is_dataclass(value):
        return asdict(value)
    if isinstance(value, Mapping):
        return dict(value)
    raise TypeError(f'unsupported report value: {type(value).__name__}')


def runtime_identity(ti):
    """Identify the loaded Windows runtime handle, independently of the shim."""
    import taichi_forge_runtime
    from taichi_forge._lib import utils as native_loader

    if os.name != 'nt':
        raise RuntimeError('this staged runtime benchmark requires Windows module-path verification')
    requested = getattr(native_loader, '_loaded_native_runtime_path', None)
    if requested is None:
        raise RuntimeError('Forge has no loaded native runtime locator')
    get_filename = ctypes.WinDLL('kernel32', use_last_error=True).GetModuleFileNameW
    get_filename.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_uint32]
    get_filename.restype = ctypes.c_uint32
    paths = set()
    for handle in native_loader._native_library_handles:
        buffer = ctypes.create_unicode_buffer(32768)
        count = get_filename(handle._handle, buffer, len(buffer))
        if count == 0 or count >= len(buffer):
            raise ctypes.WinError(ctypes.get_last_error())
        path = Path(buffer.value).resolve()
        if path.name.lower() == 'taichi_runtime.dll':
            paths.add(path)
    if paths != {Path(requested).resolve()}:
        raise RuntimeError(f'loaded runtime differs from loader locator: {paths}, {requested}')
    runtime = next(iter(paths))
    shim = Path(ti._lib.core.__file__).resolve()
    return dict(python=str(Path(ti.__file__).resolve()),
                python_shim=str(shim), python_shim_sha256=sha256_file(shim),
                runtime_package=str(Path(taichi_forge_runtime.__file__).resolve()),
                runtime_dll=str(runtime), runtime_dll_sha256=sha256_file(runtime),
                runtime_loader_locator=str(Path(requested).resolve()),
                runtime_verification='GetModuleFileNameW on loaded ctypes handles + loader locator + DLL file SHA256')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--trainer', type=Path, required=True)
    parser.add_argument('--arch', choices=('cuda', 'vulkan'), default='vulkan')
    parser.add_argument('--model-checkpoint', type=Path, help='optional Gaussian model checkpoint')
    parser.add_argument('--checkpoint', type=Path, help='Forge search checkpoint.json to resume with identical scope')
    parser.add_argument('--reference-npz', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=80)
    parser.add_argument('--search-steps', type=int, default=16)
    parser.add_argument('--evaluation-limit', type=int, default=48)
    parser.add_argument('--search-seconds', type=float, default=180)
    parser.add_argument('--warmup-per-view', type=int, default=1)
    parser.add_argument('--reverse', action='store_true')
    args = parser.parse_args()
    if any(value < 4 or value % 4 for value in (args.steps, args.search_steps)):
        parser.error('steps and search-steps must be positive multiples of four')
    if args.evaluation_limit < 4 or args.search_seconds <= 0 or args.warmup_per_view < 1:
        parser.error('use evaluation-limit >= 4 and positive search time/warmup')
    evidence_dir = args.output.with_suffix('').with_name(args.output.stem + '-search')
    if args.output.exists() or evidence_dir.exists():
        parser.error('use a new output and search directory')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.with_name(args.output.stem + '-worker-pid.txt').write_text(str(os.getpid()))
    os.environ.update(GSWARP_DSL='forge', GSWARP_ARCH=args.arch,
                      GSWARP_FORGE_STAGE_GRAPH='1',
                      GSWARP_FORGE_GEOMETRY_FUSED='0')
    repository = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(repository))
    sys.path.insert(0, str(args.trainer.resolve()))
    import numpy as np
    import torch
    import train
    import taichi_forge as ti
    from gswarp.fused_ssim import fused_ssim
    from gswarp._internal.backends.forge import stage_graph

    torch.set_num_threads(4)
    setup_started = perf_counter()
    saved_run = json.loads((args.model / 'standard_metrics.json').read_text())
    configuration = argparse.ArgumentParser()
    mp, op, pp = train.ModelParams(configuration), train.OptimizationParams(configuration), train.PipelineParams(configuration)
    parsed = configuration.parse_args(saved_run['args'])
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
    if args.model_checkpoint:
        if mp.extract(parsed).train_test_exp:
            raise ValueError('the model checkpoint does not contain trained exposure state')
        if not hasattr(model, '_exposure'):
            model._exposure = torch.nn.Parameter(torch.eye(3, 4, device='cuda')[None].repeat(
                len(scene.getTrainCameras()), 1, 1))
            model.exposure_mapping = {camera.image_name: i for i, camera in enumerate(scene.getTrainCameras())}
            model.pretrained_exposures = None
        checkpoint_args, checkpoint_iteration = torch.load(args.model_checkpoint, map_location='cuda', weights_only=False)
        model.restore(checkpoint_args, op.extract(parsed))
        model.optimizer = model.exposure_optimizer = None
        del checkpoint_args
        torch.cuda.empty_cache()
    optimizer = torch.optim.Adam([dict(params=[getattr(model, attr)], name=name)
                                  for name, attr in ATTRIBUTES.items()], lr=0.0)
    manager = None
    if args.arch == 'vulkan':
        from gswarp.forge import VulkanSHStorage
        manager = VulkanSHStorage(optimizer, share_rest_gradient=True)
        for name, parameter in manager.parameters.items():
            setattr(model, ATTRIBUTES[name], parameter)
    leaves = {name: getattr(model, attr) for name, attr in ATTRIBUTES.items()}
    all_cameras = scene.getTrainCameras()
    if len(all_cameras) < 4:
        raise ValueError('need four distinct training cameras')
    indices = [i * len(all_cameras) // 4 for i in range(4)]
    cameras = [all_cameras[i] for i in indices]
    targets = [camera.original_image.cuda().contiguous() for camera in cameras]
    masks = [camera.alpha_mask.cuda() if camera.alpha_mask is not None else None for camera in cameras]
    background = torch.ones(3, device='cuda') if parsed.white_background else torch.zeros(3, device='cuda')
    pipeline = pp.extract(parsed)
    use_trained_exp = mp.extract(parsed).train_test_exp
    weight = op.extract(parsed).lambda_dssim
    external = np.load(args.reference_npz, allow_pickle=False)
    source_paths = [Path(__file__), repository / 'benchmarks/forge_stage_tuning.py',
                    repository / 'benchmarks/benchmark_forge_stage_variants.py',
                    repository / 'benchmarks/benchmark_forge_frame_prefetch.py',
                    args.trainer / 'train.py', args.trainer / 'gaussian_renderer/__init__.py',
                    args.trainer / 'scene/gaussian_model.py', *sorted((repository / 'gswarp').rglob('*.py'))]
    result = dict(scope='Frozen model, four cameras, RGB L1+DSSIM, backward and real Torch Adam(lr=0) '
                        'gradient consumption. No parameter updates/densification/evaluation/logging in timed steps.',
                  treatment='Graph fixed on; vote/geometry/tuning fixed off. Ordinary cached Graph versus '
                            'Forge selected complete Graph recipe; private benchmark cache replacement only.',
                  arch=args.arch, model=str(args.model.resolve()), checkpoint_iteration=checkpoint_iteration,
                  model_sha256=sha256_file(args.model_checkpoint or args.model / 'point_cloud/iteration_30000/point_cloud.ply'),
                  search_checkpoint=str(args.checkpoint.resolve()) if args.checkpoint else None,
                  evidence_revision='runtime-dll-scoped-v2; earlier 48-observation exploration lacks this scope and cannot resume here',
                  points=len(model.get_xyz), sh_degree=model.active_sh_degree, camera_indices=indices,
                  cameras=[dict(name=c.image_name, width=c.image_width, height=c.image_height) for c in cameras],
                  lambda_dssim=weight, atol=ATOL, rtol=RTOL,
                  reference_npz=str(args.reference_npz.resolve()), reference_npz_sha256=sha256_file(args.reference_npz),
                  source_sha256={str(p.resolve()): sha256_file(p) for p in source_paths},
                  preparation={}, diagnostics={}, observations=[], blocks=[],
                  memory_scope='Torch peaks cover only Torch allocations. Graph execution_stats exposes owned '
                               'storage. External process/device monitoring is required for total GPU memory; '
                               'CUDA/Vulkan shared storage must not be counted twice.',
                  total_gpu_memory_qualified=False)

    def save():
        args.output.write_text(json.dumps(result, indent=2, default=report_json) + '\n')

    def fence():
        if ti.lang.impl.get_runtime().prog is not None:
            ti.sync()
        torch.cuda.synchronize()

    def clear():
        optimizer.zero_grad(set_to_none=True)

    def parameter_fingerprints():
        return {name: hashlib.sha256(value.detach().cpu().numpy().tobytes()).hexdigest()
                for name, value in leaves.items()}

    def step(index, capture=False):
        clear()
        if manager is not None:
            manager.collect()
        package = train.render(cameras[index], model, pipeline, background,
                               separate_sh=True, compute_depth=False, use_trained_exp=use_trained_exp)
        image = package['render']
        if masks[index] is not None:
            image = image * masks[index]
        l1 = (image - targets[index]).abs().mean()
        ssim = fused_ssim(image.unsqueeze(0), targets[index].unsqueeze(0))
        loss = (1 - weight) * l1 + weight * (1 - ssim)
        loss.backward()
        # Consume every published gradient on Torch's CUDA stream, while the
        # zero learning rate keeps the renderer's input model frozen.
        optimizer.step()
        if not capture:
            return None
        fence()
        actual = dict(rgb=image.detach().cpu().numpy().copy(), loss=loss.detach().cpu().numpy().copy())
        for name, parameter in leaves.items():
            if parameter.grad is None:
                raise RuntimeError('missing parameter gradient: ' + name)
            actual[name] = parameter.grad.detach().cpu().numpy().copy()
        return actual

    def compare(actual, expected):
        report = {}
        for name, reference in expected.items():
            x, y = actual[name].astype(np.float64), reference.astype(np.float64)
            if x.shape != y.shape:
                report[name] = dict(passed=False, shape=list(x.shape), expected_shape=list(y.shape))
                continue
            difference = np.abs(x - y)
            failures = (~np.isfinite(x)) | (~np.isfinite(y)) | (difference > ATOL + RTOL * np.abs(y))
            report[name] = dict(passed=not bool(failures.any()), failed_elements=int(failures.sum()),
                                max_abs=float(difference.max(initial=0)))
        return report

    def passed(report):
        return all(item['passed'] for item in report.values())

    def measured_block(label, count):
        clear()
        fence()
        # CPU correctness comparisons and readbacks may downclock the GPU.
        # Re-establish the same steady state for every candidate and ABBA
        # window; this transition cost is reported outside the scored window.
        transition_steps = 80
        transition_started = perf_counter()
        for i in range(transition_steps):
            step(i % 4)
        fence()
        transition_finished = perf_counter()
        clear()
        before = stage_graph.statistics()
        torch.cuda.reset_peak_memory_stats()
        started_s, started_ns = perf_counter(), perf_counter_ns()
        for i in range(count):
            step(i % 4)
        fence()
        elapsed = perf_counter_ns() - started_ns
        return dict(label=label, steps=count, started_at_s=started_s, finished_at_s=perf_counter(),
                    wall_ns=elapsed / count, mean_ms=elapsed / count / 1e6,
                    transition_warmup_steps=transition_steps,
                    transition_warmup_started_at_s=transition_started,
                    transition_warmup_finished_at_s=transition_finished,
                    transition_warmup_ms=(transition_finished - transition_started) * 1000,
                    torch_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                    torch_peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                    graph_before=before, graph_after=stage_graph.statistics())

    materialized = None
    try:
        fence()
        initial_parameters = parameter_fingerprints()
        started = perf_counter()
        step(0)
        fence()
        result['preparation']['first_completed_ms'] = (perf_counter() - started) * 1000
        started = perf_counter()
        for _ in range(args.warmup_per_view):
            for index in range(4):
                step(index)
        fence()
        result['preparation']['warmup_completed_ms'] = (perf_counter() - started) * 1000
        result['preparation']['setup_seconds'] = perf_counter() - setup_started
        cache = stage_graph._cache
        if cache is None or len(cache.entries) != 1:
            raise RuntimeError('this probe requires exactly one warmed stage Graph entry; split distinct phases first')
        key, ordinary = next(iter(cache.entries.items()))
        definition = ordinary.definition
        result['semantic_graph_id'] = definition.semantic_graph_id
        result['ordinary_graph'] = ordinary.execution_stats()
        result['device'] = dict(name=torch.cuda.get_device_name(0), uuid=str(torch.cuda.get_device_properties(0).uuid))
        result['forge'] = runtime_identity(ti)
        if args.arch == 'vulkan':
            identity = json.loads(ti.lang.impl.get_runtime().prog._vulkan_runtime_diagnostics()['device_json'])
            result['forge']['vulkan'] = identity
            if identity['device_uuid'].replace('-', '').lower() != result['device']['uuid'].replace('-', '').lower():
                raise RuntimeError('Vulkan and Torch physical device UUID differ')

        @contextmanager
        def replace_graph(graph):
            # Benchmark-only gswarp integration. Candidate construction and
            # selection still use Forge's public API; this is not a Forge API.
            if stage_graph._cache is not cache or tuple(cache.entries) != (key,):
                raise RuntimeError('stage Graph cache changed outside its frozen scope')
            previous = cache.entries[key]
            cache.entries[key] = graph
            try:
                yield
            finally:
                fence()
                cache.entries[key] = previous
            if tuple(cache.entries) != (key,):
                raise RuntimeError('candidate changed the stage Graph signature')

        references = []
        for index in range(4):
            reference = step(index, True)
            expected = {name: external[f'camera_{index}_{name}'] for name in reference}
            external_report = compare(reference, expected)
            repeat_report = compare(step(index, True), reference)
            result['diagnostics'][cameras[index].image_name] = dict(external=external_report, repeat=repeat_report)
            if not passed(external_report) or not passed(repeat_report):
                raise AssertionError('ordinary Graph failed fixed NPZ or repeat oracle')
            references.append(reference)
        result['preparation']['ordinary_window'] = measured_block('ordinary-search-baseline', args.search_steps)
        target = ti.graph.GraphOptimizationTarget(objectives=(('wall_ns', 'min'), ('torch_peak_allocated_bytes', 'min')))
        contexts = dict(
            workload_context=ti.graph.GraphWorkloadContext({
                'scope': result['scope'], 'model_sha256': result['model_sha256'], 'points': result['points'],
                'sh_degree': result['sh_degree'], 'cameras': result['cameras'], 'lambda_dssim': weight,
                'graph': definition.semantic_graph_id, 'gradient_names': tuple(leaves),
                'source_sha256': result['source_sha256']}),
            evaluation_contract=ti.graph.GraphEvaluationContract({
                'warmup_per_view': args.warmup_per_view, 'steps': args.search_steps,
                'transition_warmup': {'steps': 80, 'scope': 'before every scored or independent window after CPU checks',
                                      'operation': 'same complete four-camera step and consumer, one completion fence after all 80 steps',
                                      'timing': 'reported separately; reset Torch peak after transition'},
                'consumer': 'Torch Adam lr=0; initialized optimizer state; zero_grad(set_to_none=True) every step',
                'correctness': {'atol': ATOL, 'rtol': RTOL, 'fixed_npz_sha256': result['reference_npz_sha256'],
                                'checks': 'four RGB/loss/six-gradient outputs against ordinary and fixed NPZ'},
                'metrics': {'wall_ns': 'host full step with fresh raw bindings and producer/consumer; window-end all-queue completion',
                            'torch_peak_allocated_bytes': 'Torch allocator peak over timed window; excludes Forge native GPU allocations'},
                'synchronization': 'warmup/timing-window boundaries; correctness checks outside timing'}),
            backend_environment=ti.graph.GraphBackendEnvironment({
                'arch': args.arch, 'device': result['device'], 'forge': result['forge'],
                'torch': torch.__version__, 'python': sys.version}),
        )

        def evaluator(graph, recipe):
            observation = dict(recipe_id=recipe.recipe_id, correctness={})
            result['observations'].append(observation)
            try:
                with replace_graph(graph):
                    # Each replay zeros all gradients. Adam's running moments
                    # do not affect parameters (lr=0) or the renderer oracle.
                    for _ in range(args.warmup_per_view):
                        for index in range(4):
                            step(index)
                    fence()
                    for index in range(4):
                        actual = step(index, True)
                        oracle = compare(actual, references[index])
                        fixed = compare(actual, {name: external[f'camera_{index}_{name}'] for name in actual})
                        observation['correctness'][cameras[index].image_name] = dict(ordinary=oracle, fixed_npz=fixed)
                        if not passed(oracle) or not passed(fixed):
                            raise AssertionError('recipe failed image/loss/gradient oracle')
                    observation.update(measured_block(recipe.recipe_id, args.search_steps))
                    observation['execution'] = graph.execution_stats()
                    observation['bindings'] = graph.binding_statistics()
                    if parameter_fingerprints() != initial_parameters:
                        raise AssertionError('zero-learning-rate consumer changed the frozen model')
                observation['passed'] = True
                return {metric: observation[metric] for metric in ('wall_ns', 'torch_peak_allocated_bytes')}
            except Exception as error:
                observation.update(passed=False, error=f'{type(error).__name__}: {error}')
                raise
            finally:
                save()

        started = perf_counter()
        decision = search_stage(
            definition, evaluator, target=target,
            budget=ti.graph.GraphSearchBudget(evaluation_limit=args.evaluation_limit,
                                              time_limit_seconds=args.search_seconds, repeat_count=2,
                                              terminal_repeat_count=2),
            strategy=ti.graph.GraphRecipeSearchStrategy(mode='staged', max_generation_rounds=0,
                                                        max_generated_recipes=64),
            report_directory=evidence_dir, checkpoint=args.checkpoint, **contexts,
        )
        result['search'] = dict(status=decision.status, next_action=decision.next_action,
                               seconds=perf_counter() - started, evidence_directory=str(evidence_dir.resolve()))
        if decision.status != 'selected' or decision.selection_artifact is None:
            result['independent_comparison'] = 'not run: search has no completed selection'
            return
        materialized, applicability = prepare_stage(definition, decision.selection_artifact, target=target, **contexts)
        result['applicability'] = applicability.to_dict()
        if materialized is None:
            result['independent_comparison'] = 'not run: selection evidence is inapplicable'
            return
        selected = materialized.executor
        result['selected_graph'] = selected.execution_stats()
        for name, graph in (('ordinary', ordinary), ('selected', selected)):
            with replace_graph(graph):
                for _ in range(args.warmup_per_view):
                    for index in range(4):
                        step(index)
                fence()
                reports = {cameras[index].image_name: compare(step(index, True), references[index]) for index in range(4)}
                result['diagnostics'][name + '_post_search'] = reports
                if not all(passed(report) for report in reports.values()):
                    raise AssertionError('post-search independent oracle failed')
        order = ['ordinary', 'selected', 'selected', 'ordinary']
        if args.reverse:
            order = ['selected', 'ordinary', 'ordinary', 'selected']
        for name in order:
            with replace_graph(ordinary if name == 'ordinary' else selected):
                result['blocks'].append(measured_block(name, args.steps))
            save()
        result['timing_mean_ms'] = {name: statistics.mean(row['mean_ms'] for row in result['blocks'] if row['label'] == name)
                                    for name in ('ordinary', 'selected')}
        result['all_selected_comparisons_passed'] = True
    except Exception as error:
        result['error'] = f'{type(error).__name__}: {error}'
        raise
    finally:
        clear()
        fence()
        if 'initial_parameters' in locals():
            result['model_unchanged'] = parameter_fingerprints() == initial_parameters
        if materialized is not None:
            materialized.close()
        external.close()
        if manager is not None:
            manager.close()
        result['source_changed_during_run'] = [str(p.resolve()) for p in source_paths
                                               if sha256_file(p) != result['source_sha256'][str(p.resolve())]]
        save()
    print('completed', args.output, result.get('timing_mean_ms'), flush=True)


if __name__ == '__main__':
    main()
