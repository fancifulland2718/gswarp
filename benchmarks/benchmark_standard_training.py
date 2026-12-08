"""Measure a complete external Graphdeco training run, without per-step waits.

TrainingLog owns delayed scalar readback. This adapter adds bounded event samples,
phase boundaries, allocator curves, and the qualified Vulkan storage integration.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--trainer', type=Path, required=True)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--dsl', choices=('forge', 'warp'), default='forge')
    parser.add_argument('--arch', choices=('cuda', 'vulkan'), default='cuda')
    parser.add_argument('--steps', type=int, default=30000)
    parser.add_argument('--quality-interval', type=int, default=5000)
    parser.add_argument('--checkpoints', type=int, nargs='*', default=[])
    parser.add_argument('--resume-checkpoint', type=Path)
    parser.add_argument('--test-data-device', choices=('same', 'cpu', 'cuda'), default='same')
    parser.add_argument('--compose-densification', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--release-retired-sh', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--retire-point-scratch', action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    if args.steps < 2 or args.quality_interval < 1:
        parser.error('steps must be at least 2 and quality interval positive')
    if args.dsl == 'warp' and args.arch != 'cuda':
        parser.error('this single-GPU training benchmark uses Warp CUDA')
    if (args.output/'standard_metrics.json').exists():
        parser.error('completed output exists; use a new directory')
    args.output.mkdir(parents=True, exist_ok=True)
    args.output.with_name(args.output.name+'-worker-pid.txt').write_text(str(os.getpid()))
    os.environ.update(GSWARP_DSL=args.dsl, GSWARP_ARCH=args.arch)
    sys.path.insert(0, str(args.trainer.resolve()))
    import torch
    import train
    import gswarp
    from _densification import ATTRIBUTES, install
    torch.set_num_threads(4)
    synthetic = (args.source/'transforms_train.json').exists()
    if synthetic:
        from PIL import Image
        from utils import camera_utils
        camera = camera_utils.Camera
        def white_camera(*a, image, **kw):
            if image.mode == 'RGBA':
                image = Image.alpha_composite(Image.new('RGBA', image.size, 'white'), image).convert('RGB')
            return camera(*a, image=image, **kw)
        camera_utils.Camera = white_camera
    options = argparse.ArgumentParser()
    mp, op, pp = train.ModelParams(options), train.OptimizationParams(options), train.PipelineParams(options)
    command = ['-s', str(args.source), '-m', str(args.output), '--eval',
               '--iterations', str(args.steps), '--resolution', '1']
    if synthetic:
        command += ['--white_background']
    if args.test_data_device != 'same':
        command += ['--test_data_device', args.test_data_device]
    parsed = options.parse_args(command)
    optimization = op.extract(parsed)
    parsed.metrics_interval = min(100, args.steps)
    train.safe_state(False)
    tests = sorted(set([args.steps] + list(range(args.quality_interval, args.steps, args.quality_interval))))
    manager = None
    last_model = None
    active = None
    samples = []
    edits = []
    starts = {}
    quality = []
    eval_values = None
    eval_is_test = False
    released_retention = False
    point_retirement = None
    first_iteration = None
    test_cameras = set()
    identity = dict(name=torch.cuda.get_device_name(0), uuid=str(torch.cuda.get_device_properties(0).uuid))
    phases = dict(eval_s=0., save_s=0., checkpoint_s=0., final_log_drain_s=0., retention_change_s=0.,
                  point_retirement_s=0.)
    memfile = (args.output/'memory.csv').open('w', newline='', buffering=1)
    memwriter = csv.DictWriter(memfile, fieldnames=['iteration','phase','points','monotonic_s','device_used_bytes',
        'torch_allocated_bytes','torch_reserved_bytes','torch_peak_allocated_bytes','torch_peak_reserved_bytes',
        'storage_capacity','storage_current_bytes','storage_retired_bytes','storage_pinned_bytes',
        'storage_gradient_bytes','storage_retired_gradient_bytes','storage_idle_budget_bytes'])
    memwriter.writeheader()
    def fence():
        if args.dsl == 'forge':
            import taichi_forge as ti
            if ti.lang.impl.get_runtime().prog is not None:
                ti.sync()
        torch.cuda.synchronize()
    def memory(iteration, phase, *, timestamp=None):
        free, total = torch.cuda.mem_get_info()
        row = dict(iteration=iteration, phase=phase, points=len(last_model.get_xyz), monotonic_s=timestamp,
                   device_used_bytes=total-free, torch_allocated_bytes=torch.cuda.memory_allocated(),
                   torch_reserved_bytes=torch.cuda.memory_reserved(),
                   torch_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                   torch_peak_reserved_bytes=torch.cuda.max_memory_reserved())
        if manager:
            row.update({'storage_'+k:v for k,v in manager.statistics().items()
                        if 'storage_'+k in memwriter.fieldnames})
        memwriter.writerow(row)
    def event():
        e = torch.cuda.Event(enable_timing=True)
        e.record()
        return e
    def finish_sample():
        nonlocal active
        if active:
            active['end'] = event()
            samples.append(active)
            active = None
    old_update = train.GaussianModel.update_learning_rate
    old_render = train.render
    old_psnr = train.psnr
    old_report = train.training_report
    old_save = train.Scene.save
    old_torch_save = torch.save
    old_log_exit = train.TrainingLog.__exit__

    def update(model, iteration):
        nonlocal manager, last_model, active, released_retention, first_iteration, point_retirement
        last_model = model
        finish_sample()
        if first_iteration is None:
            first_iteration = iteration
            prepare = time.perf_counter()
            if args.dsl == 'forge' and args.arch == 'vulkan':
                from gswarp.forge import VulkanSHStorage
                import taichi_forge as ti
                manager = VulkanSHStorage(model.optimizer, share_rest_gradient=True)
                for name, parameter in manager.parameters.items():
                    setattr(model, ATTRIBUTES[name], parameter)
                model.cat_tensors_to_optimizer = manager.append
                model._prune_optimizer = manager.select
                def replace(value, name):
                    result = manager.replace(value, name)
                    for key, parameter in result.items():
                        setattr(model, ATTRIBUTES[key], parameter)
                    return result
                model.replace_tensor_to_optimizer = replace
                if args.compose_densification:
                    install(model, manager)
                hw = json.loads(ti.lang.impl.get_runtime().prog._vulkan_runtime_diagnostics()['device_json'])
                assert hw['device_uuid'].replace('-','').lower() == identity['uuid'].replace('-','').lower()
                identity['vulkan'] = hw
            edit = model.densify_and_prune
            def densify(*a, **kw):
                before, start = len(model.get_xyz), event()
                begin = time.perf_counter()
                result = edit(*a, **kw)
                edits.append(dict(iteration=current_iteration[0], before=before, after=len(model.get_xyz),
                                  cpu_ms=(time.perf_counter()-begin)*1000, start=start, end=event()))
                return result
            model.densify_and_prune = densify
            fence()
            phases['storage_prepare_s'] = time.perf_counter()-prepare
        current_iteration[0] = iteration
        if iteration in (first_iteration,first_iteration+1,first_iteration+5) or iteration % 1000 == 0 or iteration-1 in tests:
            fence()
            starts[iteration] = time.perf_counter()
            print('phase', iteration, len(model.get_xyz), flush=True)
        if manager and args.release_retired_sh and not released_retention and iteration >= optimization.densify_until_iter:
            begin_retirement = time.perf_counter()
            manager.set_idle_budget(0)
            phases['retention_change_s'] += time.perf_counter() - begin_retirement
            released_retention = True
            memory(iteration, 'retention_change')
        if manager and args.retire_point_scratch and point_retirement is None and iteration >= optimization.densify_until_iter:
            point_retirement = manager.retire_point_scratch()
            point_retirement['iteration'] = iteration
            phases['point_retirement_s'] += point_retirement['seconds']
            memory(iteration, 'point_retirement', timestamp=point_retirement['finished_at_s'])
        if iteration in (first_iteration,first_iteration+1) or iteration % 100 == 0:
            memory(iteration, 'training')
        if iteration < first_iteration+10 or iteration % 100 in (0,99):
            active = dict(iteration=iteration, points=len(model.get_xyz),
                          includes_eval=iteration in tests, start=event())
        return old_update(model, iteration)

    def render(camera, model, *a, **kw):
        nonlocal eval_is_test
        if manager:
            manager.collect()
        eval_is_test = eval_values is not None and id(camera) in test_cameras
        return old_render(camera, model, *a, **kw)

    def psnr(image, gt, *a, **kw):
        # Consume the evaluator's already-staged, clamped GT once. The render
        # hook must not independently upload CPU-held evaluation images.
        if eval_values is not None and eval_is_test:
            eval_values.append(train.ssim(image, gt).detach())
        return old_psnr(image, gt, *a, **kw)

    def report(tb, iteration, l1, loss, loss_fn, elapsed, testing, scene, *a, **kw):
        nonlocal eval_values, test_cameras
        if iteration not in testing:
            return old_report(tb, iteration, l1, loss, loss_fn, elapsed, testing, scene, *a, **kw)
        fence()
        memory(iteration, 'before_eval')
        begin = time.perf_counter()
        test_cameras = {id(c) for c in scene.getTestCameras()}
        eval_values = []
        result = old_report(tb, iteration, l1, loss, loss_fn, elapsed, testing, scene, *a, **kw)
        fence()
        assert len(eval_values) == len(test_cameras), 'held-out SSIM view count mismatch'
        if eval_values:
            quality.append(dict(iteration=iteration, ssim=torch.stack(eval_values).mean().item(),
                                test_views=len(eval_values), points=len(last_model.get_xyz)))
        eval_values = None
        phases['eval_s'] += time.perf_counter()-begin
        memory(iteration, 'after_eval')
        (args.output/'quality_ssim.json').write_text(json.dumps(quality,indent=2))
        return result

    def save(scene, *a, **kw):
        fence()
        begin = time.perf_counter()
        result = old_save(scene, *a, **kw)
        fence()
        phases['save_s'] += time.perf_counter()-begin
        return result

    def save_checkpoint(obj, path, *a, **kw):
        selected = isinstance(path,(str,Path)) and Path(path).name.startswith('chkpnt') and Path(path).resolve().parent == args.output.resolve()
        if selected:
            fence()
            begin = time.perf_counter()
        result = old_torch_save(obj,path,*a,**kw)
        if selected:
            phases['checkpoint_s'] += time.perf_counter()-begin
        return result

    current_iteration = [0]
    def log_exit(log, *a):
        finish_sample()
        fence()
        begin = time.perf_counter()
        try:
            return old_log_exit(log, *a)
        finally:
            phases['final_log_drain_s'] += time.perf_counter()-begin

    train.GaussianModel.update_learning_rate = update
    train.render = render
    train.psnr = psnr
    train.training_report = report
    train.Scene.save = save
    torch.save = save_checkpoint
    train.TrainingLog.__exit__ = log_exit
    begin = time.perf_counter()
    try:
        import numpy as np
        with torch.serialization.safe_globals([np._core.multiarray.scalar,np.dtype,
                                               type(np.dtype(np.float64)),type(np.dtype(np.float32))]):
            train.training(mp.extract(parsed),optimization,pp.extract(parsed),tests,[args.steps],
                           [i for i in args.checkpoints if i<=args.steps],
                           str(args.resume_checkpoint) if args.resume_checkpoint else None,-1)
        finish_sample()
        fence()
        end = time.perf_counter()
        memory(args.steps,'completed')
        for row in samples + edits:
            row['gpu_ms'] = row.pop('start').elapsed_time(row.pop('end'))
        (args.output/'step_samples.json').write_text(json.dumps(samples,indent=2))
        (args.output/'densification.json').write_text(json.dumps(edits,indent=2))
        with (args.output/'eval_metrics.csv').open() as f:
            evaluated = list(csv.DictReader(f))
        with (args.output/'training_metrics.csv').open() as f:
            trained = list(csv.DictReader(f))
        # Sparse training logs need not land on an arbitrary resume endpoint.
        assert current_iteration[0] == args.steps
        assert int(evaluated[-1]['iteration']) == args.steps
        phases.update(init_and_load_s=starts[first_iteration]-begin,
                      first_ms=(starts[first_iteration+1]-starts[first_iteration])*1000 if first_iteration+1 in starts else None,
                      loop_wall_s=end-starts[first_iteration])
        phases['train_compute_s'] = phases['loop_wall_s']-sum(phases[k] for k in ('eval_s','save_s','checkpoint_s','final_log_drain_s'))
        source_paths = [Path(gswarp.__file__),Path(__file__),Path(__file__).with_name('_densification.py'),
                        args.trainer/'train.py',args.trainer/'scene/gaussian_model.py',
                        args.trainer/'utils/training_log.py', args.trainer/'scene/cameras.py',
                        args.trainer/'utils/camera_utils.py',args.trainer/'arguments/__init__.py']
        evaluation_images = args.trainer/'utils/evaluation_images.py'
        if evaluation_images.exists():
            source_paths.append(evaluation_images)
        # Include loss kernels and routing helpers, without importing another DSL.
        backend_sources = Path(gswarp.__file__).parent/'_internal'/'backends'/args.dsl
        source_paths.extend(sorted(backend_sources.rglob('*.py')))
        runtime = {}
        if args.dsl == 'forge':
            import taichi_forge as ti
            from gswarp._internal.backends.forge import standard, parameter_storage, tiles_subgroup
            source_paths.extend(Path(m.__file__) for m in (standard,parameter_storage,tiles_subgroup,
                                ti.lang.impl,ti.lang.kernel_impl,ti._lib.core))
            runtime['forge_resources'] = ti.lang.impl.get_runtime().prog._debug_ndarray_resource_stats()
        result = dict(scene=args.source.name,dsl=args.dsl,arch=args.arch,steps=args.steps,
                      first_iteration=first_iteration,
                      resume_checkpoint=str(args.resume_checkpoint) if args.resume_checkpoint else None,
                      resume_checkpoint_sha256=hashlib.sha256(args.resume_checkpoint.read_bytes()).hexdigest() if args.resume_checkpoint else None,
                      shared_capacity=manager is not None,compose_densification=bool(manager and args.compose_densification),
                      release_retired_sh=bool(manager and args.release_retired_sh),
                      retire_point_scratch=bool(manager and args.retire_point_scratch), point_retirement=point_retirement,
                      test_data_device=getattr(parsed,'test_data_device',parsed.data_device),
                      device=identity,python=sys.version,torch=torch.__version__,args=command,phases=phases,
                      timestamps=starts,eval=evaluated,ssim=quality,final_points=len(last_model.get_xyz),
                      torch_peak_allocated=torch.cuda.max_memory_allocated(),torch_peak_reserved=torch.cuda.max_memory_reserved(),
                      input_ply_sha256=hashlib.sha256((args.output/'input.ply').read_bytes()).hexdigest(),
                      source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths},
                      git_head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=Path(gswarp.__file__).parents[1],text=True).strip(),
                      runtime=runtime)
        (args.output/'standard_metrics.json').write_text(json.dumps(result,indent=2)+'\n')
        print('completed',args.dsl,args.arch,result['final_points'],phases,flush=True)
    finally:
        memfile.close()
        if manager:
            manager.close()
        torch.save = old_torch_save
        train.psnr = old_psnr


if __name__ == '__main__':
    main()
