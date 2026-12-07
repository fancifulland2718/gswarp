"""Resume a real Graphdeco trainer across densification, comparing SH storage.

Requires the local gaussian-splatting trainer, its dataset and a checkpoint.
Run each arm in a fresh process on the same GPU and use reversed-order repeats.
The trainer's topology rules, ordering, image losses and optimizer remain intact.
"""
import argparse
from contextlib import ExitStack
import hashlib
from inspect import getsourcefile, unwrap
import json
import os
from pathlib import Path
import sys
import time


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('arm', choices=('ordinary', 'reenroll', 'capacity'))
    parser.add_argument('--arch', choices=('cuda', 'vulkan'), default='vulkan')
    parser.add_argument('--trainer', type=Path, required=True)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=301)
    parser.add_argument('--idle-mib', type=int, default=1024)
    parser.add_argument('--share-rest-gradient', action='store_true')
    parser.add_argument('--cache-moments', action='store_true')
    parser.add_argument('--compose-densification', action='store_true')
    topology = parser.add_mutually_exclusive_group()
    topology.add_argument('--topology-record', type=Path)
    topology.add_argument('--topology-replay', type=Path)
    parser.add_argument('--snapshot-output', type=Path)
    parser.add_argument('--trace-stable', action='store_true', help='capture ten warmed steps with CUDA profiler API')
    parser.add_argument('--defer-loss-readback', action='store_true', help='collect diagnostic scalar losses only after the timed window')
    parser.add_argument('--verify-edits', action='store_true', help='compare every edit with the trainer on identical inputs; diagnostic, not timing')
    args = parser.parse_args()
    if args.compose_densification and args.arm != 'capacity':
        parser.error('composed densification is qualified for capacity storage only')
    if args.compose_densification and (args.topology_record or args.topology_replay or args.verify_edits):
        parser.error('composed edits require their own same-input oracle, not per-edit replay')
    if args.arch != 'vulkan' and args.arm != 'ordinary':
        parser.error('shared SH storage requires Vulkan; use ordinary for CUDA')
    if args.arm == 'ordinary' and (args.share_rest_gradient or args.cache_moments):
        parser.error('shared gradient and moment storage require an enrolled SH arm')
    if args.steps < 6:
        parser.error('at least 6 steps are needed for first/steady separation')
    if args.trace_stable and args.steps < 16:
        parser.error('trace-stable needs at least 16 steps')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.with_name(args.output.stem + '-worker-pid.txt').write_text(str(os.getpid()))
    os.environ.update(GSWARP_DSL='forge', GSWARP_ARCH=args.arch)
    sys.path.insert(0, str(args.trainer.resolve()))
    import numpy as np
    import torch
    import train
    import taichi_forge as ti
    from gswarp.forge import VulkanSHStorage, vulkan_sh_parameters
    from gswarp._internal.backends.forge import runtime, parameter_storage, shared_storage, standard, tiles, tiles_subgroup, tile_workspace
    from gswarp._internal.methods import pipeline
    torch.set_num_threads(4)
    safe = [np._core.multiarray.scalar, np.dtype, type(np.dtype(np.float64)), type(np.dtype(np.float32))]
    with torch.serialization.safe_globals(safe):
        _, start_iteration = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    finish_iteration = start_iteration + args.steps + 1
    opts = argparse.ArgumentParser()
    mp, op, pp = train.ModelParams(opts), train.OptimizationParams(opts), train.PipelineParams(opts)
    parsed = opts.parse_args(['-s', str(args.source), '-m', str(args.output.with_suffix('')),
                              '--eval', '--iterations', '30000', '--resolution', '1'])
    opt = op.extract(parsed)
    train.safe_state(False)
    result = dict(arm=args.arm, arch=args.arch, steps=args.steps, idle_mib=args.idle_mib, verify_edits=args.verify_edits,
                  share_rest_gradient=args.share_rest_gradient, cache_moments=args.cache_moments,
                  compose_densification=args.compose_densification,
                  trace_stable=args.trace_stable, defer_loss_readback=args.defer_loss_readback,
                  resident_frame=os.getenv('GSWARP_FORGE_RESIDENT_FRAME', '1'),
                  subgroup_sum=os.getenv('GSWARP_FORGE_SUBGROUP_SUM', 'auto'),
                  defer_counts=os.getenv('GSWARP_FORGE_DEFER_COUNTS', '1'),
                  checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
                  rows=[], topology=[], memory=[], clocks={})
    scope = ExitStack()
    manager = None
    shared = None
    last_model = None
    original_update = train.GaussianModel.update_learning_rate
    original_render = train.render
    original_report = train.training_report
    topology = None
    if args.topology_record or args.topology_replay:
        from _topology_replay import TopologyReplay
        topology = TopologyReplay(args.topology_record, args.topology_replay)
    result['topology_diagnostic'] = str(args.topology_record or args.topology_replay or '')
    attributes = dict(xyz='_xyz', f_dc='_features_dc', f_rest='_features_rest',
                      opacity='_opacity', scaling='_scaling', rotation='_rotation')

    def reference_edit(model, name, argument):
        from types import SimpleNamespace
        # The original editor replaces tensors, not their values. Independent
        # group/state dictionaries suffice to preserve the same input snapshot.
        optimizer = SimpleNamespace(
            param_groups=[dict(g, params=list(g['params'])) for g in model.optimizer.param_groups],
            state={p: dict(s) for p, s in model.optimizer.state.items()})
        reference = SimpleNamespace(optimizer=optimizer)
        expected = getattr(train.GaussianModel, name)(reference, argument)
        return expected, optimizer.state

    def fence():
        ti.sync()
        torch.cuda.synchronize()

    def reenroll(model):
        nonlocal shared
        if shared is not None and model._features_dc is shared[0] and model._features_rest is shared[1]:
            return
        scope.close()
        previous = (model._features_dc, model._features_rest)
        shared = scope.enter_context(vulkan_sh_parameters(*previous, share_rest_gradient=args.share_rest_gradient))
        for name, old, new in zip(('f_dc', 'f_rest'), previous, shared):
            group = next(g for g in model.optimizer.param_groups if g['name'] == name)
            group['params'][0] = new
            if old in model.optimizer.state:
                model.optimizer.state[new] = model.optimizer.state.pop(old)
            setattr(model, attributes[name], new)

    def enroll(model):
        nonlocal manager
        assert runtime.resolve_target(torch.device('cuda:0')).device == torch.device('cuda:0')
        fence()
        begin = time.perf_counter()
        if args.arm == 'capacity':
            manager = VulkanSHStorage(model.optimizer, idle_bytes=args.idle_mib * 1024**2,
                                      share_rest_gradient=args.share_rest_gradient, cache_moments=args.cache_moments)
            for name in ('f_dc', 'f_rest'):
                setattr(model, attributes[name], manager.parameters[name])
            model.cat_tensors_to_optimizer = manager.append
            model._prune_optimizer = manager.select
            def replace(tensor, name):
                changed = manager.replace(tensor, name)
                for key, value in changed.items():
                    setattr(model, attributes[key], value)
                return changed
            model.replace_tensor_to_optimizer = replace
        elif args.arm == 'reenroll':
            reenroll(model)
        for name in ('cat_tensors_to_optimizer', '_prune_optimizer'):
            original = getattr(model, name)
            def edit(argument, original=original, name=name):
                before = len(model.get_xyz)
                reference = reference_edit(model, name, argument) if args.verify_edits else None
                updated = original(argument)
                if reference:
                    expected, states = reference
                    for key, actual in updated.items():
                        value = expected[key]
                        torch.testing.assert_close(actual, value, atol=0, rtol=0)
                        assert actual.grad is None and value.grad is None
                        actual_state = model.optimizer.state.get(actual, {})
                        assert actual_state.keys() == states.get(value, {}).keys()
                        for state_key, state_value in actual_state.items():
                            torch.testing.assert_close(state_value, states[value][state_key], atol=0, rtol=0)
                    result.setdefault('verified_edits', 0)
                    result['verified_edits'] += 1
                result['topology'].append([name, before, len(updated['f_rest'])])
                return updated
            setattr(model, name, edit)
        if topology is not None:
            topology.install(model)
        if args.compose_densification:
            from _densification import install
            install(model, manager)
        fence()
        result['enroll_ms'] = (time.perf_counter() - begin) * 1000

    def render(camera, model, *a, **kw):
        if args.arm == 'reenroll':
            reenroll(model)
        elif manager is not None:
            manager.collect()
        kw['separate_sh'] = True
        return original_render(camera, model, *a, **kw)

    class Finished(Exception):
        pass

    def memory(model, iteration):
        free, total = torch.cuda.mem_get_info()
        row = dict(iteration=iteration, points=len(model.get_xyz), device_used=total-free,
                   torch_allocated=torch.cuda.memory_allocated(), torch_reserved=torch.cuda.memory_reserved())
        if manager:
            row['storage'] = manager.statistics()
        result['memory'].append(row)

    def update(model, iteration):
        nonlocal last_model
        last_model = model
        if iteration == start_iteration + 1:
            enroll(model)
            torch.manual_seed(121)
        if (iteration in (start_iteration+1, start_iteration+2, start_iteration+6, finish_iteration)
                or iteration % opt.densification_interval in (0, 1, 2)):
            fence()
            result['clocks'][iteration] = time.perf_counter()
        if iteration == finish_iteration:
            raise Finished
        if args.trace_stable and iteration == start_iteration+6:
            torch.cuda.cudart().cudaProfilerStart()
        if args.trace_stable and iteration == start_iteration+16:
            fence()
            torch.cuda.cudart().cudaProfilerStop()
        if iteration % 25 == 0 or iteration in (start_iteration+1, start_iteration+2):
            memory(model, iteration)
        return original_update(model, iteration)

    def report(tb, iteration, l1, loss, *a, **kw):
        frame = sys._getframe(1).f_locals
        result['rows'].append([iteration, frame['viewpoint_cam'].image_name,
                               len(frame['gaussians'].get_xyz), loss.detach() if args.defer_loss_readback else loss.item()])
        return original_report(tb, iteration, l1, loss, *a, **kw)

    train.GaussianModel.update_learning_rate = update
    train.render = render
    train.training_report = report
    try:
        with torch.serialization.safe_globals(safe):
            try:
                train.training(mp.extract(parsed), opt, pp.extract(parsed), [], [], [], str(args.checkpoint), -1)
            except Finished:
                pass
        assert len(result['rows']) == args.steps
        if args.defer_loss_readback:
            scalars = torch.stack([row[3] for row in result['rows']]).cpu().tolist()
            for row, scalar in zip(result['rows'], scalars):
                row[3] = scalar
        if topology is not None:
            result['topology_records'] = topology.finish()
        clocks = result['clocks']
        result['total_s'] = clocks[finish_iteration] - clocks[start_iteration+1]
        result['first_ms'] = 1000 * (clocks[start_iteration+2] - clocks[start_iteration+1])
        result['densify_ms'] = {i: 1000*(clocks[i+1]-clocks[i]) for i in clocks if i % opt.densification_interval == 0 and i+1 in clocks}
        result['post_densify_ms'] = {i: 1000*(clocks[i+2]-clocks[i+1]) for i in result['densify_ms'] if i+2 in clocks}
        # First complete steady interval, excluding initialization and densification.
        boundary = next((i for i in sorted(clocks) if i > start_iteration+6 and i % opt.densification_interval == 0), finish_iteration)
        result['steady_ms'] = 1000*(clocks[boundary]-clocks[start_iteration+6])/(boundary-start_iteration-6)
        if manager:
            manager.collect()
        memory(last_model, finish_iteration)
        result['snapshot'] = {}
        snapshot = {}
        for group in last_model.optimizer.param_groups:
            p = group['params'][0]
            for key, value in dict(parameter=p, **last_model.optimizer.state.get(p, {})).items():
                if not isinstance(value, torch.Tensor):
                    continue
                a = value.detach().cpu().contiguous().numpy()
                if args.snapshot_output:
                    snapshot[group['name']+'/'+key] = torch.from_numpy(a)
                result['snapshot'][group['name']+'/'+key] = dict(shape=list(a.shape),
                    sha256=hashlib.sha256(a.tobytes()).hexdigest(), sample=a.reshape(-1)[::max(1, a.size//256)].tolist())
        if args.snapshot_output:
            torch.save(snapshot, args.snapshot_output)
        result['uuid'] = str(torch.cuda.get_device_properties(0).uuid)
        if args.arch == 'vulkan':
            result['vulkan'] = ti.lang.impl.get_runtime().prog._vulkan_runtime_diagnostics()['device_json']
        result['raster_route'] = tiles.last_raster_selection()
        result['source_sha256'] = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in
                                   (Path(__file__), Path(__file__).with_name('_densification.py'), *(Path(m.__file__) for m in
                                    (parameter_storage, shared_storage, standard, tiles, tiles_subgroup, tile_workspace, pipeline)),
                                    args.trainer/'scene/gaussian_model.py', args.trainer/'train.py')}
        subgroup_source = Path(getsourcefile(unwrap(tiles_subgroup.subgroup_adjoint)))
        result['subgroup_source'] = str(subgroup_source)
        result['source_sha256'][str(subgroup_source)] = hashlib.sha256(subgroup_source.read_bytes()).hexdigest()
        result['torch_peak_allocated'] = torch.cuda.max_memory_allocated()
        result['torch_peak_reserved'] = torch.cuda.max_memory_reserved()
    finally:
        begin = time.perf_counter()
        scope.close()
        if manager:
            manager.close()
        result['close_ms'] = (time.perf_counter()-begin)*1000
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding='utf-8')
    print(json.dumps({k: result[k] for k in ('arm', 'total_s', 'first_ms', 'steady_ms', 'densify_ms', 'post_densify_ms', 'close_ms')}))


if __name__ == '__main__':
    main()
