"""Archive complete training curves without conflating memory or timing scopes.

The manifest is an array of objects with ``run`` and ``quality`` paths. Historical
results are reference endpoints, never treated as a current matched speed test.
Final model validation uses NumPy and plyfile. This tool does not initialize a GPU.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics


def read_json(path):
    return json.loads(path.read_text())


def read_csv(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def finite(value):
    if isinstance(value, float):
        assert math.isfinite(value), value
    elif isinstance(value, dict):
        for item in value.values():
            finite(item)
    elif isinstance(value, list):
        for item in value:
            finite(item)


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def validate_saved_model(path, quality):
    import numpy as np
    from plyfile import PlyData
    model = path/'point_cloud/iteration_30000/point_cloud.ply'
    digest = sha256(model)
    assert digest == quality['checkpoint_sha256'], ('evaluated model changed', model)
    vertices = PlyData.read(model, mmap='r')['vertex'].data
    assert len(vertices) == quality['points'], model
    fields = vertices.dtype.names
    assert fields and all(vertices.dtype.fields[name][0].kind == 'f' for name in fields), model
    for begin in range(0, len(vertices), 100000):
        block = vertices[begin:begin+100000]
        for name in fields:
            assert np.isfinite(block[name]).all(), (model, begin, name)
    return dict(sha256=digest, points=len(vertices), properties=len(fields), all_finite=True)


def summarize(entry, *, validate_model=False):
    path, quality_path = Path(entry['run']), Path(entry['quality'])
    meta = read_json(path/'standard_metrics.json')
    quality = read_json(quality_path)
    train = read_csv(path/'training_metrics.csv')
    memory = read_csv(path/'memory.csv')
    steps = read_json(path/'step_samples.json')
    edits = read_json(path/'densification.json')
    monitor_path = path.with_name(path.name+'-monitor.json')
    monitor = read_json(monitor_path)
    quality_monitor = read_json(quality_path.with_name(quality_path.stem+'-monitor.json'))
    for observed in (monitor, quality_monitor):
        assert observed['returncode'] == 0 and not observed['foreign'], path
        assert all(sample[key] is not None for sample in [observed['initial'],*observed['samples']]
                   for key in ('compute','graphics')), ('unavailable process query', path)
    assert meta['steps'] == quality['steps'] == int(train[-1]['iteration']) == 30000, path
    assert [int(row['iteration']) for row in train] == [1]+list(range(100,30001,100)), path
    assert meta['final_points'] == quality['points'], path
    assert meta['dsl'] == quality['dsl'] and meta['arch'] == quality['arch'], path
    assert len(quality['views']) == len({row['view'] for row in quality['views']}), path
    assert all(row['test_views'] == len(quality['views']) for row in meta['ssim']), path
    assert len(meta['ssim']) == 6, path
    for row in train:
        assert math.isfinite(float(row['loss'])), (path, row)
    finite([meta, quality, steps, edits])
    resources = meta.get('runtime', {}).get('forge_resources')
    if resources:
        assert resources['release_errors'] == resources['inflight'] == resources['retiring'] == 0, path
    ordinary = [row for row in steps if row['iteration'] > 15000
                and row['iteration'] % 100 == 99 and not row['includes_eval']]
    milestones = {int(k):v for k,v in meta['timestamps'].items()}
    assert 15001 in milestones and 30000 in milestones, path
    tail = [row['device_used_bytes'] for row in monitor['samples']
            if milestones[15001] <= row['monotonic'] <= milestones[30000]]
    training_memory = [row for row in memory if row['phase'] == 'training']
    early_tail = [row['device_used_bytes'] for row in monitor['samples']
                  if milestones[16000] <= row['monotonic'] <= milestones[17000]]
    late_tail = [row['device_used_bytes'] for row in monitor['samples']
                 if milestones[29000] <= row['monotonic'] <= milestones[30000]]
    summary = dict(scene=meta['scene'], dsl=meta['dsl'], arch=meta['arch'],
                   train_compute_s=meta['phases']['train_compute_s'],
                   loop_wall_s=meta['phases']['loop_wall_s'],
                   monitored_process_s=meta.get('monitored_process_s'),
                   first_ms=meta['phases']['first_ms'],
                   init_and_load_s=meta['phases']['init_and_load_s'],
                   ordinary_tail_mean_ms=statistics.mean(r['gpu_ms'] for r in ordinary),
                   ordinary_tail_median_ms=statistics.median(r['gpu_ms'] for r in ordinary),
                   densification_total_ms=sum(r['gpu_ms'] for r in edits),
                   densification_mean_ms=statistics.mean(r['gpu_ms'] for r in edits),
                   nvml_process_peak_bytes=max(r['device_used_bytes'] for r in monitor['samples']),
                   nvml_tail_median_bytes=statistics.median(tail),
                   nvml_tail_min_bytes=min(tail), nvml_tail_max_bytes=max(tail),
                   nvml_tail_window_delta_bytes=statistics.median(late_tail)-statistics.median(early_tail),
                   torch_peak_allocated_bytes=meta['torch_peak_allocated'],
                   torch_peak_reserved_bytes=meta['torch_peak_reserved'],
                   final_points=meta['final_points'],
                   quality_png8=quality['mean']['png8'], quality_float=quality['mean']['float'],
                   training_psnr=quality['training_psnr'], heldout_views=len(quality['views']))
    columns = ['monotonic','device_used_bytes','sm_mhz','mem_mhz','temperature']
    files = [path/name for name in ('standard_metrics.json','memory.csv','training_metrics.csv',
                                   'eval_metrics.csv','step_samples.json','densification.json','quality_ssim.json')]
    files += [quality_path, monitor_path, quality_path.with_name(quality_path.stem+'-monitor.json')]
    curves = dict(train=train, memory=training_memory, complete_step_samples=steps,
                  densification=edits, nvml_columns=columns,
                  nvml_samples=[[r[k] for k in columns] for r in monitor['samples']])
    return dict(summary=summary, metadata=meta, quality=quality, curves=curves,
                final_model=validate_saved_model(path, quality) if validate_model else None,
                sources={str(file):sha256(file) for file in files},
                gpu_exclusive=dict(train_foreign=monitor['foreign'],quality_foreign=quality_monitor['foreign']))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--historical', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    entries = read_json(args.manifest)
    runs = {Path(entry['run']).name:summarize(entry, validate_model=True) for entry in entries}
    scenes = {}
    for tag, run in runs.items():
        meta = run['metadata']
        scene = scenes.setdefault(meta['scene'], {})
        key = meta['dsl']+'_'+meta['arch']
        assert key not in scene, (meta['scene'], key)
        scene[key] = tag
    comparisons = {}
    for scene, tags in scenes.items():
        if not {'forge_cuda','forge_vulkan'} <= tags.keys():
            continue
        a, b = (runs[tags[key]] for key in ('forge_cuda','forge_vulkan'))
        matched = [runs[tag]['metadata'] for tag in tags.values()]
        assert len({row['input_ply_sha256'] for row in matched}) == 1, scene
        assert len({row['device']['uuid'] for row in matched}) == 1, scene
        # The output directory is the only trainer argument that should vary.
        configurations = []
        for row in matched:
            arguments = list(row['args'])
            output = arguments.index('-m')
            del arguments[output:output+2]
            configurations.append(arguments)
        assert all(row == configurations[0] for row in configurations), scene
        assert a['summary']['heldout_views'] == b['summary']['heldout_views'], scene
        qa, qb = a['summary']['quality_png8'], b['summary']['quality_png8']
        pa, pb = ({int(row['iteration']):float(row['psnr']) for row in run['metadata']['eval']
                   if row['split']=='test'} for run in (a,b))
        sa, sb = ({row['iteration']:row['ssim'] for row in run['metadata']['ssim']} for run in (a,b))
        expected = set(range(5000,30001,5000))
        assert pa.keys() == pb.keys() == sa.keys() == sb.keys() == expected, scene
        comparisons[scene] = dict(input_ply_match=True, device_match=True,
            matched_current_backends=sorted(tags), trainer_arguments_match=True,
            max_heldout_psnr_curve_difference_db=max(abs(pa[i]-pb[i]) for i in expected),
            max_heldout_ssim_curve_difference=max(abs(sa[i]-sb[i]) for i in expected),
            vulkan_over_cuda_train_time=b['summary']['train_compute_s']/a['summary']['train_compute_s'],
            vulkan_minus_cuda_nvml_tail_bytes=b['summary']['nvml_tail_median_bytes']-a['summary']['nvml_tail_median_bytes'],
            vulkan_minus_cuda_quality={key:qb[key]-qa[key] for key in qa},
            final_points_relative_difference=b['summary']['final_points']/a['summary']['final_points']-1)
    result = dict(scope='Standard 3DGS 30000 steps, one RTX 5090, Python 3.14; independent trajectories.',
                  timing='train_compute is training-body wall time including host dispatch and ordinary logging, not summed GPU kernel time. It excludes evaluation, model/checkpoint saves and final log drain; first step and init are separate.',
                  memory='NVML whole-device used sampled about every 120 ms. CUDA total-minus-free double-counts shared mappings on this driver. Torch excludes Forge native allocations.',
                  correctness='Same-input operator oracles and same-final-model cross-backend evaluation establish numerical agreement. Independent training endpoints are not bitwise or statistical equivalence proofs.',
                  historical_scope='Archived native CUDA and Warp endpoints have different versions, camera residency and timing instrumentation; not matched current speed or physical-memory rankings.',
                  runs=runs, comparisons=comparisons, historical=read_json(args.historical),
                  historical_source=dict(path=str(args.historical),sha256=sha256(args.historical)))
    finite(result)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result, separators=(',',':'), ensure_ascii=False)+'\n')
    print(json.dumps({tag:run['summary'] for tag,run in runs.items()},indent=2))


if __name__ == '__main__':
    main()
