"""Export comparable full-training curves; preserve phase and metric scopes."""
import argparse
import csv
import json
import os
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('runs', type=Path, nargs='+')
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--legacy', type=Path)
    ap.add_argument('--phase', help='Measurement phase shown in the figure title')
    args = ap.parse_args()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    os.environ.setdefault('MPLCONFIGDIR', str(args.output.parent/'.matplotlib'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    def csv_rows(path):
        with path.open() as f:
            return list(csv.DictReader(f))
    fig, axes = plt.subplots(4,2,figsize=(14,16),layout='constrained')
    summary = {}
    scenes = set()
    for path in args.runs:
        meta = json.loads((path/'standard_metrics.json').read_text())
        scenes.add(meta['scene'])
        label = meta['dsl'].title()+' '+meta.get('arch','cuda').upper()
        train = csv_rows(path/'training_metrics.csv')
        mem = [r for r in csv_rows(path/'memory.csv') if r['phase']=='training']
        samples = json.loads((path/'step_samples.json').read_text())
        steady = [r for r in samples if not r['includes_eval'] and r['iteration']>10 and r['iteration']%100==99]
        densify = json.loads((path/'densification.json').read_text())
        xs = [int(r['iteration']) for r in train]
        loss = np.array([float(r['loss']) for r in train])
        smoothed = [np.median(loss[max(0,i-2):min(len(loss),i+3)]) for i in range(len(loss))]
        color = axes[0,0].plot([r['iteration'] for r in steady],[r['gpu_ms'] for r in steady],label=label,alpha=.8)[0].get_color()
        axes[0,1].plot(xs,smoothed,label=label,color=color)
        it = [int(r['iteration']) for r in mem]
        axes[1,1].plot(it,[float(r['device_used_bytes'])/2**30 for r in mem],label=label,color=color)
        axes[2,0].plot(it,[float(r['torch_allocated_bytes'])/2**30 for r in mem],label=label+' allocated',color=color)
        axes[2,0].plot(it,[float(r['torch_reserved_bytes'])/2**30 for r in mem],label=label+' reserved',color=color,linestyle='--',alpha=.7)
        axes[2,1].plot(it,[int(r['points'])/1e6 for r in mem],label=label,color=color)
        ev = [r for r in meta['eval'] if r['split']=='test']
        axes[3,0].plot([int(r['iteration']) for r in ev],[float(r['psnr']) for r in ev],label=label,color=color,marker='o')
        axes[3,1].plot([r['iteration'] for r in meta['ssim']],[r['ssim'] for r in meta['ssim']],label=label,color=color,marker='o')
        monitor_path = path.with_name(path.name+'-monitor.json')
        monitor = json.loads(monitor_path.read_text()) if monitor_path.exists() else None
        if monitor:
            milestones = sorted((float(t),int(i)) for i,t in meta['timestamps'].items())
            observed = [s for s in monitor['samples'] if milestones[0][0]<=s['monotonic']<=milestones[-1][0]]
            ix = np.interp([s['monotonic'] for s in observed],[t for t,i in milestones],[i for t,i in milestones])
            axes[1,0].plot(ix,[s['device_used_bytes']/2**30 for s in observed],color=color,label=label,alpha=.8)
        tail = [r for r in steady if r['iteration']>15000]
        memory_tail = [r for r in mem if int(r['iteration'])>15000]
        summary[label] = dict(phases=meta['phases'],final_points=meta['final_points'],
            last_phase_step_median_ms=float(np.median([r['gpu_ms'] for r in tail])) if tail else None,
            last_phase_step_mean_ms=float(np.mean([r['gpu_ms'] for r in tail])) if tail else None,
            densification_gpu_total_ms=sum(r['gpu_ms'] for r in densify),
            memory_tail_device_min_bytes=min(int(r['device_used_bytes']) for r in memory_tail) if memory_tail else None,
            memory_tail_device_max_bytes=max(int(r['device_used_bytes']) for r in memory_tail) if memory_tail else None,
            final_test=ev[-1],source=str(path))
        if monitor:
            tail_begin = meta['timestamps'].get('15001', milestones[0][0])
            measured_tail = [s['device_used_bytes'] for s in observed if s['monotonic']>=tail_begin]
            summary[label].update(nvml_peak_bytes=max(s['device_used_bytes'] for s in monitor['samples']),
                                 nvml_tail_median_bytes=float(np.median(measured_tail)))
    if args.legacy:
        legacy = csv_rows(args.legacy/'memory.csv')
        x = [int(r['iteration']) for r in legacy]
        axes[1,1].plot(x,[float(r['device_used_mib'])/1024 for r in legacy],'k--',label='Legacy Forge CUDA',alpha=.55)
        axes[2,1].plot(x,[int(r['points'])/1e6 for r in legacy],'k--',label='Legacy Forge CUDA',alpha=.55)
        ev = [r for r in csv_rows(args.legacy/'eval_metrics.csv') if r['split']=='test']
        axes[3,0].plot([int(r['iteration']) for r in ev],[float(r['psnr']) for r in ev],'k--o',label='Legacy Forge CUDA',alpha=.55)
    titles = [('Completed ordinary step samples','ms'),('Training loss: 5-sample median','L1 + DSSIM'),
              ('NVML used memory; iteration interpolated from milestones','GiB'),
              ('CUDA total-minus-free; shared mappings counted twice here','GiB'),
              ('Torch allocator; excludes Forge native storage','GiB'),('Dynamic point count','million'),
              ('Held-out PSNR: trainer convention','dB'),('Held-out SSIM','SSIM')]
    for ax,(title,unit) in zip(axes.flat,titles):
        ax.set(title=title,xlabel='Iteration',ylabel=unit)
        ax.axvline(15000,color='grey',linestyle=':',alpha=.5)
        ax.grid(alpha=.2)
        ax.legend(fontsize=8)
    assert len(scenes) == 1, ('Use one scene per figure', scenes)
    title = f'{next(iter(scenes)).title()} | Full standard 3DGS training | single RTX 5090 | Python 3.14'
    fig.suptitle(title + ('\n' + args.phase if args.phase else ''))
    fig.savefig(args.output,dpi=160)
    plt.close(fig)
    args.output.with_suffix('.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(args.output)


if __name__=='__main__':
    main()
