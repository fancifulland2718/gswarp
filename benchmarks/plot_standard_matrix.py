"""Plot current matched measurements; historical endpoints remain in the JSON."""
import argparse
import json
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    os.environ.setdefault('MPLCONFIGDIR', str(args.output.parent/'.matplotlib'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    import numpy as np
    results = json.loads(args.results.read_text())
    lookup = {(r['summary']['scene'], r['summary']['dsl'], r['summary']['arch']):r['summary']
              for r in results['runs'].values()}
    scenes = list(results['comparisons'])
    y = np.arange(len(scenes))
    fig, axes = plt.subplots(2, 3, figsize=(18, max(9, len(scenes)*.8)), layout='constrained')
    for offset, dsl, arch, color in [(-.23,'forge','cuda','tab:blue'),
                                    (0,'forge','vulkan','tab:orange'),
                                    (.23,'warp','cuda','tab:green')]:
        rows = [lookup.get((scene,dsl,arch)) for scene in scenes]
        for ax, key, scale in [(axes[0,0],'train_compute_s',1),
                               (axes[0,1],'nvml_tail_median_bytes',2**30),
                               (axes[0,2],'first_ms',1)]:
            values = [r[key]/scale if r else np.nan for r in rows]
            ax.barh(y+offset, values, height=.22, color=color, label=f'{dsl.title()} {arch.upper()}')
    for ax, metric in zip(axes[1], ('psnr','ssim','lpips')):
        values = [results['comparisons'][scene]['vulkan_minus_cuda_quality'][metric] for scene in scenes]
        ax.barh(y, values, color='tab:orange', height=.55)
        ax.axvline(0, color='black', linewidth=.8)
        ax.set_title(f'PNG8 {metric.upper()}: Vulkan minus CUDA')
        ax.set_xlabel('dB' if metric=='psnr' else 'Difference')
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        if metric != 'psnr':
            ax.ticklabel_format(axis='x', style='sci', scilimits=(0,0), useMathText=True)
    for ax,title,unit in zip(axes[0],
            ('Training-body wall time; excludes evaluation / saves','NVML used: median after 15k steps','First step; existing disk cache retained'),
            ('seconds','GiB','ms')):
        ax.set_title(title)
        ax.set_xlabel(unit)
    axes[0,0].legend(fontsize=8)
    for ax in axes.flat:
        ax.set_yticks(y,scenes)
        ax.invert_yaxis()
        ax.grid(axis='x',alpha=.2)
        ax.set_axisbelow(True)
    warp_scenes = sum((scene, 'warp', 'cuda') in lookup for scene in scenes)
    title = ('Standard 3DGS, 30,000 steps | RTX 5090 | Python 3.14\n'
             f'Independent training trajectories; matched Warp scene count: {warp_scenes}')
    if results.get('measurement_phase'):
        title += '\n' + results['measurement_phase']
    fig.suptitle(title)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(args.output,dpi=160)
    print(args.output)


if __name__ == '__main__':
    main()
