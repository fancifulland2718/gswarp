"""Evaluate saved models separately so perceptual networks cannot inflate training VRAM."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--trainer', type=Path, required=True)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--dsl', choices=('forge','warp'))
    parser.add_argument('--arch', choices=('cuda','vulkan'))
    args = parser.parse_args()
    run = json.loads((args.model/'standard_metrics.json').read_text())
    dsl, arch = args.dsl or run['dsl'], args.arch or run['arch']
    os.environ.update(GSWARP_DSL=dsl, GSWARP_ARCH=arch)
    output = args.output or args.model/'quality_final.json'
    output.parent.mkdir(parents=True, exist_ok=True)
    output.with_name(output.stem+'-worker-pid.txt').write_text(str(os.getpid()))
    sys.path.insert(0,str(args.trainer.resolve()))
    import torch
    import train
    from lpipsPyTorch.modules.lpips import LPIPS
    from torchvision.utils import save_image
    torch.set_num_threads(4)
    parser = argparse.ArgumentParser()
    mp, op, pp = train.ModelParams(parser),train.OptimizationParams(parser),train.PipelineParams(parser)
    parsed = parser.parse_args(run['args'])
    parsed.model_path = str(args.model.resolve())
    if parsed.white_background:
        from PIL import Image
        from utils import camera_utils
        camera = camera_utils.Camera
        def white_camera(*a,image,**kw):
            if image.mode=='RGBA':
                image=Image.alpha_composite(Image.new('RGBA',image.size,'white'),image).convert('RGB')
            return camera(*a,image=image,**kw)
        camera_utils.Camera=white_camera
    train.safe_state(True)
    model = train.GaussianModel(parsed.sh_degree)
    with torch.no_grad():
        scene = train.Scene(mp.extract(parsed),model,load_iteration=run['steps'],shuffle=False)
        evaluated_step = run['steps']
        model_source = args.model/f'point_cloud/iteration_{run["steps"]}/point_cloud.ply'
        if args.checkpoint:
            checkpoint, evaluated_step = torch.load(args.checkpoint,map_location='cpu',weights_only=False)
            model.active_sh_degree = checkpoint[0]
            for name, value in zip(('_xyz','_features_dc','_features_rest','_scaling','_rotation','_opacity'),checkpoint[1:7]):
                setattr(model,name,torch.nn.Parameter(value.detach().cuda()))
            del checkpoint
            model_source = args.checkpoint
        background = torch.ones(3,device='cuda') if parsed.white_background else torch.zeros(3,device='cuda')
        perceptual = LPIPS('vgg','0.1').cuda().eval()
        rows = []
        views = scene.getTestCameras()
        for index, camera in enumerate(views):
            image = train.render(camera,model,pp.extract(parsed),background,
                                 separate_sh=True,compute_depth=False)['render'].clamp(0,1)
            gt = camera.original_image.cuda().clamp(0,1)
            row = dict(view=camera.image_name)
            row['training_psnr'] = train.psnr(image,gt).mean().item()
            for kind,x,y in [('float',image,gt),
                             ('png8',torch.floor(image*255+.5)/255,torch.floor(gt*255+.5)/255)]:
                row[kind] = dict(psnr=train.psnr(x[None],y[None]).mean().item(),
                                 ssim=train.ssim(x[None],y[None]).item(),
                                 lpips=perceptual(x[None],y[None]).item())
            rows.append(row)
            if index in (0,len(views)//2,len(views)-1):
                save_image(torch.stack((gt,image,(image-gt).abs()*5)),
                           output.with_name(output.stem+'-'+camera.image_name+'.png'),nrow=3)
        result = dict(dsl=dsl,arch=arch,steps=evaluated_step,points=len(model.get_xyz),views=rows,
                      training_psnr=sum(r['training_psnr'] for r in rows)/len(rows),
                      mean={kind:{metric:sum(r[kind][metric] for r in rows)/len(rows)
                                  for metric in ('psnr','ssim','lpips')} for kind in ('float','png8')},
                      checkpoint_sha256=hashlib.sha256(model_source.read_bytes()).hexdigest(),
                      lpips='VGG v0.1; same 0..1 convention as the local Graphdeco metrics.py',
                      scope='Independent evaluation, excluded from training time and memory peaks')
        output.write_text(json.dumps(result,indent=2)+'\n')
        print(output,result['mean'],flush=True)


if __name__ == '__main__':
    main()
