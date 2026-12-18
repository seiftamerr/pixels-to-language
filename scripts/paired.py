"""Paired external benchmarks on one reproducibly sampled RGB photo per CUB test species."""
from pathlib import Path
import argparse, hashlib, json, random
import numpy as np
import torch
from src.utils import save_json

OUT=Path('outputs/paired')
RUN=Path('outputs/runs')

def sample(labels, excluded):
    rng=random.Random(20)
    groups={}
    for i,label in enumerate(labels):
        if i not in excluded:
            groups.setdefault(str(label),[]).append(i)
    return [rng.choice(groups[k]) for k in sorted(groups)]

def digest(path,expected):
    with path.open('rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!=expected:
            raise ValueError(f'Invalid SHA256 for {path}')

def load():
    from datasets import load_dataset
    ds=load_dataset('Multimodal-Fatima/CUB_test',split='test')
    labels=list(ds['label'])
    excluded=json.loads(Path('outputs/verified/data_audit.json').read_text())['test']['gray']
    indices=sample(labels,excluded)
    assert len(indices)==len({labels[i] for i in indices})==200
    save_json(indices,OUT/'indices.json')
    return ds,indices

@torch.inference_mode()
def color(path):
    import cv2
    from src.tasks.colorization import load_model,ColorizationMeter
    from src.data.colorization import ColorizationDataset
    from src.data.colorization import colorization_transform
    from src.data.color import l_ab_to_rgb,AB_SCALE
    from torchvision.utils import save_image
    cv2.setNumThreads(2)
    weights=path/'colorization_release_v2.caffemodel'
    digest(weights,'f5af1e602646328c792e1094f9876fe9cd4c09ac46fa886e5708a1abc89137b1')
    digest(path/'pts_in_hull.npy','b5dec01315c34f43f1c8c089e84c45ae35d1838d8e77ed0e7ca930f79ffa450e')
    net=cv2.dnn.readNetFromCaffe(str(path/'colorization_deploy_v2.prototxt'),str(weights))
    centers=np.load(path/'pts_in_hull.npy').T.reshape(2,313,1,1).astype('float32')
    net.getLayer(net.getLayerId('class8_ab')).blobs=[centers]
    net.getLayer(net.getLayerId('conv8_313_rh')).blobs=[np.full((1,313),2.606,np.float32)]
    ds,idx=load()
    data=ColorizationDataset(ds,idx,colorization_transform(224,False),False)
    local,_=load_model(RUN/'color_unet_transfer/best.pt',torch.device('cpu'))
    meters={key:ColorizationMeter() for key in ['gray','eccv16','unet']}
    for i,b in enumerate(torch.utils.data.DataLoader(data,4)):
        light=b['L']
        net.setInput(light.numpy()-50.)
        ab=torch.from_numpy(net.forward('class8_ab'))
        ab=torch.nn.functional.interpolate(ab,size=(224,224),mode='bilinear',align_corners=False)/AB_SCALE
        preds=[torch.zeros_like(ab),ab,local(b['x'])]
        rgbs=[l_ab_to_rgb(light,p) for p in preds]
        for meter,p,r in zip(meters.values(),preds,rgbs):
            meter.update(r,b['rgb'],p,b['ab'],AB_SCALE)
        if i==0:
            save_image(torch.stack([*rgbs,b['rgb']],dim=1).flatten(0,1),OUT/'examples.png',nrow=4,padding=6,pad_value=1)
        if i%5==0: print('color',i,flush=True)
    result={k:m.compute() for k,m in meters.items()}
    save_json(result,OUT/'color.json')
    print(result)

@torch.inference_mode()
def caption(path, images_dir=None):
    from transformers import BlipForConditionalGeneration,BlipProcessor
    from src.data.captions import normalize_caption
    from src.evaluation.caption_metrics import caption_metrics
    digest(path/'pytorch_model.bin','d6638651a5526cc2ede56f2b5104d6851b0755816d220e5e046870430180c767')
    if images_dir is None:
        ds,idx=load()
        get_image=lambda j: ds[j]['image'].convert('RGB')
    else:
        from PIL import Image
        idx=json.loads((OUT/'indices.json').read_text())
        get_image=lambda j: Image.open(images_dir/f'{j}.png').convert('RGB')
    processor=BlipProcessor.from_pretrained(str(path),local_files_only=True)
    model=BlipForConditionalGeneration.from_pretrained(str(path),local_files_only=True,weights_only=True).eval()
    hyps=[]
    for i in range(0,len(idx),4):
        images=[get_image(j) for j in idx[i:i+4]]
        inputs=processor(images=images,return_tensors='pt')
        tokens=model.generate(**inputs,num_beams=1,max_new_tokens=27,do_sample=False)
        hyps.extend(normalize_caption(s) for s in processor.batch_decode(tokens,skip_special_tokens=True))
        if i%20==0: print('caption',i,flush=True)
    records=json.loads((RUN/'cub_cpu_lstm_attention/test_captions.json').read_text(encoding='utf8'))
    assert all(records[i]['index']==i for i in idx)
    refs=[records[i]['references'] for i in idx]
    result={'blip':caption_metrics(hyps,refs)}
    save_json([dict(index=i,caption=s) for i,s in zip(idx,hyps)],OUT/'blip.json')
    for label in ['lstm','transformer','lstm_beam3']:
        if not Path('outputs/recheck/captions',label+'.json').exists():
            continue
        generated=json.loads(Path('outputs/recheck/captions',label+'.json').read_text(encoding='utf8'))
        result[label]=caption_metrics([generated[i] for i in idx],refs)
    save_json(result,OUT/'caption.json')
    print(result)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('task',choices=['caption','color'])
    parser.add_argument('weights',type=Path)
    parser.add_argument('--images-dir',type=Path)
    args=parser.parse_args()
    if args.task=='caption':
        caption(args.weights,args.images_dir)
    else:
        color(args.weights)
