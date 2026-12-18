from .cached_tokens import enable_cache
"""CPU caption experiment using frozen spatial features, with standard CLI-compatible weights."""
from pathlib import Path
import yaml
import numpy as np
import torch
from torch.utils.data import DataLoader
from src.tasks import captioning as cap
from src.data.transforms import build_eval_transform
from src.data.captioning import collate_eval
from src.models.loading import build_encoder_from_cfg

class Features:
    def __init__(self, ds, array):
        self.ds, self.array = ds, array
    def __len__(self):
        return len(self.ds)
    def __getitem__(self, i):
        d = self.ds
        j = d.indices[i]
        x = torch.from_numpy(self.array[i].copy())
        if not d.k:
            return x, j
        refs = d.references(j)
        texts = d.rng.sample(refs, d.k) if len(refs)>=d.k else d.rng.choices(refs,k=d.k)
        return x, [torch.tensor(d.vocab.encode(c,d.max_len)) for c in texts], j

@torch.no_grad()
def extract(ds, enc, name, root, size):
    path = root / (name+'.npy')
    ds.transform = build_eval_transform(size)
    if not path.exists():
        k, ds.k = ds.k, 0
        loader = DataLoader(ds,16,collate_fn=collate_eval)
        tmp = path.with_suffix('.partial')
        pos = 0
        for batch in loader:
            x = enc.forward_map(batch['images']).flatten(2).transpose(1,2).contiguous().numpy()
            if not pos:
                arr = np.lib.format.open_memmap(tmp,mode='w+',dtype='float32',shape=(len(ds),*x.shape[1:]))
            arr[pos:pos+len(x)] = x
            pos += len(x)
            if pos%512==0: print(name,pos,len(ds),flush=True)
        del arr
        tmp.replace(path)
        ds.k = k
    return Features(ds,np.load(path,mmap_mode='r'))

def main():
    if all((Path('outputs/runs') / ('cub_cpu_'+name) / 'summary.json').exists() for name in ('lstm_attention','transformer')):
        print('Both CPU runs already completed. Use a clean copy to retrain.')
        return
    cap.seed_everything(42)
    cfg=yaml.safe_load(Path('configs/caption_lstm.yaml').read_text(encoding='utf8'))
    cfg['model'].update(freeze_encoder=True,encoder_checkpoint='outputs/runs/cls_transfer_resnet50_retrain/best.pt')
    cfg['data'].update(image_size=128,num_workers=0,batch_size=48,captions_per_image=2,max_len=26,min_freq=8)
    cfg['tracking']={'backend':'none'}
    cfg['train'].update(epochs=5,lr=0.002,amp=False,early_stopping_patience=3)
    cfg['eval']['beam_size']=1
    data=cap.build_caption_data(cfg)
    print('data', {s:len(d) for s,d in data['datasets'].items()},len(data['vocab']))
    enc,info=build_encoder_from_cfg(cfg['model'])
    enc.eval()
    import hashlib
    key=hashlib.sha256(Path(cfg['model']['encoder_checkpoint']).read_bytes())
    key.update(str((cfg['data'],[d.indices for d in data['datasets'].values()])).encode())
    cache=cap.ensure_dir(Path('outputs/features')/key.hexdigest()[:16])
    for s,d in data['datasets'].items():
        features=extract(d,enc,s,cache,128)
        data['loaders'][s]=DataLoader(features,48,shuffle=s=='train',collate_fn=data['loaders'][s].collate_fn)
    del enc
    for dec,args in [('lstm_attention',dict(embed_dim=128,hidden=192,att_dim=96,dropout=.3,att_reg=0.0)),
                     ('transformer',dict(d_model=128,n_heads=4,n_layers=2,ff_dim=384,dropout=.2))]:
        cap.seed_everything(42)
        cfg['experiment']='cub_cpu_'+dec
        cfg['model'].update(decoder=dec,decoder_args=args)
        cfg['tags']=['caption',dec,'cached']
        cfg['data']['train_transform']='center_crop'
        run=cap.ensure_dir(cap.run_dir_for(cfg))
        if (run/'summary.json').exists(): continue
        v=data['vocab']
        v.save(run/'vocab.json')
        model,info=cap.build_captioner(cfg['model'],len(v),v.pad)
        enable_cache(model)
        tracker=cap.build_tracker(cfg['tracking'],run)
        tracker.start(cfg['experiment'],cfg,tags=cfg['tags'])
        trainer=cap.CaptionTrainer(model,data['loaders'],data['datasets'],v,cfg,torch.device('cpu'),tracker,run,info)
        res=trainer.fit()
        state=torch.load(res.checkpoint,map_location='cpu',weights_only=True)
        model.load_state_dict(state['model'])
        del state
        test=data['datasets']['test']
        m,records,examples=cap.generate_for_loader(model,data['loaders']['test'],test,v,torch.device('cpu'),1,26,keep=9)
        assert len(records)==len(test)==5794
        for i,e in enumerate(examples): e['image']=test[i][0]
        cap._write_outputs(run,'test',m,records,examples,cfg['experiment'])
        cap.plots.plot_metric_curves(res.history,[('train_ce','val_loss'),('val_bleu4','val_rougeL'),('val_cider',)],run/'curves.png',dec)
        tracker.log_summary(m)
        tracker.finish()
        cap.save_json(dict(run=cfg['experiment'],decoder=dec,encoder=info,beam_size=1,n_trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),best_epoch=res.best_epoch,best_val_cider=res.best_score,test=m,checkpoint=res.checkpoint),run/'summary.json')
        print(dec,m)
        del trainer,model
if __name__=='__main__': main()
