"""Offline checks of frozen encoder weights, cached inference and external caption scores."""
from pathlib import Path
import json,torch
from src.models.loading import encoder_from_classifier_checkpoint
from src.tasks.captioning import load_model
from src.evaluation.caption_metrics import caption_metrics
from .cached_tokens import enable_cache
def read(p): return json.loads(Path(p).read_text(encoding='utf8'))
def main():
    root=Path('outputs/runs')
    original,_=encoder_from_classifier_checkpoint(str(root/'cls_transfer_resnet50_retrain/best.pt'))
    for n in ['cub_cpu_lstm_attention','cub_cpu_transformer']:
        m,c,v=load_model(root/n/'best.pt',torch.device('cpu'))
        assert read(root/n/'config.json')['config']['model']['freeze_encoder']
        assert all(torch.equal(w,m.encoder.state_dict()[k]) for k,w in original.state_dict().items())
        m.eval()
        enable_cache(m)
        with torch.no_grad():
            x=torch.zeros(1,3,128,128)
            f=m.encode(x)
            assert torch.equal(m.beam_search(x,v.sos,v.eos,1,8),m.beam_search(f,v.sos,v.eos,1,8))
        print(n,'all encoder tensors match, zero trainable encoder parameters, cached inference verified',flush=True)
    ids=read('outputs/paired/indices.json')
    assert len(set(ids))==len(ids)==200
    rows=read(root/'cub_cpu_lstm_attention/test_captions.json')
    assert [r['index'] for r in rows]==list(range(5794))
    refs=[rows[i]['references'] for i in ids]
    blip=read('outputs/paired/blip.json')
    assert [r['index'] for r in blip]==ids
    for k,target in read('outputs/paired/caption.json').items():
        if k=='blip':pred=[r['caption'] for r in blip]
        else:
            all_preds=read('outputs/recheck/captions/'+k+'.json')
            assert len(all_preds)==5794
            pred=[all_preds[i] for i in ids]
        actual=caption_metrics(pred,refs)
        for key in ['bleu4','rougeL','cider']:
            assert abs(actual[key]-target[key])<1e-6,(k,key,actual[key],target[key])
        print(k,'200 matched captions verified',flush=True)
if __name__=='__main__':main()
