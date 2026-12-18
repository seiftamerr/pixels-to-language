from .cached_tokens import enable_cache
"""Re-encode every real test image, then compare greedy decoding with width-three search."""
import os
import json
from pathlib import Path
import torch
from src.tasks import captioning as cap
from src.models.captioner import Captioner
from src.utils import save_json

@torch.inference_mode()
def main():
    names = ['cub_cpu_lstm_attention','cub_cpu_transformer']
    root = Path('outputs/runs')
    out = Path('outputs/recheck/captions')
    out.mkdir(parents=True,exist_ok=True)
    models = [cap.load_model(root/n/'best.pt',torch.device('cpu')) for n in names]
    first,cfg,v = models[0]
    for model,config,vocab in models:
        enable_cache(model)
        assert vocab.itos==v.itos and config['data']==cfg['data']
        for key,value in model.encoder.state_dict().items():
            assert torch.equal(value,first.encoder.state_dict()[key])
    cfg['data'].update(batch_size=16,num_workers=0)
    data=cap.build_caption_data(cfg,vocab=v)
    test=data['datasets']['test']
    assert test.indices==list(range(5794))
    refs=[test.references(i) for i in test.indices]
    predictions={key:[] for key in ('lstm','transformer','lstm_beam3')}
    for i,batch in enumerate(data['loaders']['test']):
        features=Captioner.encode(first,batch['images'])
        for label,model,beam in [('lstm',first,1),('transformer',models[1][0],1),('lstm_beam3',first,3)]:
            tokens=model.beam_search(features,v.sos,v.eos,beam,26)
            predictions[label].extend(v.decode(s) for s in tokens.tolist())
        if i%20==0: print(i,len(predictions['lstm']),flush=True)
    scores={}
    for j,(key,hyps) in enumerate(predictions.items()):
        assert len(hyps)==5794
        scores[key]=cap.caption_metrics(hyps,refs)
        if j<2:
            archived=json.loads((root/names[j]/'test_captions.json').read_text(encoding='utf8'))
            assert [r['references'] for r in archived]==refs
            scores[key]['matches']=sum(a==b['generated'] for a,b in zip(hyps,archived))
        save_json(hyps,out/(key+'.json'))
        print(key,scores[key],flush=True)
    save_json(scores,out/'metrics.json')
if __name__=='__main__':main()
