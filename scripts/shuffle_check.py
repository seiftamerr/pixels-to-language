"""Diagnostic only. Fix the language distribution and break the image pairing."""
from collections import Counter
from pathlib import Path
import json,random
from src.evaluation.caption_metrics import caption_metrics
from src.utils import save_json

def main():
    out=Path('outputs/recheck/captions')
    records=json.loads(Path('outputs/runs/cub_cpu_lstm_attention/test_captions.json').read_text(encoding='utf8'))
    refs=[r['references'] for r in records]
    order=list(range(len(refs)))
    random.Random(20).shuffle(order)
    diagnostic={}
    for key in ('lstm','lstm_beam3','transformer'):
        texts=json.loads((out/(key+'.json')).read_text(encoding='utf8'))
        assert len(texts)==len(refs)==5794
        shuffled=caption_metrics([texts[i] for i in order],refs)
        diagnostic[key]={'shuffled':shuffled,'distinct':len(set(texts)),'top':Counter(texts).most_common(3)}
        print(key,shuffled,flush=True)
    save_json(diagnostic,out/'shuffle.json')
if __name__=='__main__':main()
