"""Fetch public reference models or prepare the 200 PNG inputs in an isolated folder."""
from pathlib import Path
import argparse, hashlib, shutil, urllib.request
from .paired import load, digest

BLIP='https://huggingface.co/Salesforce/blip-image-captioning-base/resolve/82a37760796d32b1411fe092ab5d4e227313294b/'
COLOR='https://huggingface.co/chen0414/colorization_release_v2/resolve/main/'
def fetch(url,folder,filename,expected=None):
    folder.mkdir(parents=True,exist_ok=True)
    path=folder/filename
    if not path.exists():
        tmp=folder/(filename+'.partial')
        with urllib.request.urlopen(url+filename,timeout=120) as response, tmp.open('wb') as f:
            shutil.copyfileobj(response,f)
        if expected:digest(tmp,expected)
        tmp.replace(path)
    if expected:digest(path,expected)
    print(filename)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('folder',type=Path)
    parser.add_argument('--images-only',action='store_true')
    args=parser.parse_args()
    folder=args.folder
    ds,ids=load()
    (folder/'images').mkdir(exist_ok=True,parents=True)
    for i in ids:ds[i]['image'].convert('RGB').save(folder/'images'/f'{i}.png')
    if args.images_only:return
    for f in ['config.json','preprocessor_config.json','special_tokens_map.json','tokenizer.json','tokenizer_config.json','vocab.txt']:
        fetch(BLIP,folder/'blip',f)
    fetch(BLIP,folder/'blip','pytorch_model.bin','d6638651a5526cc2ede56f2b5104d6851b0755816d220e5e046870430180c767')
    fetch(COLOR,folder/'caffe','colorization_deploy_v2.prototxt','d16418cef8df4ccd703a55ae0ef3960861d5010418f77c90d0a47689998a7169')
    fetch(COLOR,folder/'caffe','colorization_release_v2.caffemodel','f5af1e602646328c792e1094f9876fe9cd4c09ac46fa886e5708a1abc89137b1')
    fetch(COLOR,folder/'caffe','pts_in_hull.npy','b5dec01315c34f43f1c8c089e84c45ae35d1838d8e77ed0e7ca930f79ffa450e')
if __name__=='__main__':main()
