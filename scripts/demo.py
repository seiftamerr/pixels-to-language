"""Run one real CUB image through all tasks using the public command-line entry point."""
import subprocess,sys,json,os
from pathlib import Path
def main():
    out=Path('outputs/demo')
    out.mkdir(exist_ok=True,parents=True)
    items=[]
    for task,run,flags in [('classification','cls_transfer_resnet50_retrain',['--gradcam','--topk','3']),
                           ('colorization','color_unet_transfer',[]),
                           ('caption','cub_cpu_lstm_attention',['--beam-size','1'])]:
        args=['-m','src.cli','predict','--task',task,'--checkpoint',f'outputs/runs/{run}/best.pt',
              '--image','outputs/verified/bird_3000.png','--out',f'outputs/demo/{task}.png',*flags]
        result=subprocess.run([sys.executable,*args],capture_output=True,text=True,encoding='utf8',env=dict(os.environ,PYTHONUTF8='1'))
        if result.returncode:raise RuntimeError(result.stderr)
        assert (out/(task+'.png')).is_file()
        print(*args, result.stdout,flush=True)
        items.append(dict(task=task,command='python '+' '.join(args),stdout=result.stdout))
    (out/'commands.json').write_text(json.dumps(items,indent=2),encoding='utf8')
if __name__=='__main__':main()
