"""Queue remaining CPU experiments behind the three-thread tree job."""
import argparse,json,subprocess,sys,time,re
from pathlib import Path
ROOT=Path(__file__).resolve().parent

def run(script,args,log):
    with (ROOT/'results'/log).open('w') as handle:
        result=subprocess.run([sys.executable,'-u',str(ROOT/script),*args],cwd=ROOT,stdout=handle,stderr=subprocess.STDOUT)
    if result.returncode:raise RuntimeError(f'{script} failed; see {log}')

def main():
    p=argparse.ArgumentParser();p.add_argument('--max-interaction-minutes',type=float,default=125);a=p.parse_args()
    while not (ROOT/'results/aggregate_lgbm_metrics.csv').exists():time.sleep(5)
    print('Tree baseline finished; extra experiments begin.',flush=True)
    run('prepare_ground_neighbors.py',[],'prepare_ground.log')
    run('train_attention.py',['--kind','own_nn','--threads','3','--epochs','6'],'own_nn.log')
    run('train_attention.py',['--kind','interaction_nn','--threads','3','--epochs','6','--benchmark','50'],'interaction_benchmark.log')
    text=(ROOT/'results/interaction_benchmark.log').read_text()
    m=re.search(r'BENCHMARK steps=(\d+) seconds=([0-9.]+)',text)
    if not m:raise RuntimeError('Missing interaction benchmark timing')
    seconds_per_step=float(m.group(2))/int(m.group(1))
    steps_per_epoch=1700
    # Choose only by CPU budget, without looking at held-out performance.
    choices=[6,4,3,2,1]
    epochs=next((e for e in choices if e*6*steps_per_epoch*seconds_per_step*1.25<a.max_interaction_minutes*60),1)
    metadata={'interaction_epochs':epochs,'benchmark_seconds_per_step':seconds_per_step,
              'budget_minutes':a.max_interaction_minutes,'epoch_selection_uses_validation':False}
    (ROOT/'results/extra_config.json').write_text(json.dumps(metadata,indent=2))
    print('interaction config',metadata,flush=True)
    run('train_attention.py',['--kind','interaction_nn','--threads','3','--epochs',str(epochs)],'interaction_nn.log')
    print('All extra experiments complete.',flush=True)

if __name__=='__main__':main()
