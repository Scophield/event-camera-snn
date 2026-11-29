"""Sequential, logged training suite; never evaluates the held-out test set."""
import json,pathlib,subprocess,sys,time
ROOT=pathlib.Path(__file__).resolve().parent
runs=[(model,seed) for model in ['snn','ann'] for seed in [11,22,33]]
records=[]
for model,seed in runs:
    name=f'{model}_seed{seed}'
    cmd=[sys.executable,'-u',str(ROOT/'experiment.py'),'train','--model',model,'--run',name,
         '--seed',str(seed),'--epochs','40','--device','cuda','--threads','1','--batch','128']
    logfile=ROOT/'logs'/(name+'_train.log'); start=time.time()
    record={'run':name,'command':cmd,'start_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'status':'running'}
    records.append(record); (ROOT/'results'/'training_suite.json').write_text(json.dumps(records,indent=2),encoding='utf-8')
    print(json.dumps(record),flush=True)
    with logfile.open('w',encoding='utf-8') as stream: result=subprocess.run(cmd,stdout=stream,stderr=subprocess.STDOUT,cwd=ROOT)
    record.update(status='completed' if result.returncode==0 else 'failed',exit_code=result.returncode,seconds=time.time()-start)
    (ROOT/'results'/'training_suite.json').write_text(json.dumps(records,indent=2),encoding='utf-8')
    print(json.dumps(record),flush=True)
    if result.returncode: raise SystemExit(result.returncode)
