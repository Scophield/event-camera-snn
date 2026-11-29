"""Sequential optional second-dataset suite; launch after the core GPU suite."""
import json,pathlib,subprocess,sys,time
ROOT=pathlib.Path(__file__).resolve().parent; G=ROOT/'gesture'; G.mkdir(exist_ok=True)
for sub in ['results','logs']: (G/sub).mkdir(exist_ok=True)
records=[]
for action in ['train','thin','evaluate']:
    jobs=[(model,seed) for model in ['snn','ann'] for seed in [11,22,33]] if action!='thin' else [(None,.5),(None,.25)]
    for model,seed in jobs:
        name=f'{model}_seed{seed}' if model else f'thin_{seed}'
        cmd=[sys.executable,'-u',str(ROOT/'gesture_experiment.py'),action]
        if action=='thin': cmd+=['--split','test','--retention',str(seed)]
        else:
            cmd+=['--model',model,'--run',name,'--seed',str(seed),'--epochs','200','--device','cuda','--threads','1','--batch','64']
        record={'action':action,'run':name,'command':cmd,'status':'running','start_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())}
        records.append(record); (G/'results'/'suite.json').write_text(json.dumps(records,indent=2),encoding='utf-8'); print(json.dumps(record),flush=True)
        start=time.time()
        with (G/'logs'/(name+'_'+action+'.log')).open('w',encoding='utf-8') as out: result=subprocess.run(cmd,cwd=ROOT,stdout=out,stderr=subprocess.STDOUT)
        record.update(status='completed' if result.returncode==0 else 'failed',exit_code=result.returncode,seconds=time.time()-start)
        (G/'results'/'suite.json').write_text(json.dumps(records,indent=2),encoding='utf-8'); print(json.dumps(record),flush=True)
        if result.returncode: raise SystemExit(result.returncode)
