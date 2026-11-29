"""Run every predeclared test condition after training and code checks pass."""
import json,pathlib,subprocess,sys,time
ROOT=pathlib.Path(__file__).resolve().parent
records=[]
for p in [.5,.25]:
    target=ROOT/'data'/'processed'/('test_keep'+str(p).replace('.','p')+'.npy')
    try: cache=json.loads(target.with_suffix('.json').read_text(encoding='utf-8'))
    except (FileNotFoundError,json.JSONDecodeError): cache={}
    if not (target.exists() and cache.get('status')=='completed' and cache.get('retention')==p):
        cmd=[sys.executable,'-u',str(ROOT/'experiment.py'),'thin','--retention',str(p),'--split','test']
        result=subprocess.run(cmd,cwd=ROOT)
        if result.returncode: raise SystemExit(result.returncode)
for model in ['snn','ann']:
    for seed in [11,22,33]:
        name=f'{model}_seed{seed}'
        training=json.loads((ROOT/'results'/name/'run.json').read_text(encoding='utf-8'))
        assert training['status']=='completed'
        cmd=[sys.executable,'-u',str(ROOT/'experiment.py'),'evaluate','--run',name,'--device','cuda','--threads','1','--batch','128']
        record={'run':name,'command':cmd,'start_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'status':'running'}
        records.append(record); (ROOT/'results'/'evaluation_suite.json').write_text(json.dumps(records,indent=2),encoding='utf-8')
        print(json.dumps(record),flush=True); start=time.time()
        with (ROOT/'logs'/(name+'_evaluation.log')).open('w',encoding='utf-8') as stream:
            result=subprocess.run(cmd,stdout=stream,stderr=subprocess.STDOUT,cwd=ROOT)
        record.update(status='completed' if result.returncode==0 else 'failed',exit_code=result.returncode,seconds=time.time()-start)
        (ROOT/'results'/'evaluation_suite.json').write_text(json.dumps(records,indent=2),encoding='utf-8'); print(json.dumps(record),flush=True)
        if result.returncode: raise SystemExit(result.returncode)
