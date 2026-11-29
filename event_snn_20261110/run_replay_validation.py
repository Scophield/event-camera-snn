"""Validate frozen checkpoints against saved native predictions without overwriting them."""
import json,os,pathlib,subprocess,sys,time
R=pathlib.Path(__file__).resolve().parent
records=[]
for dataset in ['nmnist','gesture']:
    root=R if dataset=='nmnist' else R/'gesture'
    for model in ['snn','ann','cnn']:
        for seed in [11,22,33]:
            run=root/'results'/f'{model}_seed{seed}'
            report=run/'native_replay_validation.json'
            if report.exists():
                raise FileExistsError('Do not replace an existing replay audit: '+str(report))
            device='cpu' if model=='cnn' else 'cuda'
            batch=128 if dataset=='nmnist' and model!='cnn' else 64
            cmd=[sys.executable,'-u',str(R/'validate_native_replay.py'),'--dataset',dataset,
                 '--model',model,'--seed',str(seed),'--run',str(run),'--device',device,
                 '--batch',str(batch),'--rtol','0']
            env=os.environ.copy()
            if device=='cpu':env['CUDA_VISIBLE_DEVICES']=''
            start=time.time()
            with (root/'logs'/f'{model}_seed{seed}_native_replay.log').open('w',encoding='utf-8') as f:
                result=subprocess.run(cmd,cwd=R,env=env,stdout=f,stderr=subprocess.STDOUT)
            item={'dataset':dataset,'model':model,'seed':seed,'command':cmd,'exit_code':result.returncode,
                  'seconds':time.time()-start,'report':str(report.relative_to(R))}
            if result.returncode==0:
                audit=json.loads(report.read_text(encoding='utf-8'))
                item.update({k:audit[k] for k in ['status','max_abs_logit_difference','labels_differ','predictions_differ','logit_values_outside_tolerance']})
            else:item['status']='execution_failed'
            records.append(item)
            (R/'results'/'native_replay_suite.json').write_text(json.dumps(records,indent=2),encoding='utf-8')
            print(json.dumps({k:v for k,v in item.items() if k not in ('command','report')}),flush=True)
if len(records)!=18 or any(x['status']!='match_within_tolerance' for x in records):
    raise SystemExit('Replay discrepancies require review; original predictions are unchanged.')
