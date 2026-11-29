import argparse,json,os,pathlib,subprocess,sys,time
R=pathlib.Path(__file__).resolve().parent
p=argparse.ArgumentParser();p.add_argument('--dataset',choices=['nmnist','gesture'],default='nmnist');a=p.parse_args()
root=R if a.dataset=='nmnist' else R/'gesture';records=[]
for action in ['train','evaluate']:
    for seed in [11,22,33]:
        cmd=[sys.executable,'-u',str(R/'count_cnn.py'),'--dataset',a.dataset,'--action',action,'--seed',str(seed),'--device','cpu','--threads','2']
        row={'action':action,'seed':seed,'command':cmd,'status':'running','start_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())};records.append(row)
        (root/'results'/'cnn_suite.json').write_text(json.dumps(records,indent=2),encoding='utf-8');print(json.dumps(row),flush=True);start=time.time()
        env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']=''
        with (root/'logs'/f'cnn_seed{seed}_{action}.log').open('w',encoding='utf-8') as f: result=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,cwd=R,env=env)
        row.update(status='completed' if result.returncode==0 else 'failed',exit_code=result.returncode,seconds=time.time()-start)
        (root/'results'/'cnn_suite.json').write_text(json.dumps(records,indent=2),encoding='utf-8');print(json.dumps(row),flush=True)
        if result.returncode: raise SystemExit(result.returncode)
