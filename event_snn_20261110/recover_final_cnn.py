"""Resume the interrupted final CNN from epoch180, then run its queued evaluations.

The original class is compiled verbatim from its AST. No active source file is
changed. Original run records, epoch180 state and logs are retained separately.
"""
import ast,hashlib,json,os,pathlib,random,shutil,subprocess,sys,time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import experiment as engine

R=pathlib.Path(__file__).resolve().parent;G=R/'gesture';D=R/'data/dvsgesture/processed'
run=G/'results/cnn_seed33'
torch.set_num_threads(2);torch.backends.cudnn.enabled=False
torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
cp=torch.load(run/'last.pt',map_location='cpu')
history=json.loads((run/'history.json').read_text(encoding='utf-8'))
assert cp['epoch']==180 and len(history)==180 and history[-1]['epoch']==180
assert cp['scheduler']['last_epoch']==180
for name in ['last.pt','history.json','run.json']:
    target=run/('interrupted_epoch180_'+name)
    if target.exists():
        assert target.read_bytes()==(run/name).read_bytes(),'Existing interruption backup differs'
    else:shutil.copy2(run/name,target)
for source in [G/'results/cnn_suite.json',R/'results/cnn_resume_queue.json']:
    target=source.with_name(source.stem+'_before_recovery.json')
    if target.exists():assert target.read_bytes()==source.read_bytes(),'Existing queue backup differs'
    else:shutil.copy2(source,target)
source=R/'count_cnn.py';tree=ast.parse(source.read_text(encoding='utf-8'))
node=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='CountCNN')
config=json.loads((G/'config.json').read_text(encoding='utf-8'))
namespace={'nn':nn,'F':F,'torch':torch,'side':32,'classes':11,'scale':config['input_scale']}
exec(compile(ast.Module(body=[node],type_ignores=[]),str(source),'exec'),namespace)
model=namespace['CountCNN'](128)
model.load_state_dict(cp['model'])
opt=torch.optim.Adam(model.parameters(),lr=.003,weight_decay=1e-4)
scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=200,eta_min=.0003)
opt.load_state_dict(cp['optimizer']);scheduler.load_state_dict(cp['scheduler'])
np.random.set_state(cp['numpy_rng']);torch.set_rng_state(cp['torch_rng']);random.setstate(cp['python_rng'])
if cp['cuda_rng'] is not None and torch.cuda.is_available():torch.cuda.set_rng_state_all(cp['cuda_rng'])
tr=np.load(D/'train_counts.npy',mmap_mode='r');yl=np.load(D/'train_labels.npy')
va=np.load(D/'val_counts.npy',mmap_mode='r');yv=np.load(D/'val_labels.npy')
def batch_input(arr,idx,bins,device):
    x=np.asarray(arr[idx],dtype=np.float32)
    assert x.shape[1]%bins==0
    if x.shape[1]!=bins:x=x.reshape(len(x),bins,x.shape[1]//bins,x.shape[2]).sum(2)
    return torch.from_numpy(x).to(device)
engine.batch_input=batch_input
best=cp['best_val'];start=time.perf_counter()
resume={'reason':'Executor session disappeared; no owned research Python process remained and no model exception was logged',
        'from_completed_epoch':180,'target_epochs':200,'started_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
        'class_source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
        'resume_script_sha256':hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest(),
        'restored':'model, Adam optimizer, cosine scheduler, NumPy/Python/CPU torch RNG; CUDA RNG restored when available (CPU model)',
        'configuration':'Original CPU2threads, batch64, source class/scale, loss, clipping and optimizer settings unchanged'}
(run/'resume_metadata.json').write_text(json.dumps(resume,indent=2),encoding='utf-8')
for epoch in range(180,200):
    model.train();order=np.random.permutation(len(yl));loss_sum=0.;correct=0;st=time.perf_counter()
    for j in range(0,len(yl),64):
        ids=order[j:j+64];x=batch_input(tr,ids,20,'cpu');y=torch.from_numpy(yl[ids])
        opt.zero_grad(set_to_none=True);logits=model(x);loss=F.cross_entropy(logits,y);loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
        loss_sum+=loss.item()*len(ids);correct+=(logits.argmax(1)==y).sum().item()
    val,_,_=engine.infer(model,va,yv,20,'cpu',64)
    row={'epoch':epoch+1,'train_loss':loss_sum/len(yl),'train_accuracy':correct/len(yl),
         'val_accuracy':val['accuracy'],'val_nll':val['nll'],'lr':opt.param_groups[0]['lr'],'seconds':time.perf_counter()-st}
    history.append(row);print(json.dumps({'run':'cnn_seed33','resumed':True,**row}),flush=True)
    scheduler.step()
    checkpoint={'model':model.state_dict(),'optimizer':opt.state_dict(),'scheduler':scheduler.state_dict(),
                'epoch':epoch+1,'args':cp['args'],'numpy_rng':np.random.get_state(),'torch_rng':torch.get_rng_state(),
                'python_rng':random.getstate(),'cuda_rng':torch.cuda.get_rng_state_all() if torch.cuda.is_available() else cp['cuda_rng'],
                'best_val':max(best,val['accuracy'])}
    torch.save(checkpoint,run/'last.pt')
    if val['accuracy']>best:best=val['accuracy'];torch.save(checkpoint,run/'best.pt')
    (run/'history.json').write_text(json.dumps(history,indent=2),encoding='utf-8')
resume.update(completed_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),resume_wall_seconds=time.perf_counter()-start,
              status='completed',best_val_accuracy=best)
(run/'resume_metadata.json').write_text(json.dumps(resume,indent=2),encoding='utf-8')
info=json.loads((run/'run.json').read_text(encoding='utf-8'))
info.update(status='completed',best_val_accuracy=best,elapsed_seconds=sum(x['seconds'] for x in history),
            elapsed_seconds_scope='Sum of measured epoch work; interruption and checkpoint-write overhead excluded',resume=resume)
(run/'run.json').write_text(json.dumps(info,indent=2),encoding='utf-8')
records=json.loads((G/'results/cnn_suite.json').read_text(encoding='utf-8'))
assert len(records)==3 and records[-1]['seed']==33 and records[-1]['action']=='train'
records[-1].update(status='completed',exit_code=0,seconds=info['elapsed_seconds'],seconds_scope=info['elapsed_seconds_scope'],resumed_from_epoch=180)
for seed in [11,22,33]:
    cmd=[sys.executable,'-u',str(R/'count_cnn.py'),'--dataset','gesture','--action','evaluate','--seed',str(seed),'--device','cpu','--threads','2']
    row={'action':'evaluate','seed':seed,'command':cmd,'status':'running','start_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())};records.append(row)
    (G/'results/cnn_suite.json').write_text(json.dumps(records,indent=2),encoding='utf-8');st=time.time()
    with (G/'logs'/f'cnn_seed{seed}_evaluate.log').open('w',encoding='utf-8') as f:
        result=subprocess.run(cmd,cwd=R,stdout=f,stderr=subprocess.STDOUT)
    row.update(status='completed' if result.returncode==0 else 'failed',exit_code=result.returncode,seconds=time.time()-st)
    (G/'results/cnn_suite.json').write_text(json.dumps(records,indent=2),encoding='utf-8');print(json.dumps(row),flush=True)
    if result.returncode:raise SystemExit(result.returncode)
queue=json.loads((R/'results/cnn_resume_queue.json').read_text(encoding='utf-8'))
queue[-1].update(status='completed',exit_code=0,recovery='Gesture seed33 continued from saved epoch180; original coordinator disappeared',
                 completed_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
(R/'results/cnn_resume_queue.json').write_text(json.dumps(queue,indent=2),encoding='utf-8')
