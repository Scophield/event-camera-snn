"""Small, transparent event-SNN temporal-resolution transfer pilot.

All reporting is driven by saved per-record predictions, not hand-entered scores.
"""
import argparse, csv, hashlib, json, math, os, pathlib, platform, random, re, sys, time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import replay_checkpoint as replay

ROOT=pathlib.Path(__file__).resolve().parent
PROJECT=ROOT
DATA=ROOT/'data'/'processed'
REPLAY_DATASET='nmnist'
# Wrappers set the hashes of their executing source before invoking train.
RUNTIME_WRAPPER_SHA256=None
RUNTIME_CNN_SHA256=None

class Spike(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x):
        ctx.save_for_backward(x)
        return (x>=0).to(x.dtype)
    @staticmethod
    def backward(ctx,grad):
        x,=ctx.saved_tensors
        return grad/(1+10*x.abs()).square()

class SmallSNN(nn.Module):
    def __init__(self,hidden=128,beta=.8,source_bins=20,input_scale=.25):
        super().__init__(); self.fc=nn.Linear(578,hidden,bias=False); self.readout=nn.Linear(hidden,10)
        self.hidden=hidden; self.beta=beta; self.source_bins=source_bins; self.input_scale=input_scale
    def forward(self,x,mode='fixed',stats=False):
        # x is counts per target bin. Hidden state is PRE-reset voltage.
        target_bins=x.shape[1]; rho=self.source_bins/target_bins
        b=self.beta; reset=self.beta; gain=1.
        if mode=='resample':
            if target_bins<self.source_bins:
                k=self.source_bins//target_bins; x=x.repeat_interleave(k,dim=1)/k
            elif target_bins>self.source_bins:
                k=target_bins//self.source_bins; x=x.reshape(x.shape[0],self.source_bins,k,x.shape[2]).sum(2)
        elif mode in ('leak_only','physical','integral_rate','integral_literal'):
            b=self.beta**rho
            if mode=='physical': reset=b
            if mode.startswith('integral'):
                g=(1-b)/(1-self.beta); reset=self.beta*g
                gain=g/rho if mode=='integral_rate' else g
        elif mode!='fixed': raise ValueError(mode)
        currents=self.fc(x*self.input_scale)*gain
        u=torch.zeros((x.shape[0],self.hidden),device=x.device); z=torch.zeros_like(u); total=torch.zeros_like(u)
        overflow=torch.zeros(x.shape[0],device=x.device); overshoot=torch.zeros_like(overflow)
        for t in range(currents.shape[1]):
            u=b*u+currents[:,t]-reset*z
            z=Spike.apply(u-1.)
            total=total+z
            if stats:
                overflow=overflow+(u>=2.).float().mean(1)
                overshoot=overshoot+(u-1.).clamp_min(0).mean(1)
        # Fixed denominator avoids introducing target-T dependent output-bias changes.
        logits=self.readout(total/self.source_bins)
        if stats:
            return logits, {'spikes':total.sum(1),'overflow':overflow/currents.shape[1],
                            'overshoot':overshoot/currents.shape[1], 'features':total/self.source_bins,
                            'updates':currents.shape[1]}
        return logits

class CountANN(nn.Module):
    def __init__(self,hidden=128,source_bins=20,input_scale=.25):
        super().__init__(); self.fc=nn.Linear(578,hidden,bias=False); self.readout=nn.Linear(hidden,10)
        self.source_bins=source_bins; self.input_scale=input_scale
    def forward(self,x,mode='fixed',stats=False):
        h=F.relu(self.fc(x.sum(1)*self.input_scale/self.source_bins)); logits=self.readout(h)
        if stats: return logits,{'spikes':torch.zeros(len(x),device=x.device),'overflow':torch.zeros(len(x),device=x.device),
                               'overshoot':torch.zeros(len(x),device=x.device),'features':h,'updates':1}
        return logits

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark=False; torch.backends.cudnn.deterministic=True

def get_counts(split,retention=1.):
    name=split+'_counts.npy' if retention==1 else split+'_keep'+str(retention).replace('.','p')+'.npy'
    return np.load(DATA/name,mmap_mode='r'),np.load(DATA/(split+'_labels.npy'))

def batch_input(arr,idx,bins,device):
    x=np.asarray(arr[idx],dtype=np.float32)
    assert x.shape[1]%bins==0
    if x.shape[1]!=bins: x=x.reshape(len(x),bins,x.shape[1]//bins,578).sum(2)
    return torch.from_numpy(x).to(device)

def environment(device):
    return {'python':sys.version,'torch':torch.__version__,'numpy':np.__version__,
            'platform':platform.platform(),'device':str(device),'gpu':torch.cuda.get_device_name(0) if device=='cuda' else None,
            'threads':torch.get_num_threads(),'utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
            'script_sha256':hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest(),
            'manifest_sha256':hashlib.sha256((DATA/'split_manifest.json').read_bytes()).hexdigest() if (DATA/'split_manifest.json').exists() else None}

def replay_training_metadata(args, model, env):
    """Capture the actual model's plain attributes without reading count data."""
    kind='cnn' if getattr(args,'variant',None)=='count_cnn' else args.model
    features=int(model.side*model.side*2) if kind=='cnn' else int(model.fc.in_features)
    side=math.isqrt(features//2)
    if 2*side*side!=features: raise ValueError('Model input is not a two-polarity square')
    c={'hidden':int(model.readout.in_features),'input_features':features,
       'classes':int(model.readout.out_features),'source_bins':int(model.source_bins),
       'input_scale':float(model.input_scale),'beta':float(model.beta) if kind=='snn' else None,
       'threshold':1. if kind=='snn' else None,'spatial_side':side}
    if REPLAY_DATASET=='nmnist':
        archives={}
        for split in ('train','test'):
            record=json.loads((PROJECT/'data'/(split+'.provenance.json')).read_text(encoding='utf-8'))
            if not record.get('verified') or record.get('md5')!=record.get('expected_md5'):
                raise ValueError('N-MNIST archive provenance is not verified')
            archives[split]={k:record[k] for k in ('doi','url','bytes','md5','sha256')}
    elif REPLAY_DATASET=='gesture':
        archives={'original':{'filename':'DvsGesture.tar.gz','md5':'8a5c71fb11e24e5ca5b11866ca6c00a1',
                  'identity_evidence':'published checksum and recorded prior verification; archive not rehashed here'}}
    else: raise ValueError('Unknown replay dataset')
    identity=replay.capture_data_identity(PROJECT,REPLAY_DATASET,archives)
    return replay.capture_training_metadata(vars(args),model,REPLAY_DATASET,c,identity,PROJECT,
        runtime_engine_sha256=env['script_sha256'],runtime_wrapper_sha256=RUNTIME_WRAPPER_SHA256,
        runtime_cnn_sha256=RUNTIME_CNN_SHA256)

def replay_run_identity(run):
    """Use completed run identity and also check conventional run names."""
    info=json.loads((run/'run.json').read_text(encoding='utf-8')); args=info['args']
    kind='cnn' if args.get('variant')=='count_cnn' else args['model']; seed=int(args['seed'])
    if args.get('run')!=run.name: raise ValueError('Run name differs from recorded arguments')
    match=re.fullmatch(r'(snn|ann|cnn)_seed(\d+)',run.name)
    if match and (match.group(1)!=kind or int(match.group(2))!=seed):
        raise ValueError('Run name disagrees with recorded model or seed')
    return kind,seed

@torch.no_grad()
def infer(model,arr,labels,bins,device,batch=256,mode='fixed',collect=False):
    model.eval(); logits=[]; details={k:[] for k in ['spikes','overflow','overshoot','features']}; start=time.perf_counter()
    for j in range(0,len(labels),batch):
        x=batch_input(arr,slice(j,min(j+batch,len(labels))),bins,device)
        if collect:
            y,s=model(x,mode,True)
            for key in details: details[key].append(s[key].cpu().numpy())
        else: y=model(x,mode)
        logits.append(y.cpu().numpy())
    elapsed=time.perf_counter()-start; logits=np.concatenate(logits); pred=logits.argmax(1)
    probs=torch.from_numpy(logits).softmax(1).numpy(); nll=float(-np.log(np.maximum(probs[np.arange(len(labels)),labels],1e-30)).mean())
    metrics={'accuracy':float(np.mean(pred==labels)),'correct':int((pred==labels).sum()),'n':len(labels),
             'nll':nll,'elapsed_seconds':elapsed,'samples_per_second':len(labels)/elapsed}
    if collect: details={k:np.concatenate(v) for k,v in details.items()}
    return metrics,logits,details

def benchmark(args):
    results=[]
    for device in ['cpu','cuda']:
        if device=='cuda' and not torch.cuda.is_available(): continue
        for threads in ([1,4] if device=='cpu' else [1]):
            torch.set_num_threads(threads); seed_all(7)
            try:
                model=SmallSNN().to(device); opt=torch.optim.Adam(model.parameters(),lr=.003)
                x=torch.rand(args.batch,20,578,device=device); y=torch.randint(0,10,(args.batch,),device=device)
                for _ in range(3):
                    opt.zero_grad(); F.cross_entropy(model(x),y).backward(); opt.step()
                if device=='cuda': torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
                st=time.perf_counter()
                for _ in range(20):
                    opt.zero_grad(); F.cross_entropy(model(x),y).backward(); opt.step()
                if device=='cuda': torch.cuda.synchronize()
                record={'device':device,'threads':threads,'batch':args.batch,'seconds_per_step':(time.perf_counter()-st)/20,
                        'peak_allocated_mib':torch.cuda.max_memory_allocated()/2**20 if device=='cuda' else None}
                results.append(record); print(json.dumps(record),flush=True)
                del x,y,model,opt
                if device=='cuda': torch.cuda.empty_cache()
            except Exception as exc:
                results.append({'device':device,'error':str(exc)}); print(results[-1],flush=True)
    (ROOT/'results'/'throughput_probe.json').write_text(json.dumps(results,indent=2),encoding='utf-8')

def train(args):
    seed_all(args.seed); torch.set_num_threads(args.threads)
    model=(SmallSNN if args.model=='snn' else CountANN)(args.hidden).to(args.device)
    opt=torch.optim.Adam(model.parameters(),lr=args.lr,weight_decay=1e-4)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=args.epochs,eta_min=args.lr*.1)
    tr,yl=get_counts('train'); va,yv=get_counts('val')
    if args.limit: tr=tr[:args.limit]; yl=yl[:args.limit]
    run=ROOT/'results'/args.run; run.mkdir(exist_ok=True)
    info={'args':vars(args),'environment':environment(args.device),'parameters':sum(p.numel() for p in model.parameters()),'status':'running'}
    frozen=replay_training_metadata(args,model,info['environment']); info['replay_metadata']=frozen
    (run/'run.json').write_text(json.dumps(info,indent=2),encoding='utf-8')
    best=-1.; history=[]; start=time.perf_counter()
    for epoch in range(args.epochs):
        model.train(); order=np.random.permutation(len(yl)); loss_sum=0.; correct=0; st=time.perf_counter()
        for j in range(0,len(yl),args.batch):
            ids=order[j:j+args.batch]; x=batch_input(tr,ids,20,args.device); y=torch.from_numpy(yl[ids]).to(args.device)
            opt.zero_grad(set_to_none=True); logits=model(x); loss=F.cross_entropy(logits,y); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.); opt.step()
            loss_sum+=loss.item()*len(ids); correct+=(logits.argmax(1)==y).sum().item()
        val,_,_=infer(model,va,yv,20,args.device,args.batch)
        row={'epoch':epoch+1,'train_loss':loss_sum/len(yl),'train_accuracy':correct/len(yl),
             'val_accuracy':val['accuracy'],'val_nll':val['nll'],'lr':opt.param_groups[0]['lr'],'seconds':time.perf_counter()-st}
        history.append(row); print(json.dumps({'run':args.run,**row}),flush=True)
        scheduler.step()
        checkpoint={'model':model.state_dict(),'optimizer':opt.state_dict(),'scheduler':scheduler.state_dict(),
                    'epoch':epoch+1,'args':vars(args),'numpy_rng':np.random.get_state(),'torch_rng':torch.get_rng_state(),
                    'python_rng':random.getstate(),'cuda_rng':torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                    'best_val':max(best,val['accuracy']),'replay_metadata':frozen}
        torch.save(checkpoint,run/'last.pt')
        if val['accuracy']>best:
            best=val['accuracy']; torch.save(checkpoint,run/'best.pt')
        (run/'history.json').write_text(json.dumps(history,indent=2),encoding='utf-8')
    info.update(status='completed',best_val_accuracy=best,elapsed_seconds=time.perf_counter()-start,
                best_checkpoint_sha256=replay.sha256(run/'best.pt'))
    (run/'run.json').write_text(json.dumps(info,indent=2),encoding='utf-8')

def thin(args):
    arr,labels=get_counts(args.split); path=DATA/(args.split+'_keep'+str(args.retention).replace('.','p')+'.npy')
    partial=path.with_suffix('.partial.npy')
    out=np.lib.format.open_memmap(partial,mode='w+',dtype=np.uint16,shape=arr.shape); raw_total=0; kept_total=0
    for i in range(len(labels)):
        # Binomial allocation on the finest grid is distributionally equivalent
        # to independent Bernoulli retention for every event in each cell.
        rng=np.random.RandomState(937+i)
        # Windows RandomState.binomial expects C-long int32 counts. Values are
        # checked before the cast, preserving the same Bernoulli-event model.
        assert int(arr[i].max())<=np.iinfo(np.int32).max
        sample=rng.binomial(np.asarray(arr[i],dtype=np.int32),args.retention).astype(np.uint16)
        out[i]=sample; raw_total+=int(arr[i].sum()); kept_total+=int(sample.sum())
        if (i+1)%2000==0: print(json.dumps({'thinning':args.retention,'n':i+1}),flush=True)
    out.flush(); del out; partial.replace(path)
    (path.with_suffix('.json')).write_text(json.dumps({'status':'completed','retention':args.retention,'raw_events':raw_total,'retained_events':kept_total,'per_sample_rng_seed':'937+row_index','fine_bins':80},indent=2))

def evaluate(args):
    torch.set_num_threads(args.threads); run=ROOT/'results'/args.run; kind,seed=replay_run_identity(run)
    cp=replay.load_for_evaluation(run,PROJECT,expected_dataset=REPLAY_DATASET,expected_model=kind,expected_seed=seed)
    model=replay.rebuild_model(cp,args.device)
    modes=['fixed','leak_only','physical','integral_rate','integral_literal','resample'] if kind=='snn' else ['fixed']
    out=ROOT/'results'/args.run/'evaluation'; out.mkdir(exist_ok=True); rows=[]
    for retention in [1.,.5,.25]:
        arr,y=get_counts(args.split,retention)
        # At native resolution, modes must agree; only inference policies vary.
        reference=None
        for bins in [20,5,10,40,80]:
            for mode in modes:
                if kind!='snn' and bins!=20: continue
                key=f'{args.split}_p{retention}_T{bins}_{mode}'
                met,logits,details=infer(model,arr,y,bins,args.device,args.batch,mode,True)
                if bins==20:
                    if reference is None: reference=logits.copy()
                    else: assert np.allclose(logits,reference,atol=2e-5),f'native identity fails {mode}'
                if mode=='resample' and bins>20: assert np.allclose(logits,reference,atol=2e-5),'fine to source conservation fails'
                row={'run':args.run,'model':cp['args']['model'],'seed':cp['args']['seed'],'split':args.split,'retention':retention,
                     'bins':bins,'mode':mode,'selected_epoch':cp['epoch'],**met,'mean_spikes':float(details['spikes'].mean()),
                     'mean_overflow_fraction':float(details['overflow'].mean()),'mean_overshoot':float(details['overshoot'].mean()),
                     'flip_rate_from_native':float((logits.argmax(1)!=reference.argmax(1)).mean()),
                     'updates':1 if kind!='snn' else (20 if mode=='resample' else bins)}
                np.savez_compressed(out/(key+'.npz'),logits=logits,labels=y,spikes=details['spikes'],overflow=details['overflow'],overshoot=details['overshoot'])
                rows.append(row); print(json.dumps(row),flush=True)
                (out/'metrics.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')

def main():
    p=argparse.ArgumentParser(); p.add_argument('action',choices=['benchmark','train','thin','evaluate'])
    p.add_argument('--model',choices=['snn','ann'],default='snn'); p.add_argument('--run',default='pilot')
    p.add_argument('--seed',type=int,default=11); p.add_argument('--epochs',type=int,default=30); p.add_argument('--hidden',type=int,default=128)
    p.add_argument('--batch',type=int,default=128); p.add_argument('--lr',type=float,default=.003); p.add_argument('--device',default='cpu')
    p.add_argument('--threads',type=int,default=4); p.add_argument('--limit',type=int,default=0); p.add_argument('--split',default='test')
    p.add_argument('--retention',type=float,default=.5); args=p.parse_args()
    {'benchmark':benchmark,'train':train,'thin':thin,'evaluate':evaluate}[args.action](args)

if __name__=='__main__': main()
