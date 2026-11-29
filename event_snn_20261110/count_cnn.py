"""Additional spatially structured count-image control, specified pre-test."""
import argparse,faulthandler,hashlib,json,pathlib,sys,threading,time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import experiment as engine
import replay_checkpoint as replay

# Both full CUDA convolution attempts stalled before one epoch on this workstation.
# A synthetic native-CUDA probe passed, but the full-run cause remains unresolved.
# Production CNN controls therefore use CPU execution (the runner hides CUDA).
torch.backends.cudnn.enabled=False

R=pathlib.Path(__file__).resolve().parent
RUNTIME_CNN_SHA256=hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest()
p=argparse.ArgumentParser();p.add_argument('--dataset',choices=['nmnist','gesture'],default='nmnist');p.add_argument('--action',choices=['train','evaluate'],required=True)
p.add_argument('--seed',type=int,default=11);p.add_argument('--device',default='cpu');p.add_argument('--epochs',type=int);p.add_argument('--batch',type=int,default=64);p.add_argument('--threads',type=int,default=2);a=p.parse_args()
side=17;classes=10;scale=.25
if a.dataset=='gesture':
    import gesture_experiment
    conf=gesture_experiment.configure(inference=(a.action=='evaluate'));side=32;classes=11;scale=conf['input_scale']
engine.REPLAY_DATASET=a.dataset; engine.RUNTIME_CNN_SHA256=RUNTIME_CNN_SHA256
epochs=a.epochs or (40 if a.dataset=='nmnist' else 200)

class CountCNN(nn.Module):
    def __init__(self,hidden=128):
        super().__init__();self.side=side;self.input_scale=scale;self.source_bins=20
        self.conv1=nn.Conv2d(2,16,3,padding=1,bias=False);self.conv2=nn.Conv2d(16,32,3,padding=1,bias=False)
        self.fc=nn.Linear(32*(side//4)**2,hidden,bias=False);self.readout=nn.Linear(hidden,classes)
    def forward(self,x,mode='fixed',stats=False):
        y=x.sum(1).reshape(len(x),2,self.side,self.side)*self.input_scale/self.source_bins
        y=F.max_pool2d(F.relu(self.conv1(y)),2);y=F.max_pool2d(F.relu(self.conv2(y)),2)
        h=F.relu(self.fc(y.flatten(1)));out=self.readout(h)
        if stats:
            z=torch.zeros(len(x),device=x.device)
            return out,{'spikes':z,'overflow':z,'overshoot':z,'features':h,'updates':1}
        return out

run=f'cnn_seed{a.seed}';engine.CountANN=CountCNN
args=argparse.Namespace(action='train',model='ann',variant='count_cnn',dataset=a.dataset,run=run,seed=a.seed,epochs=epochs,
                        hidden=128,batch=a.batch,lr=.003,device=a.device,threads=a.threads,limit=0,split='test',retention=1.,cudnn_enabled=False)
torch.set_num_threads(a.threads)
if a.action=='train':
    def watch_first_epoch():
        time.sleep(90)
        if not (engine.ROOT/'results'/run/'history.json').exists():
            print('DIAGNOSTIC: first epoch has not completed after90seconds',file=sys.stderr,flush=True)
            faulthandler.dump_traceback(file=sys.stderr,all_threads=True)
    threading.Thread(target=watch_first_epoch,daemon=True).start()
    engine.train(args)
else:
    cp=replay.load_for_evaluation(engine.ROOT/'results'/run,R,
                                  expected_dataset=a.dataset,expected_model='cnn',expected_seed=a.seed)
    model=replay.rebuild_model(cp,a.device)
    dest=engine.ROOT/'results'/run/'evaluation';dest.mkdir(exist_ok=True);rows=[]
    bias=model.readout.bias.detach().cpu().numpy()
    for retention in [1.,.5,.25]:
        arr,y=engine.get_counts('test',retention);metrics,logits,_=engine.infer(model,arr,y,20,a.device,a.batch,'fixed',False)
        with torch.no_grad():
            probe=engine.batch_input(arr,slice(0,8),20,a.device)
            direct=model(probe/retention)
            analytic=(model(probe)-model.readout.bias)/retention+model.readout.bias
            oracle_error=float((direct-analytic).abs().max().item())
            assert torch.allclose(direct,analytic,atol=1e-4,rtol=1e-5),'CNN oracle gain identity failed'
        for mode in ['fixed','oracle_retention']:
            l=logits if mode=='fixed' else (logits-bias)/retention+bias
            pred=l.argmax(1);probs=torch.from_numpy(l).softmax(1).numpy()
            row={'run':run,'model':'cnn','seed':a.seed,'dataset':a.dataset,'retention':retention,'bins':20,'mode':mode,
                 'accuracy':float((pred==y).mean()),'balanced_accuracy':float(np.mean([(pred[y==c]==c).mean() for c in np.unique(y)])),
                 'nll':float(-np.log(np.maximum(probs[np.arange(len(y)),y],1e-30)).mean()),'n':len(y),'selected_epoch':cp['epoch'],
                 'parameters':sum(q.numel() for q in model.parameters()),'instrumented_forward_seconds':metrics['elapsed_seconds'],
                 'oracle_forward_check_max_abs_error':oracle_error,
                 'oracle_note':'Known retention gain is exact by positive homogeneity; no first/hidden-layer biases or normalization' if mode=='oracle_retention' else ''}
            np.savez_compressed(dest/f'test_p{retention}_T20_{mode}.npz',logits=l,labels=y)
            rows.append(row);print(json.dumps(row),flush=True)
    (dest/'metrics.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
