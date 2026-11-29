"""DVS128 Gesture specialization of the frozen N-MNIST experiment engine.

This file makes dimension, label and training-only scale changes explicit while
leaving the tested neuron and transfer implementations unchanged.
"""
import hashlib,json,pathlib,sys
import numpy as np
import torch
from torch import nn
import experiment as engine

PROJECT=pathlib.Path(__file__).resolve().parent
GESTURE_ROOT=PROJECT/'gesture'
GESTURE_DATA=PROJECT/'data'/'dvsgesture'/'processed'
RUNTIME_WRAPPER_SHA256=hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest()

def configure(inference=False):
    GESTURE_ROOT.mkdir(exist_ok=True)
    for sub in ['results','logs','figures','docs']: (GESTURE_ROOT/sub).mkdir(exist_ok=True)
    if inference:
        # Read the saved semantic configuration only. Loading a replay later
        # checks it against that checkpoint; do not scan train counts or write.
        config=json.loads((GESTURE_ROOT/'config.json').read_text(encoding='utf-8'))
        if (config.get('dataset')!='DVS128Gesture original AEDAT3' or
                config.get('input_features')!=2048 or config.get('classes')!=11 or
                config.get('source_bins')!=20 or config.get('beta')!=.8 or
                config.get('threshold')!=1. or not isinstance(config.get('input_scale'),(int,float)) or
                not np.isfinite(config['input_scale']) or config['input_scale']<=0):
            raise ValueError('Invalid saved Gesture configuration')
        scale=config['input_scale']
    else:
        arr=np.load(GESTURE_DATA/'train_counts.npy',mmap_mode='r')
        total=0
        for i in range(0,len(arr),64): total+=int(arr[i:i+64].sum(dtype=np.int64))
        target_mean_input=225346417/(54001*20*578)*.25
        scale=target_mean_input/(total/np.prod(arr.shape))
        config={'dataset':'DVS128Gesture original AEDAT3','input_features':2048,'classes':11,'source_bins':20,
                'hidden':128,'beta':.8,'threshold':1.,'input_scale':scale,'training_total_events':total,
                'training_shape':list(arr.shape),'scale_rule':'match mean scaled train-bin pixel count to the frozen N-MNIST training mean; no validation or test counts used',
                'time_unit':'fraction of full annotated segment; segment durations vary, so beta is not a fixed physical time constant across recordings',
                'wrapper_sha256':RUNTIME_WRAPPER_SHA256}
        (GESTURE_ROOT/'config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    snn_base=engine.SmallSNN; ann_base=engine.CountANN
    class GestureSNN(snn_base):
        def __init__(self,hidden=128):
            super().__init__(hidden=hidden,input_scale=scale)
            self.fc=nn.Linear(2048,hidden,bias=False); self.readout=nn.Linear(hidden,11)
    class GestureANN(ann_base):
        def __init__(self,hidden=128):
            super().__init__(hidden=hidden,input_scale=scale)
            self.fc=nn.Linear(2048,hidden,bias=False); self.readout=nn.Linear(hidden,11)
    def gesture_batch(arr,idx,bins,device):
        x=np.asarray(arr[idx],dtype=np.float32); assert x.shape[1]%bins==0
        if x.shape[1]!=bins: x=x.reshape(len(x),bins,x.shape[1]//bins,x.shape[2]).sum(2)
        return torch.from_numpy(x).to(device)
    def thin(args):
        a,labels=engine.get_counts(args.split)
        path=GESTURE_DATA/(args.split+'_keep'+str(args.retention).replace('.','p')+'.npy')
        partial=path.with_suffix('.partial.npy')
        output=np.lib.format.open_memmap(partial,mode='w+',dtype=np.uint32,shape=a.shape)
        raw=0; kept=0
        for i in range(len(labels)):
            rng=np.random.RandomState(937+i)
            assert int(a[i].max())<=np.iinfo(np.int32).max
            y=rng.binomial(np.asarray(a[i],dtype=np.int32),args.retention).astype(np.uint32)
            output[i]=y; raw+=int(a[i].sum(dtype=np.int64)); kept+=int(y.sum(dtype=np.int64))
        output.flush(); del output; partial.replace(path)
        path.with_suffix('.json').write_text(json.dumps({'status':'completed','retention':args.retention,'raw_events':raw,'retained_events':kept,'rng':'937+row_index'},indent=2))
    engine.ROOT=GESTURE_ROOT; engine.DATA=GESTURE_DATA; engine.SmallSNN=GestureSNN; engine.CountANN=GestureANN
    engine.REPLAY_DATASET='gesture'; engine.RUNTIME_WRAPPER_SHA256=RUNTIME_WRAPPER_SHA256
    engine.batch_input=gesture_batch; engine.thin=thin
    return config

if __name__=='__main__':
    # All engine options take values; locate the positional action even if an
    # option precedes it, and let the engine itself validate the full CLI.
    args=iter(sys.argv[1:]); action=None
    for item in args:
        if item.startswith('--'):
            if '=' not in item: next(args,None)
        else:
            action=item; break
    configure(inference=(action=='evaluate')); engine.main()
