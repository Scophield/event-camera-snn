import csv,hashlib,importlib.util,json,os
from pathlib import Path
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
import numpy as np,torch
here=Path(__file__).resolve().parent
pins={'SNN':('gesture_prefix_snn_20261117_run2','5092fad5a069eeb3b4169c0bab23d75f79bfeF9ec3d1b15b60d482ebf9c7bcd3','6bf849d7e20731a91b7a2bd2333997c6f99c31245169b776bcdc312e5a6a18a3'),'ReLU':('gesture_prefix_relu_control_20261117','a7bb811b371e1f49f0068db3232eee17cd73c05f4102dcbc113fce1a6a338e1d','30048d11be75950b131caa2333277044bf25cc8ca40365353f8c2e40deb68b8f')}
torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
inp=np.load(here/'tensors.npz',allow_pickle=False)['counts']
assert inp.shape==(12,3,40,2048)
summary={}
raw_logits=[]
for name,(folder,weight,source) in pins.items():
    f=here.parent/folder; w,c=f/'latest.pt',f/'train_snn.py'
    assert hashlib.sha256(w.read_bytes()).hexdigest()==weight.lower()
    assert hashlib.sha256(c.read_bytes()).hexdigest()==source
    sp=importlib.util.spec_from_file_location('model_'+name,c);m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m)
    saved=torch.load(w,map_location='cpu');net=m.Net(saved['scale']);net.load_state_dict(saved['model']);net.eval()
    with torch.inference_mode():
        values=np.stack([[net(torch.from_numpy(x.astype('float32'))[None]).detach().numpy()[0] for x in y] for y in inp])
        replay=np.stack([[net(torch.from_numpy(x.astype('float32'))[None]).detach().numpy()[0] for x in y] for y in inp])
    assert values.shape==(12,3,11) and np.isfinite(values).all() and np.array_equal(values,replay)
    raw_logits.append(values)
    p=values.argmax(2);sc=np.abs(values[:,0]-values[:,1]).mean(1);gap=np.abs(values[:,0]-values[:,2]).mean(1)
    summary[name]={'argmax_change_from_no_loss_scattered':int(np.count_nonzero(p[:,0]!=p[:,1])),'argmax_change_from_no_loss_gap':int(np.count_nonzero(p[:,0]!=p[:,2])),'different_argmax_scattered_vs_gap':int(np.count_nonzero(p[:,1]!=p[:,2])),'median_logit_abs_change_scattered':float(np.median(sc)),'median_logit_abs_change_gap':float(np.median(gap))}
    with (here/(name+'_prediction_diagnostic.csv')).open('x',newline='') as f0:
        writer=csv.writer(f0);writer.writerow(['window','baseline_argmax0based','scatter_argmax0based','gap_argmax0based','scatter_mean_abs_logit_change','gap_mean_abs_logit_change'])
        writer.writerows((i,*map(int,p[i]),float(sc[i]),float(gap[i])) for i in range(12))
with (here/'prediction_logits.npz').open('xb') as f0: np.savez_compressed(f0,snn=raw_logits[0],relu=raw_logits[1])
r={'window_count':12,'recording_count':1,'replay_bitwise_equal':True,'labels_read':False,'model':summary,'limitation':'frozen, one recording with overlapping TRAIN windows; argmax changes only, no accuracy, no latency'}
(here/'PREDICTION_DIAGNOSTIC.json').write_text(json.dumps(r,indent=2)+'\n',encoding='utf-8')
print(json.dumps(r))
