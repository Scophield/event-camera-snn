"""Small, meaningful scientific sentinels; no artificial accuracy results."""
import json,pathlib
import numpy as np
import torch
from experiment import SmallSNN,CountANN,seed_all
from prepare_data import read_events

torch.set_num_threads(1); seed_all(91)
fine=torch.from_numpy(np.random.RandomState(91).poisson(.3,size=(4,80,578)).astype('float32'))
native=fine.reshape(4,20,4,578).sum(2)
model=SmallSNN(); model.eval(); ann=CountANN();ann.eval(); report={}
with torch.no_grad():
    ref=model(native); ref_ann=ann(native)
    for mode in ['fixed','leak_only','physical','integral_rate','integral_literal','resample']:
        err=float((model(native,mode)-ref).abs().max()); assert err==0
        report['native_identity_'+mode]=err
    for t in [5,10,20,40,80]:
        x=fine.reshape(4,t,80//t,578).sum(2)
        assert torch.equal(x.sum((1,2)),fine.sum((1,2)))
        assert torch.allclose(ann(x),ref_ann,atol=2e-6)
        if t>=20:
            err=float((model(x,'resample')-ref).abs().max()); assert err==0
            report['resample_identity_T'+str(t)]=err
    # One sample's prediction must be independent of other batch members.
    report['batch_isolation_max_error']=float((model(native[:1])-ref[:1]).abs().max())
    assert report['batch_isolation_max_error']<2e-6
    # Verify the explicit pre-reset convention against an immediate-reset form.
    current=model.fc(native*model.input_scale); pre=torch.zeros(4,128);post=torch.zeros_like(pre);zprev=torch.zeros_like(pre);err=0.
    for k in range(20):
        pre=.8*pre+current[:,k]-.8*zprev;z=(pre>=1).float()
        immediate=.8*post+current[:,k];zi=(immediate>=1).float();post=immediate-zi
        err=max(err,float((pre-immediate).abs().max())); assert torch.equal(z,zi);zprev=z
    report['reset_equivalence_max_error']=err; assert err<2e-6
    # Exact oracle ANN gain follows positive homogeneity before output bias.
    p=.25; b=ann.readout.bias
    report['ann_oracle_identity_max_error']=float((ann(native/p)-((ann(native)-b)/p+b)).abs().max())
    assert report['ann_oracle_identity_max_error']<2e-5
# Two valid events separated by an N-MNIST overflow marker.
raw=bytes([1,2,0,0,10, 0,240,0,0,0, 2,3,128,0,12])
x,y,p,t=read_events(raw); assert t.tolist()==[10,8204] and p.tolist()==[0,1]
report['overflow_decoder_timestamps']=t.tolist(); report['status']='passed'
out=pathlib.Path(__file__).resolve().parent/'results'/'scientific_invariants.json';out.write_text(json.dumps(report,indent=2),encoding='utf-8')
print(json.dumps(report,indent=2))
