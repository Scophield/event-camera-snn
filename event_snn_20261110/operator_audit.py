"""Input-operator audit on validation recordings, independent of model outcomes.

Checks mathematical preprocessing invariances and distinguishes retiming from
interpolation of already-binned count tensors. No model is selected or trained.
"""
import json,pathlib,zipfile
import numpy as np
import torch
from torch.nn import functional as F
from prepare_data import read_events
ROOT=pathlib.Path(__file__).resolve().parent; DATA=ROOT/'data'/'processed'
manifest=json.loads((DATA/'split_manifest.json').read_text(encoding='utf-8'))
window=320000; bins=20; records=[]

def hist(x,y,p,t,duration):
    ok=(t>=0)&(t<duration)&(x<34)&(y<34)
    ti=np.floor(t[ok]*bins/duration).astype(np.int64)
    pos=p[ok]*289+(y[ok]//2)*17+x[ok]//2
    return np.bincount(ti*578+pos,minlength=bins*578).reshape(bins,578).astype(np.float32)

with zipfile.ZipFile(ROOT/'data'/'train.zip') as z:
    for i,name in enumerate(manifest['val'][:1000]):
        x,y,p,t=read_events(z.read(name)); original=hist(x,y,p,t,window)
        total=float(original.sum())
        for alpha in [.5,2.]:
            variable=hist(x,y,p,t*alpha,window*alpha)
            fixed=hist(x,y,p,t*alpha,window)
            records.append({'record_index':i,'operator':'timestamp_scale_adapted_window','alpha':alpha,
                            'event_mass_ratio':float(variable.sum()/total),'l1_relative':float(np.abs(variable-original).sum()/total),
                            'exact_tensor_identity':bool(np.array_equal(variable,original))})
            records.append({'record_index':i,'operator':'timestamp_scale_fixed_window','alpha':alpha,
                            'event_mass_ratio':float(fixed.sum()/total),'l1_relative':float(np.abs(fixed-original).sum()/total),
                            'exact_tensor_identity':bool(np.array_equal(fixed,original))})
        # Source inspired by the reported class of post-frame compression tests;
        # T20->10 here, NOT an exact reproduction of a published T16 operator.
        a=torch.from_numpy(original.T.copy())[None]
        compressed=F.interpolate(a,size=10,mode='linear',align_corners=False)
        centered=F.pad(compressed,(5,5))[0].T.numpy()
        records.append({'record_index':i,'operator':'postbin_linear20to10_centerpad','alpha':.5,
                        'event_mass_ratio':float(centered.sum()/total),'l1_relative':float(np.abs(centered-original).sum()/total),
                        'exact_tensor_identity':bool(np.array_equal(centered,original))})
summary=[]
for name,alpha in sorted(set((r['operator'],r['alpha']) for r in records)):
    rows=[r for r in records if r['operator']==name and r['alpha']==alpha]
    summary.append({'operator':name,'alpha':alpha,'n':len(rows),
                    'event_mass_ratio_mean':float(np.mean([r['event_mass_ratio'] for r in rows])),
                    'event_mass_ratio_min':float(min(r['event_mass_ratio'] for r in rows)),
                    'event_mass_ratio_max':float(max(r['event_mass_ratio'] for r in rows)),
                    'l1_relative_mean':float(np.mean([r['l1_relative'] for r in rows])),
                    'exact_identity_n':sum(r['exact_tensor_identity'] for r in rows)})
result={'scope':'first1000validationrecords in frozen random manifest order; no labels/model outputs used',
        'source_grid_bins':20,'window_us':window,'notes':'Retiming saved timestamps is a counterfactual operator, not an independently recorded faster motion. Adaptive-window identity is a preprocessing property, not learned SNN robustness. Postbin interpolation is an illustrative T20 operator, not faithful PAFS reproduction.',
        'summary':summary,'records':records}
(ROOT/'results'/'operator_audit.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
print(json.dumps(summary,indent=2))
