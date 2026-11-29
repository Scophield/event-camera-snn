"""Targeted data-QA sentinels; no label-dependent model selection."""
import hashlib,json,pathlib,zipfile
import numpy as np
from prepare_data import read_events
R=pathlib.Path(__file__).resolve().parent; D=R/'data'/'processed'
manifest=json.loads((D/'split_manifest.json').read_text(encoding='utf-8'))
report={'split_sizes':{s:len(manifest[s]) for s in ['train','val','test']},'train_val_intersection':len(set(manifest['train'])&set(manifest['val'])),'test_exclusions':[],'nonmonotonic_records':[]}
with zipfile.ZipFile(R/'data'/'test.zip') as z:
    for n in manifest['test']:
        x,y,p,t=read_events(z.read(n))
        if np.any(np.diff(t)<0): report['nonmonotonic_records'].append(n)
        bad=(x>=34)|(y>=34)|(t<0)|(t>=320000)
        if bad.any(): report['test_exclusions'].append({'record':n,'events':int(bad.sum()),'max_timestamp_us':int(t.max()),'total_events':len(t)})
arr=np.load(D/'test_counts.npy',mmap_mode='r'); base=np.asarray(arr[:100],dtype=np.int64)
report['count_conservation_max_error']={str(t):int(np.abs(base.reshape(100,t,80//t,578).sum(2).sum((1,2))-base.sum((1,2))).max()) for t in [5,10,20,40,80]}
report['exclusion_total']=sum(x['events'] for x in report['test_exclusions'])
(R/'results'/'preprocessing_audit.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
print(json.dumps(report,indent=2))
