"""Deterministic count-preserving preprocessing of the official N-MNIST splits.

No individual archive file is extracted. A split manifest records every raw name.
"""
import argparse, hashlib, json, pathlib, time, zipfile
import numpy as np

ROOT=pathlib.Path(__file__).resolve().parent

def read_events(raw):
    b=np.frombuffer(raw,dtype=np.uint8).reshape(-1,5).astype(np.int64)
    x,y=b[:,0],b[:,1]
    p=b[:,2]>>7
    t=((b[:,2]&127)<<16)|(b[:,3]<<8)|b[:,4]
    overflow=y==240
    t=t+np.cumsum(overflow)*8192
    valid=~overflow
    return x[valid],y[valid],p[valid],t[valid]

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--bins',type=int,default=80)
    ap.add_argument('--duration-us',type=int,default=320000); ap.add_argument('--train-limit',type=int,default=0)
    ap.add_argument('--split-seed',type=int,default=20261110); args=ap.parse_args()
    out=ROOT/'data'/'processed'; out.mkdir(exist_ok=True)
    train=zipfile.ZipFile(ROOT/'data'/'train.zip'); test=zipfile.ZipFile(ROOT/'data'/'test.zip')
    names_train=sorted(n for n in train.namelist() if n.lower().endswith('.bin'))
    names_test=sorted(n for n in test.namelist() if n.lower().endswith('.bin'))
    label=lambda n:int(pathlib.PurePosixPath(n).parent.name)
    rng=np.random.RandomState(args.split_seed); tr=[]; va=[]
    for c in range(10):
        names=np.array([n for n in names_train if label(n)==c]); rng.shuffle(names)
        nv=int(round(len(names)*.1)); va.extend(names[:nv].tolist())
        eligible=names[nv:]
        if args.train_limit: eligible=eligible[:args.train_limit//10]
        tr.extend(eligible.tolist())
    # Randomize order without affecting the recorded source assignments.
    rng.shuffle(tr); rng.shuffle(va)
    manifest={'config':vars(args),'official_train_count':len(names_train),'official_test_count':len(names_test),
              'train':tr,'val':va,'test':names_test,'train_bins':20,
              'notes':'validation stratified from official train; test is untouched official Test archive; training subset balanced when limit>0'}
    (out/'split_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    assert not set(tr)&set(va)
    for split,names,zf in [('train',tr,train),('val',va,train),('test',names_test,test)]:
        nbins=20 if split=='train' else args.bins
        start=time.time(); arr=np.lib.format.open_memmap(out/(split+'_counts.npy'),mode='w+',dtype=np.uint16,shape=(len(names),nbins,578))
        labels=np.array([label(n) for n in names],dtype=np.int64); np.save(out/(split+'_labels.npy'),labels)
        n_events=[]; max_t=[]; mins=[]; over=0; invalid=0; peak=0
        for i,name in enumerate(names):
            x,y,p,t=read_events(zf.read(name)); n_events.append(len(t)); max_t.append(int(t.max())); mins.append(int(t.min()))
            valid=(x<34)&(y<34)&(x>=0)&(y>=0)&(t>=0)&(t<args.duration_us)
            invalid+=int((~valid).sum()); x,y,p,t=x[valid],y[valid],p[valid],t[valid]
            tidx=t*nbins//args.duration_us
            pos=p*289+(y//2)*17+x//2
            hist=np.bincount(tidx*578+pos,minlength=nbins*578).reshape(nbins,578)
            peak=max(peak,int(hist.max())); assert hist.max()<65536
            arr[i]=hist.astype(np.uint16)
            assert int(arr[i].sum())==len(t)
            if (i+1)%2000==0: print(json.dumps({'split':split,'n':i+1,'seconds':time.time()-start}),flush=True)
        arr.flush(); del arr
        stats={'n':len(names),'bins':nbins,'label_counts':np.bincount(labels,minlength=10).tolist(),'raw_event_count':int(sum(n_events)),
               'event_count_percentiles':np.percentile(n_events,[0,25,50,75,100]).tolist(),
               'min_timestamp':min(mins),'max_timestamp':max(max_t),'excluded_events':invalid,'max_bin_pixel_count':peak,
               'elapsed_seconds':time.time()-start,'source_archive':str(zf.filename),'source_md5':json.loads(pathlib.Path(zf.filename).with_suffix('.provenance.json').read_text())['md5']}
        (out/(split+'_stats.json')).write_text(json.dumps(stats,indent=2),encoding='utf-8')
        print(json.dumps({'split':split,**stats}),flush=True)
    manifest_hash=hashlib.sha256((out/'split_manifest.json').read_bytes()).hexdigest()
    (out/'manifest.sha256').write_text(manifest_hash,encoding='ascii')

if __name__=='__main__': main()
