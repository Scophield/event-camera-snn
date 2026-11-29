"""Reconstruct pilot analysis from checkpoint-selected predictions.

Figure contract (quantitative grids): characterize accuracy across binning and
retention; use a paired difference heatmap and activity diagnostics to test
whether resolution effects co-occur with finite-spike proxies; show validation
learning and static-control accuracy. No causal claim is made from correlations.
Plots use editable vector text, PDF/SVG plus 300-dpi PNG. All estimates and their
units/denominators are retained in machine-readable tables. Python backend only.

Run: D:\\anaconda3\\python.exe analyze_results.py [--root PATH] [--dataset LABEL]
The default is strict: a partial grid is an error, not an apparently complete study.
"""
import argparse, csv, hashlib, json, platform, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

SEEDS=(11,22,33); BINS=(5,10,20,40,80); RET=(1.,.5,.25)
MODES=('fixed','leak_only','physical','integral_rate','integral_literal','resample')
READOUTS=('fixed20','mean_updates','bias_free')
COLORS={'fixed':'#4e5967','leak_only':'#428b9b','physical':'#285b74',
        'integral_rate':'#a86c39','integral_literal':'#ab6868','resample':'#77669a'}
LABELS={'fixed':'Fixed','leak_only':'Leak only','physical':'Leak + reset',
        'integral_rate':'Integral rate','integral_literal':'Integral literal','resample':'Resample'}
plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','DejaVu Sans'],
 'font.size':8,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.7,
 'svg.fonttype':'none','pdf.fonttype':42,'legend.frameon':False,'savefig.facecolor':'white'})

def nll(logits,y):
    z=logits.astype(np.float64); m=z.max(axis=1)
    return float(np.mean(m+np.log(np.exp(z-m[:,None]).sum(axis=1))-z[np.arange(len(y)),y]))

def save_csv(path, rows):
    if not rows: return
    keys=list(rows[0]);
    with path.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys); w.writeheader(); w.writerows(rows)

def savefig(fig,path):
    for ext in ('pdf','svg','png'): fig.savefig(str(path)+'.'+ext,dpi=300,bbox_inches='tight')
    plt.close(fig)

def mean_sd(vals):
    return float(np.mean(vals)),float(np.std(vals,ddof=1)) if len(vals)>1 else None

def clustered_bootstrap(V,cluster_ids,repetitions,rng):
    """Resample entire clusters, preserving pooled-record weighting."""
    clusters,inverse=np.unique(cluster_ids,return_inverse=True); n_clusters=len(clusters)
    if n_clusters<2: raise ValueError('At least two clusters are needed for a cluster bootstrap')
    sizes=np.bincount(inverse).astype(np.float32)
    sums=np.stack([V[inverse==i].sum(axis=0) for i in range(n_clusters)])
    boot=np.empty((repetitions,V.shape[1]),dtype=np.float32)
    for start in range(0,repetitions,32):
        stop=min(start+32,repetitions)
        weights=np.stack([np.bincount(rng.randint(0,n_clusters,size=n_clusters),minlength=n_clusters)
                          for _ in range(start,stop)]).astype(np.float32)
        boot[start:stop]=(weights@sums)/(weights@sizes)[:,None]
    return boot,clusters,sizes

def checked_cnn_oracle(path,labels,logits,bias,retention):
    with np.load(path,allow_pickle=False) as z:
        saved=z['logits'].astype(np.float64); oracle_labels=z['labels'].astype(np.int64)
    if saved.shape!=logits.shape or not np.array_equal(oracle_labels,labels) or not np.isfinite(saved).all():
        raise ValueError(f'CNN oracle shape, labels or finite values mismatch {path}')
    # Match the evaluation writer's float32 arithmetic before checking absolute error.
    l32=logits.astype(np.float32); b32=bias.astype(np.float32)
    expected=((l32-b32)/retention+b32).astype(np.float64)
    if not np.allclose(saved,expected,atol=2e-5,rtol=0):
        raise ValueError(f'CNN oracle compensation mismatch {path}')
    return saved

def contrast_model_counts(model,reference):
    cross=reference.startswith(('snn_','ann_','cnn_')) and not reference.startswith(model+'_')
    return {'n_architectures':2 if cross else 1,'n_models_per_architecture':3,
            'n_fixed_models_total':6 if cross else 3,'n_seed_pairs':3}

def main():
    p=argparse.ArgumentParser(); p.add_argument('--root',type=Path,default=Path(__file__).resolve().parent)
    p.add_argument('--dataset',default='N-MNIST'); p.add_argument('--bootstrap',type=int,default=2000)
    p.add_argument('--bootstrap-seed',type=int,default=20261110)
    p.add_argument('--test-n',type=int,default=10000); p.add_argument('--train-n',type=int,default=54001)
    p.add_argument('--val-n',type=int,default=5999); p.add_argument('--epochs',type=int,default=40)
    p.add_argument('--include-cnn',action='store_true',help='Require and include the three spatial count-CNN runs')
    cluster=p.add_mutually_exclusive_group()
    cluster.add_argument('--cluster-manifest',type=Path,help='Packed split manifest with test subject/index/label records')
    cluster.add_argument('--cluster-labels',type=Path,help='One subject ID per test record, in saved prediction order')
    a=p.parse_args(); root=a.root.resolve()
    if 'gesture' in a.dataset.lower() and not (a.cluster_manifest or a.cluster_labels):
        raise ValueError('Gesture analysis requires subject cluster IDs')
    dest=root/'results'/'aggregate'; figs=root/'figures'; dest.mkdir(parents=True,exist_ok=True); figs.mkdir(exist_ok=True)
    data={}; rows=[]; labels_ref=None; input_hashes={}; histories={}; missing=[]
    for model in (('snn','ann','cnn') if a.include_cnn else ('snn','ann')):
      for seed in SEEDS:
        run=root/'results'/f'{model}_seed{seed}'; metrics=run/'evaluation'/'metrics.json'; cp=run/'best.pt'
        if not metrics.exists() or not cp.exists(): missing.append(str(metrics)); continue
        history=run/'history.json'; run_metadata=run/'run.json'
        if not history.exists() or not run_metadata.exists(): missing.append(str(history if not history.exists() else run_metadata)); continue
        histories[(model,seed)]=json.loads(history.read_text(encoding='utf-8'))
        history_rows=histories[(model,seed)]; run_info=json.loads(run_metadata.read_text(encoding='utf-8'))
        if run_info['status']!='completed' or len(history_rows)!=a.epochs: raise ValueError(f'{run.name}: incomplete training history')
        cp_obj=torch.load(cp,map_location='cpu'); bias=cp_obj['model']['readout.bias'].numpy().astype(np.float64)
        valid_model=(cp_obj['args']['model']==model if model!='cnn' else cp_obj['args']['model']=='ann' and cp_obj['args'].get('variant')=='count_cnn')
        if not valid_model or cp_obj['args']['seed']!=seed: raise ValueError(f'{run.name}: checkpoint identity mismatch')
        best_epoch=int(np.argmax([h['val_accuracy'] for h in history_rows]))+1
        if cp_obj['epoch']!=best_epoch: raise ValueError(f'{run.name}: checkpoint is not the first validation-best epoch')
        metadata=json.loads(metrics.read_text(encoding='utf-8'))
        indexed={(float(x['retention']),int(x['bins']),x['mode']):x for x in metadata}
        expected=[(r,t,m) for r in RET for t in (BINS if model=='snn' else (20,)) for m in (MODES if model=='snn' else ('fixed',))]
        metric_expected=expected+([(r,20,'oracle_retention') for r in RET] if model=='cnn' else [])
        if len(metadata)!=len(metric_expected) or set(indexed)!=set(metric_expected):
            raise ValueError(f'{run.name}: expected {len(metric_expected)} unique cells; got {len(metadata)} rows / {len(indexed)} keys')
        input_hashes[str(metrics.relative_to(root))]=hashlib.sha256(metrics.read_bytes()).hexdigest()
        input_hashes[str(cp.relative_to(root))]=hashlib.sha256(cp.read_bytes()).hexdigest()
        input_hashes[str(history.relative_to(root))]=hashlib.sha256(history.read_bytes()).hexdigest()
        input_hashes[str(run_metadata.relative_to(root))]=hashlib.sha256(run_metadata.read_bytes()).hexdigest()
        native_logits={}
        for r,t,m in expected:
            path=run/'evaluation'/f'test_p{r}_T{t}_{m}.npz'
            if not path.exists(): missing.append(str(path)); continue
            with np.load(path) as z:
                y=z['labels'].astype(np.int64); logits=z['logits'].astype(np.float64)
                stat={k:z[k].astype(np.float64) for k in ('spikes','overflow','overshoot')} if model!='cnn' else {}
            if logits.ndim!=2 or logits.shape[0]!=len(y) or len(y)!=a.test_n or any(len(x)!=len(y) for x in stat.values()): raise ValueError(f'Bad shape {path}')
            if np.any((y<0)|(y>=logits.shape[1])): raise ValueError(f'Invalid labels {path}')
            if not np.isfinite(logits).all() or any(not np.isfinite(x).all() for x in stat.values()): raise ValueError(f'Nonfinite {path}')
            if stat and (np.any((stat['overflow']<0)|(stat['overflow']>1)) or np.any(stat['spikes']<0) or np.any(stat['overshoot']<0)): raise ValueError(f'Bad diagnostics {path}')
            if model=='snn' and t==20 and m=='fixed': native_logits[r]=logits.copy()
            elif model=='snn' and (t==20 or (t>20 and m=='resample')):
                if not np.allclose(logits,native_logits[r],atol=2e-5,rtol=0): raise ValueError(f'Native/resampling logit identity failed {path}')
            if labels_ref is None: labels_ref=y
            if not np.array_equal(y,labels_ref): raise ValueError(f'Label/order mismatch {path}')
            input_hashes[str(path.relative_to(root))]=hashlib.sha256(path.read_bytes()).hexdigest()
            if model=='cnn':
                oracle_path=run/'evaluation'/f'test_p{r}_T20_oracle_retention.npz'
                if not oracle_path.exists(): missing.append(str(oracle_path)); continue
                saved_oracle=checked_cnn_oracle(oracle_path,y,logits,bias,r)
                input_hashes[str(oracle_path.relative_to(root))]=hashlib.sha256(oracle_path.read_bytes()).hexdigest()
            for readout in (READOUTS if model=='snn' else ('fixed20','oracle_retention')):
                # Resample always executes the source 20 steps. Bias-free is
                # an argmax sensitivity, so its NLL is intentionally omitted.
                if readout=='fixed20': v=logits
                elif readout=='mean_updates': v=(20/(20 if m=='resample' else t))*(logits-bias)+bias
                elif readout=='oracle_retention': v=saved_oracle if model=='cnn' else (logits-bias)/r+bias
                else: v=logits-bias
                pred=v.argmax(axis=1); correct=(pred==y).astype(np.float32)
                data[(model,seed,r,t,m,readout)]={'correct':correct,'pred':pred,'stats':stat}
                orig=indexed[(r,t,m)]
                if model=='cnn' and readout=='oracle_retention': orig=indexed[(r,t,'oracle_retention')]
                if (readout=='fixed20' or model=='cnn') and abs(float(correct.mean())-orig['accuracy'])>1e-6: raise ValueError(f'Accuracy mismatch {path}')
                classes=np.arange(logits.shape[1]); class_n=np.bincount(y,minlength=len(classes))
                if np.any(class_n==0): raise ValueError(f'Test set lacks a class {path}')
                balanced_accuracy=float(np.mean([correct[y==c].mean() for c in classes]))
                rows.append({'dataset':a.dataset,'model':model,'seed':seed,'retention':r,'bins':t,'mode':m,'readout':readout,
                    'n':len(y),'correct':int(correct.sum()),'accuracy':float(correct.mean()),
                    'balanced_accuracy':balanced_accuracy,
                    'nll':nll(v,y) if readout!='bias_free' else None,'mean_spikes':float(stat['spikes'].mean()) if stat else None,
                    'mean_overflow_fraction':float(stat['overflow'].mean()) if stat else None,'mean_overshoot':float(stat['overshoot'].mean()) if stat else None,
                    'updates':1 if model!='snn' else (20 if m=='resample' else t),
                    'selected_epoch':int(cp_obj['epoch']),'elapsed_seconds_including_preprocess_copy':orig['instrumented_forward_seconds'] if model=='cnn' else orig['elapsed_seconds']})
    if missing: raise FileNotFoundError('Incomplete evaluation; no aggregate exported. Missing: '+', '.join(missing[:8])+f' (total {len(missing)})')
    # Check structural equality in actual saved outputs, including predictions.
    for seed in SEEDS:
      for r in RET:
        native=data[('snn',seed,r,20,'fixed','fixed20')]['pred']
        for m in MODES:
            if not np.array_equal(native,data[('snn',seed,r,20,m,'fixed20')]['pred']): raise ValueError('Native policy prediction identity failed')
        for t in (40,80):
            if not np.array_equal(native,data[('snn',seed,r,t,'resample','fixed20')]['pred']): raise ValueError('Fine resampling prediction identity failed')
    # Flips against native, same seed, retention, readout, plus seed summaries.
    for row in rows:
        ref=data[(row['model'],row['seed'],row['retention'],20,'fixed',row['readout'])]['pred']
        row['flip_rate_from_native']=float(np.mean(data[(row['model'],row['seed'],row['retention'],row['bins'],row['mode'],row['readout'])]['pred']!=ref))
    metrics=('accuracy','balanced_accuracy','nll','mean_spikes','mean_overflow_fraction','mean_overshoot','flip_rate_from_native','elapsed_seconds_including_preprocess_copy')
    groups=defaultdict(list)
    for row in rows: groups[(row['model'],row['retention'],row['bins'],row['mode'],row['readout'])].append(row)
    summary=[]
    for key,group in groups.items():
        out=dict(zip(('model','retention','bins','mode','readout'),key)); out.update(dataset=a.dataset,n_records=a.test_n,n_seeds=len(group))
        for metric in metrics:
            vals=[r[metric] for r in group if r[metric] is not None]
            out[metric+'_mean'],out[metric+'_sd'] = mean_sd(vals) if vals else (None,None)
        summary.append(out)
    # Average fixed-model correctness differences per record, then resample
    # records or entire subjects. For clusters, estimate the pooled-record
    # difference, dividing by each resample's total number of records.
    contrasts=[]; vectors=[]
    for r in RET:
      for t in BINS:
       for readout in READOUTS:
        for m in MODES:
         for ref_t,ref_m,kind in [(t,'fixed','same_T_fixed'),(20,'fixed','native_T20')]:
            if t==ref_t and m==ref_m: continue
            diff=np.mean([data[('snn',s,r,t,m,readout)]['correct']-data[('snn',s,r,ref_t,ref_m,readout)]['correct'] for s in SEEDS],axis=0)
            contrasts.append({'dataset':a.dataset,'model':'snn','retention':r,'bins':t,'mode':m,'readout':readout,
                'reference':kind,'reference_bins':ref_t,'reference_mode':ref_m}); vectors.append(diff)
      diff=np.mean([data[('ann',s,r,20,'fixed','fixed20')]['correct']-data[('snn',s,r,20,'fixed','fixed20')]['correct'] for s in SEEDS],axis=0)
      contrasts.append({'dataset':a.dataset,'model':'ann','retention':r,'bins':20,'mode':'fixed','readout':'fixed20',
                        'reference':'snn_native_T20','reference_bins':20,'reference_mode':'fixed'}); vectors.append(diff)
      for reference in ('ann_uncompensated','snn_native_T20'):
        diff=np.mean([data[('ann',s,r,20,'fixed','oracle_retention')]['correct']-data[(('ann' if reference=='ann_uncompensated' else 'snn'),s,r,20,'fixed','fixed20')]['correct'] for s in SEEDS],axis=0)
        contrasts.append({'dataset':a.dataset,'model':'ann','retention':r,'bins':20,'mode':'fixed','readout':'oracle_retention',
                          'reference':reference,'reference_bins':20,'reference_mode':'fixed'}); vectors.append(diff)
      if a.include_cnn:
        comparisons=[('fixed20','snn','fixed20','snn_native_T20'),('fixed20','ann','fixed20','ann_uncompensated'),
                     ('oracle_retention','snn','fixed20','snn_native_T20'),('oracle_retention','ann','oracle_retention','ann_oracle_retention'),
                     ('oracle_retention','cnn','fixed20','cnn_uncompensated')]
        for readout,ref_model,ref_readout,reference in comparisons:
            diff=np.mean([data[('cnn',s,r,20,'fixed',readout)]['correct']-data[(ref_model,s,r,20,'fixed',ref_readout)]['correct'] for s in SEEDS],axis=0)
            contrasts.append({'dataset':a.dataset,'model':'cnn','retention':r,'bins':20,'mode':'fixed','readout':readout,
                              'reference':reference,'reference_bins':20,'reference_mode':'fixed'}); vectors.append(diff)
    V=np.stack(vectors,axis=1); rng=np.random.RandomState(a.bootstrap_seed); boot=np.empty((a.bootstrap,len(contrasts)),dtype=np.float32)
    cluster_ids=None; cluster_path=a.cluster_manifest or a.cluster_labels
    if a.cluster_manifest:
        manifest=json.loads(a.cluster_manifest.read_text(encoding='utf-8'))
        records=sorted((x for x in manifest['records'] if x['split']=='test'),key=lambda x:int(x['index']))
        if [int(x['index']) for x in records]!=list(range(len(labels_ref))): raise ValueError('Cluster manifest test indices are missing, duplicated or misaligned')
        if not np.array_equal(np.array([int(x['label']) for x in records]),labels_ref): raise ValueError('Cluster manifest labels differ from prediction order')
        cluster_ids=np.array([str(x['subject']) for x in records])
    elif a.cluster_labels:
        cluster_ids=np.load(a.cluster_labels,allow_pickle=False)
        if cluster_ids.ndim!=1 or len(cluster_ids)!=len(labels_ref): raise ValueError('Cluster labels must have one ID per record')
        if np.issubdtype(cluster_ids.dtype,np.number) and not np.isfinite(cluster_ids).all(): raise ValueError('Non-finite cluster ID')
        cluster_ids=cluster_ids.astype(str)
        if np.any(cluster_ids==''): raise ValueError('Empty cluster ID')
    n_clusters=None; cluster_sizes=None
    if cluster_ids is not None:
        boot,clusters,sizes=clustered_bootstrap(V,cluster_ids,a.bootstrap,rng); n_clusters=len(clusters)
        cluster_sizes={str(k):int(v) for k,v in zip(clusters,sizes)}
        input_hashes[str(cluster_path.resolve())]=hashlib.sha256(cluster_path.read_bytes()).hexdigest()
    else:
        for start in range(0,a.bootstrap,32):
            stop=min(start+32,a.bootstrap)
            counts=np.stack([np.bincount(rng.randint(0,len(labels_ref),size=len(labels_ref)),minlength=len(labels_ref))
                             for _ in range(start,stop)]).astype(np.float32)
            boot[start:stop]=counts@V/len(labels_ref)
    for j,row in enumerate(contrasts):
        row.update(n_records=len(labels_ref),n_clusters=n_clusters,bootstrap_unit=('subject' if n_clusters else 'record'),
                   **contrast_model_counts(row['model'],row['reference']),
                   accuracy_difference=float(V[:,j].mean()),
                   ci95_low=float(np.percentile(boot[:,j],2.5)),ci95_high=float(np.percentile(boot[:,j],97.5)),bootstrap_replicates=a.bootstrap)
    save_csv(dest/'raw_cells.csv',rows); save_csv(dest/'summary_cells.csv',summary); save_csv(dest/'paired_contrasts.csv',contrasts)
    bootstrap_unit='subject' if n_clusters else 'original test record'
    summary_doc={'dataset':a.dataset,'protocol':'Exploratory numerical audit; see dataset-specific protocol for timing',
       'grid':{'seeds':list(SEEDS),'bins':list(BINS),'retention':list(RET),'modes':list(MODES),'snn_readouts':list(READOUTS)},
       'denominators':{'train':a.train_n,'validation':a.val_n,'test':a.test_n},
       'bootstrap':{'seed':a.bootstrap_seed,'replicates':a.bootstrap,'unit':bootstrap_unit,'n_clusters':n_clusters,'cluster_sizes':cluster_sizes,'interval':'percentile 95%',
          'estimand':'pooled-record accuracy difference averaged over three fixed-model seed pairs; cross-architecture contrasts use six checkpoints, within-architecture contrasts use three; conditional on the trained models and one test set; cluster resamples use their actual record counts','multiplicity_adjustment':'none; exploratory contrasts'},
       'metric_amendment':'Balanced accuracy (unweighted mean of per-class recalls) added as a secondary descriptive metric before held-out outcomes; accuracy remains primary.',
       'readout_sensitivity':{'fixed20':'saved logits','mean_updates':'(20 / updates) * (logits - output_bias) + output_bias; resample updates=20',
          'bias_free':'argmax(logits - output_bias); no NLL reported',
          'oracle_retention':'ANN and CNN: (logits-output_bias)/retention+output_bias; positive homogeneity makes this exact for input x/retention. Oracle knows synthetic retention and is not a deployable unknown-retention correction.'},
       'limitations':['three seeds share a benchmark and are not independent datasets','single thinning draw per severity',
          'overflow and overshoot are diagnostic proxies, not measured missed spikes','elapsed time includes preprocessing/copying and collection; not energy or isolated model latency',
          'dataset-specific limits must be interpreted alongside this audit'],
       'runtime':{'command':sys.argv,'python':sys.version,'numpy':np.__version__,'torch':torch.__version__,'matplotlib':matplotlib.__version__,'platform':platform.platform()},
       'input_sha256':input_hashes,'cells':summary,'paired_contrasts':contrasts}
    (dest/'summary.json').write_text(json.dumps(summary_doc,indent=2),encoding='utf-8')
    make_figures(figs,summary,histories,contrasts,a.include_cnn,a.dataset)
    brief(dest,summary,contrasts,a,n_clusters)
    print(f'Complete: {len(rows)} raw seed/readout cells, {len(summary)} mean/SD cells, {len(contrasts)} paired contrasts; {len(labels_ref)} records')

def make_figures(figs,summary,histories,contrasts,include_cnn,dataset):
    idx={(x['model'],x['retention'],x['bins'],x['mode'],x['readout']):x for x in summary}
    # Accuracy by resolution; error bars are optimization-seed SD.
    fig,axs=plt.subplots(1,3,figsize=(7.2,2.55),sharey=True,layout='constrained')
    for ax,r in zip(axs,RET):
      for m in MODES:
        d=[idx['snn',r,t,m,'fixed20'] for t in BINS]; y=np.array([v['accuracy_mean'] for v in d])*100; e=np.array([v['accuracy_sd'] for v in d])*100
        ax.errorbar(BINS,y,yerr=e,color=COLORS[m],marker='o',ms=3,lw=1,capsize=2,label=LABELS[m])
      ann=idx['ann',r,20,'fixed','fixed20']; ax.plot([20],[ann['accuracy_mean']*100],marker='s',color='black',ms=4,label='Count ANN (T=20)')
      if include_cnn:
        cnn=idx['cnn',r,20,'fixed','fixed20']; ax.plot([20],[cnn['accuracy_mean']*100],marker='^',color='#667848',ms=4,label='Count CNN (T=20)')
      ax.set_xscale('log',base=2); ax.set_xticks(BINS); ax.set_xticklabels(BINS); ax.set_title(f'Retention {r:g}'); ax.set_xlabel('Input bins, T'); ax.grid(axis='y',alpha=.18)
    axs[0].set_ylabel('Test accuracy (%)')
    handles,legend_labels=axs[-1].get_legend_handles_labels()
    fig.legend(handles,legend_labels,fontsize=6,loc='lower center',bbox_to_anchor=(.5,-.18),ncol=4)
    fig.suptitle(f'{dataset}: resolution and event deletion',fontweight='bold',fontsize=9); savefig(fig,figs/'01_accuracy')
    # Gain compared to fixed in each T/retention, seeded means.
    fig,axs=plt.subplots(1,3,figsize=(7.2,2.7),layout='constrained',sharey=True); arrs=[]
    for r in RET:
      arr=np.array([[(idx['snn',r,t,m,'fixed20']['accuracy_mean']-idx['snn',r,t,'fixed','fixed20']['accuracy_mean'])*100 for t in BINS] for m in MODES[1:]])
      arrs.append(arr)
    vmax=max(.01,max(np.abs(x).max() for x in arrs))
    for ax,r,arr in zip(axs,RET,arrs):
      im=ax.imshow(arr,cmap='RdBu_r',norm=TwoSlopeNorm(vmin=-vmax,vcenter=0,vmax=vmax),aspect='auto')
      ax.set_xticks(range(5),BINS); ax.set_yticks(range(5),[LABELS[m] for m in MODES[1:]]); ax.set_title(f'Retention {r:g}'); ax.set_xlabel('Input bins, T')
      for i in range(5):
       for j in range(5): ax.text(j,i,f'{arr[i,j]:+.1f}',ha='center',va='center',fontsize=6,color='white' if abs(arr[i,j])>vmax*.65 else 'black')
    fig.colorbar(im,ax=axs,shrink=.8,label='Accuracy difference (percentage points)'); fig.suptitle(f'{dataset}: gain versus fixed policy',fontsize=9,fontweight='bold'); savefig(fig,figs/'02_gain')
    # Show observed cell-level diagnostic relation without claiming causality.
    fig,axs=plt.subplots(1,2,figsize=(7.0,2.7),layout='constrained')
    for m in MODES:
      d=[idx['snn',r,t,m,'fixed20'] for r in RET for t in BINS]
      axs[0].scatter([v['mean_spikes_mean'] for v in d],[v['accuracy_mean']*100 for v in d],label=LABELS[m],s=20,c=COLORS[m],alpha=.8)
      axs[1].scatter([v['mean_overflow_fraction_mean']*100 for v in d],[v['accuracy_mean']*100 for v in d],label=LABELS[m],s=20,c=COLORS[m],alpha=.8)
    axs[0].set_xlabel('Mean hidden spikes / recording'); axs[1].set_xlabel('Neuron-steps with voltage ≥ 2 (%)')
    for ax in axs: ax.set_ylabel('Test accuracy (%)'); ax.grid(alpha=.15)
    axs[1].legend(fontsize=6,ncol=2,loc='best'); fig.suptitle(f'{dataset}: activity diagnostics across all grid cells',fontsize=9,fontweight='bold'); savefig(fig,figs/'03_activity')
    fig,axs=plt.subplots(1,2,figsize=(6.4,2.5),layout='constrained')
    for model,c in ([('snn','#285b74'),('ann','#a86c39'),('cnn','#667848')] if include_cnn else [('snn','#285b74'),('ann','#a86c39')]):
      hs=[histories[(model,s)] for s in SEEDS]
      for h in hs: axs[0].plot([x['epoch'] for x in h],[100*x['val_accuracy'] for x in h],color=c,alpha=.5,lw=.9)
      axs[0].plot([],[],color=c,label=model.upper())
      ys=[idx[model,r,20,'fixed','fixed20']['accuracy_mean']*100 for r in RET]; es=[idx[model,r,20,'fixed','fixed20']['accuracy_sd']*100 for r in RET]
      axs[1].errorbar(RET,ys,yerr=es,color=c,label=model.upper(),marker='o',capsize=2)
    ys=[idx['ann',r,20,'fixed','oracle_retention']['accuracy_mean']*100 for r in RET]
    es=[idx['ann',r,20,'fixed','oracle_retention']['accuracy_sd']*100 for r in RET]
    axs[1].errorbar(RET,ys,yerr=es,color='#a86c39',linestyle='--',label='ANN oracle retention',marker='s',capsize=2)
    if include_cnn:
      ys=[idx['cnn',r,20,'fixed','oracle_retention']['accuracy_mean']*100 for r in RET]
      es=[idx['cnn',r,20,'fixed','oracle_retention']['accuracy_sd']*100 for r in RET]
      axs[1].errorbar(RET,ys,yerr=es,color='#667848',linestyle='--',label='CNN oracle retention',marker='^',capsize=2)
    axs[0].set(xlabel='Epoch',ylabel='Validation accuracy (%)'); axs[1].set(xlabel='Event retention',ylabel='Test accuracy (%)'); axs[1].set_xticks([.25,.5,1.],['0.25','0.50','1.00']); axs[0].legend(fontsize=6); axs[1].legend(fontsize=6)
    fig.suptitle(f'{dataset}: learning and static-count control',fontsize=9,fontweight='bold'); savefig(fig,figs/'04_control')

def brief(dest,summary,contrasts,args,n_clusters):
    idx={(x['model'],x['retention'],x['bins'],x['mode'],x['readout']):x for x in summary}
    lines=['# Evidence brief','', f'Exploratory audit on one fixed {args.dataset} split. All values below are observed; complete cells, seed SDs and all comparisons are in the CSV/JSON outputs.',
           '', '## Native and deletion control', '']
    for r in RET:
      sn=idx['snn',r,20,'fixed','fixed20']; an=idx['ann',r,20,'fixed','fixed20']
      c=next(x for x in contrasts if x['model']=='ann' and x['retention']==r and x['readout']=='fixed20')
      oracle=idx['ann',r,20,'fixed','oracle_retention']; oc=next(x for x in contrasts if x['model']=='ann' and x['retention']==r and x['readout']=='oracle_retention' and x['reference']=='ann_uncompensated')
      lines.append(f"- Retention {r:g}: SNN {sn['accuracy_mean']*100:.2f} ± {sn['accuracy_sd']*100:.2f}%; ANN {an['accuracy_mean']*100:.2f} ± {an['accuracy_sd']*100:.2f}%; ANN − SNN {c['accuracy_difference']*100:+.2f} pp (conditional 95% {'subject' if n_clusters else 'record'} bootstrap {c['ci95_low']*100:+.2f} to {c['ci95_high']*100:+.2f}). ANN with oracle retention compensation {oracle['accuracy_mean']*100:.2f} ± {oracle['accuracy_sd']*100:.2f}%; compensated − standard {oc['accuracy_difference']*100:+.2f} pp (95% {oc['ci95_low']*100:+.2f} to {oc['ci95_high']*100:+.2f}).")
      if args.include_cnn:
        cnn=idx['cnn',r,20,'fixed','fixed20']; cnn_oracle=idx['cnn',r,20,'fixed','oracle_retention']
        cc=next(x for x in contrasts if x['model']=='cnn' and x['retention']==r and x['readout']=='fixed20' and x['reference']=='snn_native_T20')
        lines.append(f"  Count CNN {cnn['accuracy_mean']*100:.2f} ± {cnn['accuracy_sd']*100:.2f}%; CNN − SNN {cc['accuracy_difference']*100:+.2f} pp (conditional 95% bootstrap {cc['ci95_low']*100:+.2f} to {cc['ci95_high']*100:+.2f}); oracle-compensated CNN {cnn_oracle['accuracy_mean']*100:.2f} ± {cnn_oracle['accuracy_sd']*100:.2f}%. All paired CNN contrasts are in the table.")
    grid=[x for x in contrasts if x['model']=='snn' and x['readout']=='fixed20' and x['reference']=='same_T_fixed']
    gain=np.array([x['accuracy_difference']*100 for x in grid])
    lines += ['', '## Grid-wide results', '',
      f'- Across all {len(grid)} non-self same-bin policy comparisons, accuracy differences versus fixed span {gain.min():+.2f} to {gain.max():+.2f} percentage points; {(gain>1e-5).sum()} are positive, {(gain< -1e-5).sum()} negative, and {(np.abs(gain)<=1e-5).sum()} equal within numerical precision. These are descriptive counts, not independent tests.',
      '- The full paired-contrast CSV retains all directions and confidence intervals, including negative and zero effects.']
    lines += ['', '## Complete-grid guardrails', '',
      '- Every SNN policy, bin count and retention level is represented for all three seeds. Native predictions are identical across policies; T=40/80 resampling equals native predictions structurally.',
      '- The raw table and summary include both readout sensitivity variants for every SNN cell. The bias-free variant changes argmax only; it is not a calibrated probability model. Inspect sensitivity before attributing effects to dynamics.',
      '- ANN and count-CNN oracle compensation use the known synthetic retention probability: (logits − output bias)/p + output bias. Positive homogeneity of their bias-free hidden layers makes it exactly equivalent to dividing retained counts by p. This does not recover deleted information and requires knowledge of p.',
      (f'- Paired intervals resample {n_clusters} held-out subjects as clusters, retaining all records within each sampled subject; the pooled-record estimand weights subjects by their record counts. Six or similarly few subjects limit interval reliability.' if n_clusters else f'- Paired intervals resample the same {args.test_n:,} original test records after averaging seed-level correctness differences.') + ' Intervals are conditional on three trained models per architecture and one dataset; cross-architecture comparisons involve six checkpoints. No multiple-comparison adjustment or causal claim is made.',
      '- Balanced accuracy, the unweighted mean of class recalls, was added before test outcomes as a secondary descriptive measure; accuracy remains primary. Full per-cell balanced accuracy and seed SD are in the tables.',
      '- Overflow is the fraction of neuron-steps with pre-reset voltage ≥2, and overshoot is mean positive excess above threshold. They are proxies, not direct counts of missed spikes. Elapsed time includes preprocessing and transfer, so it is not isolated model latency or energy.',
      '- A single corruption draw per severity limits generalization; event deletion changes information and rate together. Fine resampling equality follows from nested bins, and is not independent validation.',
      f'- Training: {args.train_n:,} records; validation: {args.val_n:,}; test: {args.test_n:,}.']
    if args.dataset=='N-MNIST':
      lines += ['- N-MNIST displays static digits. The fixed 320 ms test window excluded 88 of 42,036,067 events; the full original training split excluded none.']
    (dest/'evidence_brief.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')

if __name__=='__main__': main()
