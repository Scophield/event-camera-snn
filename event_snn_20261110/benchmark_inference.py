"""Measured warm CPU model-call timing, explicitly excluding event processing."""
import argparse,json,pathlib,platform,time
import numpy as np
import torch
import experiment as engine
import replay_checkpoint as replay

ROOT=pathlib.Path(__file__).resolve().parent
p=argparse.ArgumentParser();p.add_argument('--dataset',choices=['nmnist','gesture'],default='nmnist');p.add_argument('--repeats',type=int,default=200);p.add_argument('--out',type=pathlib.Path);args=p.parse_args()
if args.repeats < 1: p.error('--repeats must be positive')
if args.dataset=='gesture':
    import gesture_experiment
    gesture_experiment.configure(inference=True)
torch.set_num_threads(1);arr,labels=engine.get_counts('val');inputs=engine.batch_input(arr,slice(0,128),20,'cpu')
records=[]
for kind in ['snn','ann','cnn']:
    for seed in [11,22,33]:
        cp=replay.load_for_evaluation(engine.ROOT/'results'/f'{kind}_seed{seed}',ROOT,
                                      expected_dataset=args.dataset,expected_model=kind,expected_seed=seed)
        model=replay.rebuild_model(cp,device='cpu').eval()
        times=[]
        with torch.inference_mode():
            for i in range(30): model(inputs[i:i+1])
            for i in range(args.repeats):
                x=inputs[i%128:i%128+1];start=time.perf_counter_ns();model(x);times.append((time.perf_counter_ns()-start)/1e6)
        records.append({'model':kind,'seed':seed,'batch':1,'source_bins':20,'repeats':args.repeats,'warmups':30,
                        'median_ms':float(np.median(times)),'p05_ms':float(np.percentile(times,5)),
                        'p95_ms':float(np.percentile(times,95)),'mean_ms':float(np.mean(times)),'all_times_ms':times})
report={'dataset':args.dataset,'torch':torch.__version__,'platform':platform.platform(),'threads':1,
        'measurement':'warm CPU dense-PyTorch model calls on pre-binned validation input; no gradients; excludes event decoding, binning, transfer and input selection; no host isolation or energy measurement; repeats measure timing jitter, not independent dataset samples',
        'utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'records':records}
destination=args.out or engine.ROOT/'results'/'cpu_inference_timing_replay.json'
with destination.open('x',encoding='utf-8') as out: json.dump(report,out,indent=2)
print(json.dumps([{k:v for k,v in r.items() if k!='all_times_ms'} for r in records],indent=2))
