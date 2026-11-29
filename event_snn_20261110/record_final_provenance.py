"""Record explicit replay constants and final-source hashes without rewriting run records."""
import hashlib,json,pathlib,time

R=pathlib.Path(__file__).resolve().parent
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

sources=['experiment.py','gesture_experiment.py','count_cnn.py','prepare_data.py',
         'gesture_prepare.py','gesture_pack.py','analyze_results.py','run_cnn.py',
         'replay_checkpoint.py','annotate_checkpoints.py','validate_native_replay.py','run_replay_validation.py',
         'posthoc_snn_gain.py','posthoc_gain_stats.py','figures/05_posthoc_oracle.py','make_reproduction_workspace.py']
gesture=json.loads((R/'gesture'/'config.json').read_text(encoding='utf-8'))
datasets={
    'nmnist':{'root':R,'input_features':578,'spatial_side':17,'classes':10,'input_scale':.25,
              'source_bins':20,'beta':.8,'threshold':1.,'hidden':128,'epochs':40,
              'core_batch':128,'cnn_batch':64,'train_samples':54001},
    'gesture':{'root':R/'gesture','input_features':2048,'spatial_side':32,'classes':11,
               'input_scale':gesture['input_scale'],'source_bins':20,'beta':.8,'threshold':1.,
               'hidden':128,'epochs':200,'core_batch':64,'cnn_batch':64,'train_samples':1020}}
records=[];posthoc=[]
for name,c in datasets.items():
    root=c.pop('root')
    marker=root/'results'/'posthoc_snn_gain'/'COMPLETED.json'
    completed=json.loads(marker.read_text(encoding='utf-8'))
    assert completed['status']=='completed' and completed['new_snn_cells']==9
    for filename,expected in completed['output_sha256'].items():
        assert digest(marker.parent/filename)==expected,'Post-hoc artifact hash mismatch: '+filename
    posthoc.append({'dataset':name,'completion_manifest_sha256':digest(marker),'new_snn_cells':9,
                    'timing':'Explicitly specified after core test inspection; fixed known-retention gain, no fitting'})
    runs=[]
    for model in ['snn','ann','cnn']:
        for seed in [11,22,33]:
            p=root/'results'/f'{model}_seed{seed}'
            info=json.loads((p/'run.json').read_text(encoding='utf-8'))
            assert info['status']=='completed',(name,model,seed)
            replay=json.loads((p/'run_replay.json').read_text(encoding='utf-8'))
            validation=json.loads((p/'native_replay_validation.json').read_text(encoding='utf-8'))
            assert validation['status']=='match_within_tolerance',(name,model,seed)
            runs.append({'model':model,'seed':seed,'run_record':str((p/'run.json').relative_to(R)),
                         'run_record_sha256':digest(p/'run.json'),'best_checkpoint_sha256':digest(p/'best.pt'),
                         'frozen_checkpoint_sha256':digest(p/'best_replay.pt'),
                         'preservation_check':replay['preservation_check'],
                         'native_prediction_replay_status':validation['status'],
                         'native_replay_max_abs_logit_difference':validation['max_abs_logit_difference'],
                         'runtime_engine_sha256':info['environment'].get('script_sha256'),
                         'batch':info['args']['batch'],'epochs':info['args']['epochs'],
                         'optimizer_steps_per_epoch':(c['train_samples']+info['args']['batch']-1)//info['args']['batch']})
    records.append({'dataset':name,'replay_constants':c,'runs':runs})
report={'recorded_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
        'scope':'Final archive source hashes, not retroactively asserted runtime hashes. Original run records and best.pt files are preserved. Evaluators use frozen constants in enriched best_replay.pt copies; retrospective reconstruction is explicit in their metadata. Native predictions were compared on the original device/batch settings (CPU thread count differs for CNN). CUDA CNN failed attempts are excluded from completed production runs.',
        'source_sha256':{p:digest(R/p) for p in sources},'gesture_config_sha256':digest(R/'gesture'/'config.json'),
        'datasets':records,'posthoc_input_gain':posthoc,'posthoc_protocol_sha256':digest(R/'POSTHOC_INPUT_GAIN.md'),
        'posthoc_execution_source_manifest_sha256':digest(R/'source_snapshots/posthoc_execution/manifest.json'),
        'posthoc_source_version_note':'The executed source is retained under source_snapshots/posthoc_execution; current script has a metadata-only fresh-checkpoint compatibility fix. Saved experiment outputs are unchanged.',
        'recurrence':'u_t=beta*u_(t-1)+W*(input_scale*counts_t)-beta*z_(t-1); z_t=1[u_t>=1]; readout=affine(sum(z)/20). Inference mapping policies are specified in archived experiment.py.',
        'fairness':'N-MNIST CNN has844updates/epoch versus422forSNN/MLP; equal40epochs are not equal optimization steps or compute. Gesture all architectures have16updates/epoch for200epochs. CPUCNN and CUDAcore training times are not a matched-device speed comparison.'}
(R/'results'/'FINAL_REPLAY_PROVENANCE.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
print(json.dumps({'completed_runs':sum(len(x['runs']) for x in records),'source_files':len(sources)}))
