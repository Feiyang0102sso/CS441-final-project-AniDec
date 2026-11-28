"""Swap only mask-module BatchNorm running buffers; evaluate validation only."""
import csv
import hashlib
import json
import shutil
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import torch
from script import small_region_experiment as experiment

OLD=ROOT/'.local_demo/small_region_experiment'
OUT=ROOT/'.local_demo/bn_optimization'
SUFFIXES=('.running_mean','.running_var','.num_batches_tracked')


def main():
    OUT.mkdir(exist_ok=True)
    shutil.copyfile(OLD/'mask_areas.json',OUT/'mask_areas.json')
    protocol={
        'diagnostic':'Restore only BatchNorm running_mean/running_var/num_batches_tracked in localization modules.',
        'affine_weights_restored':False,'threshold':.5,'seed':42,'validation_only':True,
        'selection_guard':{'small_f1':'higher than baseline','overall_f1_drop_max':.005},
        'next_step':'If a restored-stat checkpoint beats baseline and passes the guard, select it without retraining. '
                    'Otherwise run one guided full-data uniform-sampling trial: freeze BN statistics at the original '
                    'learning rate if control-stat restoration recovers >=50% of its small-F1 regression and improves '
                    'overall F1; else reduce maximum LR to 1e-5 with the original BN training mode.',
        'test_used_for_selection':False,
    }
    protocol_path=OUT/'protocol.json'
    if protocol_path.exists():assert json.loads(protocol_path.read_text())==protocol
    else:protocol_path.write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    torch.set_num_threads(4);experiment.seed_all(42)
    original=torch.load(experiment.BASE,map_location='cpu',weights_only=False)
    original_state=original['model']
    keys=[key for key in original_state if key.startswith(experiment.MASK_PREFIXES) and key.endswith(SUFFIXES)]
    assert keys and len(keys)%3==0
    print('BATCHNORM INTERVENTION',len(keys)//3,'layers;',len(keys),'buffers',flush=True)
    drift=[];checks={}
    for arm in ('control','weighted'):
        source=OLD/arm/'checkpoint-final.pth'
        state=torch.load(source,map_location='cpu',weights_only=False)['model']
        changed=[]
        for key in keys:
            before=state[key].double();reference=original_state[key].double()
            drift.append({'arm':arm,'key':key,'l2_delta':float(torch.linalg.vector_norm(before-reference)),
                          'relative_l2_delta':float(torch.linalg.vector_norm(before-reference)/(torch.linalg.vector_norm(reference)+1e-12))})
            if not torch.equal(state[key],original_state[key]):changed.append(key)
            state[key]=original_state[key].clone()
        target=OUT/(arm+'_bn_restored.pth')
        if not target.exists():
            temporary=target.with_suffix('.part')
            torch.save({'model':state,'epoch':0,'bn_intervention':{'source':str(source),'keys':keys}},temporary)
            temporary.replace(target)
        saved=torch.load(target,map_location='cpu',weights_only=False)['model']
        source_state=torch.load(source,map_location='cpu',weights_only=False)['model']
        assert all(torch.equal(saved[key],original_state[key] if key in keys else source_state[key]) for key in source_state)
        checks[arm]={'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
                     'checkpoint_sha256':hashlib.sha256(target.read_bytes()).hexdigest(),
                     'restored_buffer_count':len(keys),'changed_buffer_count':len(changed),
                     'all_other_tensors_identical':True}
        del state,saved,source_state
    with (OUT/'bn_buffer_drift.csv').open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(drift[0]));writer.writeheader();writer.writerows(drift)
    (OUT/'intervention_checks.json').write_text(json.dumps(checks,indent=2),encoding='utf-8')
    del original,original_state
    experiment.OUT=OUT
    results={}
    for arm in ('control','weighted'):
        results[arm+'_bn_restored']=experiment.validate(OUT/(arm+'_bn_restored.pth'),arm+'_bn_restored')
    baseline=json.loads((OLD/'baseline/validation.json').read_text())
    previous={arm:json.loads((OLD/arm/'validation.json').read_text()) for arm in ('control','weighted')}
    eligible={label:r for label,r in results.items() if r['small_f1']>baseline['small_f1']
              and r['overall_f1']>=baseline['overall_f1']-.005}
    recovery=(results['control_bn_restored']['small_f1']-previous['control']['small_f1'])/(baseline['small_f1']-previous['control']['small_f1'])
    bn_supported=recovery>=.5 and results['control_bn_restored']['overall_f1']>previous['control']['overall_f1']
    decision={'baseline':baseline,'previous':previous,'restored':results,
              'control_small_regression_recovery_fraction':recovery,
              'bn_statistics_explain_substantial_regression':bn_supported,
              'eligible_restored_candidates':list(eligible),
              'next_step':'select_restored_candidate' if eligible else 'train_bn_frozen' if bn_supported else 'train_lower_lr',
              'test_used_for_selection':False}
    (OUT/'diagnosis.json').write_text(json.dumps(decision,indent=2),encoding='utf-8')
    print('BATCHNORM DIAGNOSIS COMPLETE',json.dumps(decision),flush=True)


if __name__=='__main__':main()
