"""One diagnosis-guided optimization trial, selected strictly by validation."""
import hashlib
import json
import shutil
import sys
import types
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from script import small_region_experiment as experiment

OLD=ROOT/'.local_demo/small_region_experiment'
OUT=ROOT/'.local_demo/bn_optimization'


def keep_bn_eval(module,mode=True):
    return torch.nn.Module.train(module,False)


def freeze_bn_statistics(model):
    count=0
    for name,module in model.named_modules():
        if name.startswith(experiment.MASK_PREFIXES) and isinstance(module,torch.nn.modules.batchnorm._BatchNorm):
            module.train=types.MethodType(keep_bn_eval,module)
            module.eval();count+=1
    assert count==8
    return model


def main():
    torch.set_num_threads(4);experiment.seed_all(42)
    decision=json.loads((OUT/'diagnosis.json').read_text())
    shutil.copyfile(OLD/'mask_areas.json',OUT/'mask_areas.json')
    baseline=decision['baseline']
    summaries={'baseline':baseline,**decision['restored']}
    original_loader=experiment.load_model
    experiment.OUT=OUT
    if decision['next_step']!='select_restored_candidate':
        proposed_mode=decision['next_step']
        mode='train_lower_lr_frozen_bn' if proposed_mode=='train_lower_lr' else proposed_mode
        experiment.PROTOCOL=dict(experiment.PROTOCOL)
        experiment.PROTOCOL['small_sampling_weight']=1.
        if mode=='train_lower_lr_frozen_bn':experiment.PROTOCOL['learning_rate']=1e-5
        if mode in ('train_bn_frozen','train_lower_lr_frozen_bn'):
            def loader(checkpoint=experiment.BASE):
                return freeze_bn_statistics(original_loader(checkpoint))
            experiment.load_model=loader
        else:raise ValueError(mode)
        indices=np.load(OLD/'control_indices.npy')
        assert len(indices)==33376
        protocol={**experiment.PROTOCOL,'optimization_mode':mode,
                  'sampling':'registered previous uniform-with-replacement draw list',
                  'draws':len(indices),'indices_sha256':hashlib.sha256((OLD/'control_indices.npy').read_bytes()).hexdigest(),
                  'checkpoint_sha256':hashlib.sha256(experiment.BASE.read_bytes()).hexdigest(),
                  'initial_diagnostic_branch':proposed_mode,
                  'optimization_revision':'After harmful post-hoc BN swaps, use a joint low-LR/frozen-stat candidate from baseline; this does not isolate individual causes.',
                  'bn_affine_parameters_trainable':True,'bn_statistics_frozen':True,
                  'chosen_using_test':False}
        target=OUT/'training_protocol.json'
        if target.exists():assert json.loads(target.read_text())==protocol
        else:target.write_text(json.dumps(protocol,indent=2),encoding='utf-8')
        print('GUIDED OPTIMIZATION REGISTERED',json.dumps(protocol),flush=True)
        if not (OUT/'benchmark.json').exists():
            experiment.train_arm('guided_benchmark',indices[:16],protocol,benchmark_steps=16)
        checkpoint=experiment.train_arm('optimized',indices,protocol)
        budget=json.loads((OUT/'optimized/training.json').read_text())
        assert budget['successful_optimizer_steps']==2086 and budget['amp_skips']==0
        if mode in ('train_bn_frozen','train_lower_lr_frozen_bn'):
            state=torch.load(checkpoint,map_location='cpu',weights_only=False)['model']
            original=torch.load(experiment.BASE,map_location='cpu',weights_only=False)['model']
            keys=[k for k in original if k.startswith(experiment.MASK_PREFIXES) and k.endswith(('.running_mean','.running_var','.num_batches_tracked'))]
            assert all(torch.equal(state[k],original[k]) for k in keys),'BN statistics drifted despite freeze'
            (OUT/'optimized/bn_freeze_verified.json').write_text(json.dumps({'buffers':len(keys),'unchanged':True},indent=2))
            del state,original
        experiment.load_model=original_loader
        summaries['optimized']=experiment.validate(checkpoint,'optimized')
    eligible={label:r for label,r in summaries.items() if r['overall_f1']>=baseline['overall_f1']-.005}
    selected=max(eligible,key=lambda label:eligible[label]['small_f1'])
    assert all(r['frozen_hash']==baseline['frozen_hash'] for r in summaries.values())
    result={'diagnostic_next_step':decision['next_step'],'validation':summaries,'selected_arm':selected,
            'selected_checkpoint':summaries[selected]['checkpoint'],'test_used_for_selection':False,
            'overall_f1_guard':.005}
    (OUT/'selection.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print('OPTIMIZATION SELECTION',json.dumps(result),flush=True)


if __name__=='__main__':main()
