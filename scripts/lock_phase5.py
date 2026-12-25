"""Verify phase-4 bytes and record a pre-evaluation plan without generating test data."""
from pathlib import Path
import hashlib,json,yaml
ROOT=Path(__file__).resolve().parents[1]
R=ROOT/'results'
sha=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
plan=ROOT/'configs/phase5_evaluation.yaml'
p=yaml.safe_load(plan.read_text())
assert p['paths']==10000 and p['nominal_test_seed']==2026122405
assert p['bootstrap_seed'] not in [2026122403,2026122404,2026122405]
arms={}
for arm,folder,cfgname in [('standard_ppo','phase4','phase4_ppo.yaml'),('ordered_ppo','phase4_structured','phase4_structured.yaml')]:
    config=ROOT/'configs'/cfgname;settings=yaml.safe_load(config.read_text());manifest=R/folder/'frozen_manifest.json'
    data=json.loads(manifest.read_text())
    assert data['model_count']==20 and data['test_seed_reserved']==p['nominal_test_seed']
    assert settings['final_test_paths_reserved']==p['paths'] and settings['final_test_seed_reserved']==p['nominal_test_seed']
    assert len(settings['training_seeds'])==5 and p['nominal_test_seed'] not in settings['training_seeds']
    checks=[]
    for m in data['models']:
        assert m['test_stream_used'] is False and m['config_sha256']==sha(config)
        assert m['validation_seed']!=p['nominal_test_seed']
        directory=R/folder/f"fee_{m['fee_bp']:02d}bp_seed_{m['training_seed']}"
        for name in ['selected','final']:
            assert sha(directory/f'{name}.npz')==m[f'{name}_sha256']
        checks.append({'fee_bp':m['fee_bp'],'seed':m['training_seed'],'selected_update':m['selected_update'],
                       'selected_sha256':m['selected_sha256'],'path':str((directory/'selected.npz').relative_to(ROOT))})
    assert len(checks)==20 and len({(c['fee_bp'],c['seed']) for c in checks})==20
    arms[arm]={'config':str(config.relative_to(ROOT)),'config_sha256':sha(config),'manifest_sha256':sha(manifest),'models':checks}
lock={'plan_sha256':sha(plan),'protocol_sha256':sha(ROOT/'configs/protocol.yaml'),
      'lock_scope':'Plan and all 40 selected model hashes verified before first test-shock generation',
      'arms':arms}
out=R/'phase5'/'pre_evaluation_lock.json'
encoded=json.dumps(lock,sort_keys=True,indent=2)+'\n'
if out.exists() and out.read_text()!=encoded: raise RuntimeError('existing lock differs; do not overwrite')
out.write_text(encoded)
print('Locked: 40 selected models, 32 scenario/fee pairs, independent test stream and bootstrap settings.')
