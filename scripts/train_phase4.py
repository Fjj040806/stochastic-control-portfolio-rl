"""Run only training and validation, never the reserved Phase 5 test stream."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import argparse,csv,json,time,hashlib,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import yaml
from portfolio_control.market import MarketConfig,generate_shocks
from portfolio_control.ppo import train
def main():
    p=argparse.ArgumentParser();p.add_argument('--fee',type=int,required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--structured',action='store_true');a=p.parse_args()
    config=ROOT/'configs'/('phase4_structured.yaml' if a.structured else 'phase4_ppo.yaml')
    h=yaml.safe_load(config.read_text())
    protocol=yaml.safe_load((ROOT/'configs/protocol.yaml').read_text())
    assert a.fee in h['fees_bp'] and a.seed in h['training_seeds']
    m=protocol['market'];po=protocol['portfolio'];cfg=MarketConfig(mu=m['annual_drift'],r=m['annual_risk_free_rate'],
        sigma=m['annual_volatility'],fee=a.fee/10000,gamma=protocol['utility']['risk_aversion'],
        steps=po['decisions'],horizon=po['annual_horizon'],initial_wealth=po['initial_wealth'],
        initial_weight=po['initial_risky_fraction'],action_count=protocol['dp']['action_grid_points'])
    out=ROOT/'results'/('phase4_structured' if a.structured else 'phase4')/f'fee_{a.fee:02d}bp_seed_{a.seed}';out.mkdir(parents=True,exist_ok=True)
    val=generate_shocks(cfg,h['validation_paths'],h['validation_seed'])
    t=time.perf_counter()
    log,best_step,best=train(cfg,h,a.seed,val,out,lambda step,v,sel:print(f'{a.fee:02d}bp seed={a.seed} update={step:3d} val_CEW={v:.8f} best={sel}',flush=True))
    fields=list(dict.fromkeys(k for r in log for k in r))
    with (out/'training.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(log)
    sha=lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    meta={'fee_bp':a.fee,'training_seed':a.seed,'validation_seed':h['validation_seed'],'validation_paths':len(val),
          'selected_update':best_step,'selected_validation_cew':best,'transitions':log[-1]['env_steps'],
          'seconds':time.perf_counter()-t,'selected_sha256':sha(out/'selected.npz'),'final_sha256':sha(out/'final.npz'),
          'config_sha256':sha(config),'test_stream_used':False}
    (out/'manifest.json').write_text(json.dumps(meta,indent=2))
    print(json.dumps(meta),flush=True)
if __name__=='__main__':main()
