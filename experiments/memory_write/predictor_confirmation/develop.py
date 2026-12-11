"""New scene-grouped causal single-write predictor, followed by conditional confirmation.

Rows are generated from paired physical rollouts; only information available at
the selected measurement update is fed to the network. See protocol.json.
"""
import argparse, hashlib, itertools, json, os, sys, time, traceback
from datetime import datetime, timezone
from pathlib import Path
os.environ.update(OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
ORIGINAL=ROOT/'double_integrator'
sys.path.insert(0,str(ORIGINAL))
import run as pipeline
import pilot_engine as engine

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(path, obj):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf-8')
    os.replace(tmp,path)
def now(): return datetime.now(timezone.utc).isoformat()

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--smoke',action='store_true'); args=ap.parse_args()
    out=HERE/('smoke' if args.smoke else 'run'); out.mkdir(exist_ok=True)
    progress=out/'progress.json' if args.smoke else HERE/'progress.json'
    torch.set_num_threads(1); engine.GATE_MODEL=None
    bank, bank_hashes=engine.models()
    train=list(range(9520001,9520097)); val=list(range(9521001,9521033)); test=list(range(9522001,9522065))
    if args.smoke: train=train[:2]; val=val[:2]; test=test[:2]
    assert not (set(train)&set(val) or set(train)&set(test) or set(val)&set(test))
    tasks=list(itertools.product((.5,1.,1.5),('q_up','r_up'),(0,2,4),engine.FITS))
    if args.smoke: tasks=[(.5,'q_up',0,engine.FITS[0]),(1.5,'r_up',4,engine.FITS[0])]
    proto={'kind':'wiring smoke only' if args.smoke else 'causal grouped development followed by conditional new-scenario confirmation',
      'train_scenes':train,'development_validation_scenes':val,'conditional_confirmation_scenes':test,
      'strengths':[.5,1.,1.5],'regimes':['q_up','r_up'],'delay_ms':[0,40,80],'observer_fits':list(engine.FITS),
      'features':list(pipeline.COLUMNS),'target':'tracking and control keep-minus-skip; targets are future outcomes used as labels only',
      'model':'three seeded 7-16-2 tanh networks, training-only standardization, Adam, validation-selected epochs; ensemble mean',
      'model_seeds':[952001,952002,952003], 'optimizer':{'epochs':400,'lr':.005,'weight_decay':.001},
      'development_gate':'each strength >= 5 percentage points accuracy above training-majority-sign baseline and Bonferroni simultaneous 95% scene-cluster bootstrap lower bound > 0',
      'confirmation':'run new confirmation seeds only after development gate passes; locked checkpoint and same gate. Scenes are independent scenario seeds, not protected S3 holdout.',
      'bootstrap_seed':12011976,'bootstrap_draws':10000,
      'source_sha256':{q.relative_to(ROOT).as_posix():sha(q) for q in [Path(__file__), ORIGINAL/'pilot_engine.py', ORIGINAL/'run.py', ORIGINAL/'protocol.json']},
      'observer_checkpoint_hashes':bank_hashes}
    path=out/'protocol.json'
    normalized=json.loads(json.dumps(proto))
    if path.exists():
        if json.loads(path.read_text(encoding='utf-8'))!=normalized: raise RuntimeError('Frozen protocol or code hash differs; start a new directory')
    else: write(path,normalized)
    start=time.monotonic()
    def report(stage,completed,total,**extra):
        elapsed=time.monotonic()-start
        state={'status':'running','stage':stage,'completed':completed,'total':total,'pid':os.getpid(),
               'updated_at':now(),'elapsed_seconds':round(elapsed,2),
               'eta_seconds':round(elapsed*(total-completed)/completed,1) if completed else None}
        state.update(extra); write(progress,state)
        print(json.dumps(state,ensure_ascii=False),flush=True)
    def generate(stage,scenes):
        rows=[]
        for done,(strength,regime,delay,fit) in enumerate(tasks,1):
            dest=out/stage/f'cell_{strength:g}_{regime}_{delay}_{fit}.json'
            if dest.exists(): vals=json.loads(dest.read_text(encoding='utf-8'))
            else:
                vals=pipeline.rows_for(regime,delay,strength,fit,bank[fit],tuple(scenes))
                if len(vals)!=len(scenes): raise RuntimeError('Unexpected number of paired rows')
                write(dest,vals)
            rows.extend(vals); report(stage,done,len(tasks),rows=len(rows),cell=[strength,regime,delay*20,fit])
        return rows
    report('develop_pairs',0,len(tasks))
    rows=generate('develop_pairs',train+val)
    x=np.array([[float(r[k]) for k in pipeline.COLUMNS] for r in rows],dtype=np.float32)
    y=np.array([[r['tracking_rmse_delta'],r['control_integral_delta']] for r in rows],dtype=np.float32)
    tr=np.array([r['scene'] in set(train) for r in rows]); va=~tr
    xm=x[tr].mean(0); xs=x[tr].std(0); xs=np.maximum(xs,1e-8)
    ym=y[tr].mean(0); ys=np.maximum(y[tr].std(0),1e-8)
    xt=torch.tensor((x-xm)/xs); yt=torch.tensor((y-ym)/ys)
    nets=[]; selections=[]
    for seed in (952001,952002,952003):
        torch.manual_seed(seed); net=torch.nn.Sequential(torch.nn.Linear(7,16),torch.nn.Tanh(),torch.nn.Linear(16,2))
        opt=torch.optim.Adam(net.parameters(),lr=.005,weight_decay=.001); best=float('inf'); saved=None; epoch_best=0
        for epoch in range(1,6 if args.smoke else 401):
            opt.zero_grad(); loss=((net(xt[tr])-yt[tr])**2).mean(); loss.backward(); opt.step()
            with torch.no_grad(): v=float(((net(xt[va])-yt[va])**2).mean())
            if v<best: best=v; epoch_best=epoch; saved={k:t.detach().clone() for k,t in net.state_dict().items()}
        net.load_state_dict(saved); net.eval(); nets.append(net); selections.append({'seed':seed,'epoch':epoch_best,'val_loss':best})
        report('fit',len(nets),3,selections=selections)
    checkpoint=out/'development_checkpoint.pt'
    torch.save({'xmean':xm,'xstd':xs,'ymean':ym,'ystd':ys,'states':[n.state_dict() for n in nets],
                'selections':selections,'protocol_sha256':sha(path)},checkpoint)
    def assess(data,scenes):
        xx=np.array([[float(r[k]) for k in pipeline.COLUMNS] for r in data],dtype=np.float32)
        with torch.no_grad(): p=np.stack([n(torch.tensor((xx-xm)/xs)).numpy()*ys+ym for n in nets]).mean(0)[:,0]
        rng=np.random.default_rng(12011976); metrics={}
        for strength in (.5,1.,1.5):
            v=[]; acc=[]; baseline=[]
            for scene in scenes:
                ix=[i for i,r in enumerate(data) if r['scene']==scene and r['strength']==strength]
                if len(ix)!=18: raise RuntimeError(f'Expected 18 rows per scene/strength; got {len(ix)}')
                actual=np.array([data[i]['tracking_rmse_delta']<0 for i in ix]); aa=float(np.mean((p[ix]<0)==actual)); bb=float(np.mean((ym[0]<0)==actual))
                v.append(aa-bb); acc.append(aa); baseline.append(bb)
            v=np.asarray(v); boot=v[rng.integers(0,len(v),(10000,len(v)))].mean(1)
            lo,hi=map(float,np.quantile(boot,[.05/6,1-.05/6])); mean=float(v.mean())
            metrics[str(strength)]={'accuracy':float(np.mean(acc)),'baseline_accuracy':float(np.mean(baseline)),
                 'accuracy_difference':mean,'familywise_95_ci':[lo,hi],'scene_clusters':len(v),'pass':bool(mean>=.05 and lo>0)}
        return {'metrics':metrics,'pass':all(m['pass'] for m in metrics.values())}
    if args.smoke:
        write(out/'summary.json',{'status':'completed','kind':'wiring only','rows':len(rows),'selections':selections})
        write(progress,{'status':'completed','stage':'smoke','elapsed_seconds':time.monotonic()-start,'updated_at':now()}); return
    development=assess([r for r in rows if r['scene'] in set(val)],val)
    development.update({'checkpoint_sha256':sha(checkpoint),'note':'Development validation also selected epochs; not a final independent claim.'})
    write(out/'development_result.json',development)
    if not development['pass']:
        write(progress,{'status':'completed','stage':'development_gate_not_passed','release':False,'completed':len(tasks),'total':len(tasks),'updated_at':now(),'elapsed_seconds':round(time.monotonic()-start,2),'eta_seconds':0}); return
    report('confirmation_pairs',0,len(tasks),development_gate=True)
    independent=assess(generate('confirmation_pairs',test),test)
    independent.update({'checkpoint_sha256':sha(checkpoint),'note':'New scenario seeds with shared frozen observer fits; not S3 protected holdout.'})
    write(out/'confirmation_result.json',independent)
    write(progress,{'status':'completed','stage':'confirmation_complete','release':independent['pass'],'updated_at':now(),'elapsed_seconds':round(time.monotonic()-start,2),'eta_seconds':0})

if __name__=='__main__':
    try: main()
    except Exception as e:
        traceback.print_exc()
        p=HERE/('smoke/progress.json' if '--smoke' in sys.argv else 'progress.json')
        write(p,{'status':'failed','stage':'exception','error':repr(e),'updated_at':now(),'pid':os.getpid()})
        raise

