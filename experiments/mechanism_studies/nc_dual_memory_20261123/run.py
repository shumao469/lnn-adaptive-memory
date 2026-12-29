"""Matched single- and dual-timescale causal innovation memory pilot."""

from __future__ import annotations

import argparse
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback

for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[name] = "1"
sys.dont_write_bytecode = True

HOME = Path(__file__).resolve().parent
SOURCE = HOME.parent / "nc_adaptive_memory_20261116"
SOURCE_HASHES = {
    "linear.py": "e1581040c3f5cc5a6ce76d67ac9a51cab4efbd2150841a4a342f1954dae76a4e",
    "factorial_events.py": "504c19de99feef39a786fb13097d5ef1c3c85a9845adc6b2800126fcc332dc8e",
    "memory.py": "887022dd475d0cdf286936d146078a7fd6710cbb7f8dbaeeea7a93e0736fe1bd",
}
for name, expected in SOURCE_HASHES.items():
    if hashlib.sha256((SOURCE / name).read_bytes()).hexdigest() != expected:
        raise ValueError(f"Historical source changed: {name}")
sys.path.insert(0, str(SOURCE))
import factorial_events as events
import linear
import memory
sys.path.remove(str(SOURCE))

import numpy as np
import torch
from torch import nn


SINGLE, DUAL, CLASSICAL = "single_memory", "dual_memory", "adaptive_kf"
ARMS = (SINGLE, DUAL)
OPTIMIZERS = (9231101, 9231102, 9231103)
CASES = tuple(range(9234001, 9234025))
TRAIN_CELLS = tuple((r, d) for r in linear.REGIMES for d in linear.DELAYS)
EVAL_CELLS = tuple((r, d) for r in ("q_up", "r_up") for d in linear.DELAYS)
TRAINING = {f"{r}:{d}": tuple(9232001 + 100*i + j for j in range(8))
            for i, (r,d) in enumerate(TRAIN_CELLS)}
OPTIONS = memory.MemoryConfig(optimizer_steps=192)
CFG = linear.Config()
STAGES = {"training_data": (6, 20), "matched_training": (25, 90),
          "paired_feedback": (30, 100), "analysis": (1, 8)}
STATE = {"status": "running", "phase": "preflight", "pid": os.getpid(),
         "jobs_completed": 0, "jobs_expected": 0}
T0 = time.perf_counter()
STAGE_START = T0
LAST_WRITE = 0.
OUT = HOME / "results"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def encoded(value):
    return (json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")


def write_new(name, value):
    with (OUT / name).open("xb") as stream:
        stream.write(encoded(value))


def progress(phase, done, *, total=None, condition=None, force=False):
    global STAGE_START, LAST_WRITE
    now = time.perf_counter()
    if total is not None:
        STATE.update(phase=phase, jobs_expected=total, jobs_completed=0)
        STAGE_START = now
        force = True
    STATE.update(jobs_completed=done, current_condition=condition)
    if not force and now-LAST_WRITE < 1.:
        return
    LAST_WRITE = now
    expected = STATE["jobs_expected"]
    after = tuple(STAGES)[tuple(STAGES).index(phase)+1:] if phase in STAGES else ()
    budget = STAGES.get(phase, (0, 0))
    if done and now-STAGE_START > 3.:
        remaining = (now-STAGE_START) * max(0, expected-done) / done
        eta = [.75*remaining, 1.5*remaining]
    else:
        eta = [value*max(0, expected-done)/max(1, expected) for value in budget]
    STATE.update(updated_at=datetime.now(timezone.utc).isoformat(),
                 elapsed_seconds_total=now-T0,
                 total_eta_remaining_seconds_range=[eta[i]+sum(STAGES[k][i] for k in after) for i in range(2)])
    temporary = OUT / f"progress.{os.getpid()}.tmp"
    temporary.write_bytes(encoded(STATE))
    temporary.replace(OUT / "progress.json")


class InnovationMemory(nn.Module):
    """Equal-state-capacity controls differing in shared versus separated decay."""

    def __init__(self, arm, norm):
        super().__init__()
        self.arm = arm
        self.cfg = OPTIONS
        self.groups = 1 if arm == SINGLE else 2
        for name, value in norm.items():
            self.register_buffer(name, torch.as_tensor(value, dtype=torch.float32).clone())
        width = OPTIONS.hidden_size
        # Both arms read identical pre-event features and have identical matrices.
        self.drive = nn.Sequential(nn.Linear(8, width), nn.Tanh(), nn.Linear(width, width), nn.Tanh())
        self.innovation_direction = nn.Linear(1, width, bias=False)
        self.gain = nn.Parameter(torch.full((width,), -1.0))
        self.readout = nn.Linear(width, 2)
        nn.init.zeros_(self.readout.weight)
        nn.init.zeros_(self.readout.bias)
        self.rate = nn.Parameter(torch.zeros(self.groups))
        self.rate_head = nn.Linear(5, self.groups, bias=False)
        nn.init.zeros_(self.rate_head.weight)
        if arm == SINGLE:
            low, high = [.015]*width, [1.5]*width
            initial = (.15-.015)/(1.5-.015)
            self.rate.data.fill_(float(np.log(initial/(1.-initial))))
        else:
            low = [.015]*(width//2) + [.15]*(width//2)
            high = [.15]*(width//2) + [1.5]*(width//2)
        self.register_buffer("tau_low", torch.tensor(low))
        self.register_buffer("tau_high", torch.tensor(high))

    def initial(self, batch):
        h = self.raw_scale.new_zeros(batch, OPTIONS.hidden_size)
        previous = h.new_zeros(batch, 2)
        hist = h.new_zeros(batch, 5)
        hist[:, :2] = 1.
        flags = h.new_zeros(batch, 2)
        return h, previous, hist, flags

    def step(self, raw, kf, event, carry):
        h, previous, hist, flags = carry
        dt = raw[:, 4:5] * flags[:, :1]
        fast, slow, corr, last, since = hist.split(1, dim=-1)
        gap = since + dt
        context = torch.cat((
            torch.tanh(fast.clamp_min(.01).log()),
            torch.tanh(slow.clamp_min(.01).log()),
            torch.tanh(corr / slow.clamp_min(.10)),
            torch.tanh(gap / .20),
            torch.tanh(previous.norm(dim=-1, keepdim=True) / 2**.5),
        ), dim=-1)
        rate = self.rate[None] + self.rate_head(context)
        rate = rate.repeat_interleave(OPTIONS.hidden_size//self.groups, dim=-1)
        tau = self.tau_low + (self.tau_high-self.tau_low)*rate.sigmoid()
        decay = torch.exp(-dt/tau)
        drive = self.drive(torch.cat((previous, raw[:,5:6]/self.raw_scale[5], context), dim=-1))
        h_minus = decay*h + (1.-decay)*drive
        accepted = event[:, :1] > .5
        variance = torch.where(accepted, event[:,2:3], torch.ones_like(dt)).clamp_min(1e-9)
        z = (event[:,1:2]/variance.sqrt()).clamp(-8.,8.)
        transported = z*torch.exp(-event[:,3:4]/.20)
        gain = (.015 + .585*self.gain.sigmoid())[None].expand_as(h)
        jump = torch.where(accepted,gain*torch.tanh(self.innovation_direction(transported)),torch.zeros_like(h))
        h = h_minus+jump
        af, al = torch.exp(-gap/.10), torch.exp(-gap/.60)
        hist = torch.cat((
            torch.where(accepted,af*fast+(1-af)*z.square(),fast),
            torch.where(accepted,al*slow+(1-al)*z.square(),slow),
            torch.where(accepted,al*corr+(1-al)*last*z*flags[:,1:2],corr),
            torch.where(accepted,z,last),
            torch.where(accepted,torch.zeros_like(gap),gap),
        ),dim=-1)
        flags = torch.cat((torch.ones_like(dt),torch.maximum(flags[:,1:2],accepted.to(dt.dtype))),dim=-1)
        carry = h,(kf-self.kf_mean)/self.kf_scale,hist,flags
        delta = torch.tanh(self.readout(h))*self.residual_cap
        return delta,carry,{"tau":tau,"gain":gain,"innovation_update":jump}

    def gate(self, delta, raw, tick):
        t = torch.as_tensor(tick,device=raw.device).reshape(-1,1)
        available = (raw[:,1:2]>.5)&(raw[:,3:4]<=OPTIONS.max_observation_age_seconds)&(t>=OPTIONS.startup_ticks)
        return delta*available

    def forward(self, raw, kf, event, offsets):
        carry = self.initial(len(raw))
        values = []
        for tick in range(raw.shape[1]):
            delta,carry,_ = self.step(raw[:,tick],kf[:,tick],event[:,tick],carry)
            values.append(self.gate(delta,raw[:,tick],offsets+tick))
        return torch.stack(values,dim=1)


def parameter_count(model):
    return sum(p.numel() for p in model.parameters())


def train(rows):
    raw,kf,truth = memory._train_arrays(rows,OPTIONS)
    ev = np.stack([r["event"] for r in rows]).astype(np.float32)
    norm = memory._train_norm(raw,kf,truth,OPTIONS)
    arrays = raw,kf,truth,ev
    digest = memory._train_digest(arrays)
    bank, receipts = {}, {}
    total = len(OPTIMIZERS)*OPTIONS.optimizer_steps*len(ARMS)
    progress("matched_training",0,total=total)
    finished = 0
    for seed in OPTIMIZERS:
        models = {}
        with torch.random.fork_rng(devices=[]):
            for arm in ARMS:
                torch.random.default_generator.manual_seed(seed)
                models[arm] = InnovationMemory(arm,norm)
        shared = ("drive.0.weight","drive.0.bias","drive.2.weight","drive.2.bias",
                  "innovation_direction.weight","gain","readout.weight","readout.bias")
        if not all(torch.equal(models[SINGLE].state_dict()[n],models[DUAL].state_dict()[n]) for n in shared):
            raise RuntimeError("Shared model matrices were initialized differently")
        counts = {arm:parameter_count(model) for arm,model in models.items()}
        if max(counts.values())/min(counts.values())>1.05:
            raise RuntimeError("Matched active parameter capacity exceeds tolerance")
        optimizers = {arm:torch.optim.AdamW(m.parameters(),lr=OPTIONS.learning_rate,weight_decay=OPTIONS.weight_decay)
                      for arm,m in models.items()}
        rng = np.random.default_rng(np.random.SeedSequence([seed,0x4455414c]))
        window = np.arange(OPTIONS.sequence_length)
        batch_sha = hashlib.sha256()
        loss_by_arm = {}
        for step in range(1,OPTIONS.optimizer_steps+1):
            trajectories = rng.integers(len(raw),size=OPTIONS.batch_size,dtype=np.int64)
            offsets = rng.integers(raw.shape[1]-OPTIONS.sequence_length+1,size=OPTIONS.batch_size,dtype=np.int64)
            index = trajectories[:,None],offsets[:,None]+window
            x,k,y,e = (torch.from_numpy(a[index]) for a in arrays)
            t0 = torch.from_numpy(offsets)
            batch_sha.update(trajectories.tobytes()+offsets.tobytes())
            for arm,model in models.items():
                prediction = model(x,k,e,t0)
                score = (prediction[:,OPTIONS.burn_in:] - (y-k)[:,OPTIONS.burn_in:])/model.residual_rms
                loss = score.square().mean()
                if not bool(torch.isfinite(loss)):
                    raise FloatingPointError("Nonfinite observer loss")
                opt = optimizers[arm]
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                opt.step()
                loss_by_arm[arm] = float(loss.detach())
                finished += 1
            progress("matched_training",finished,condition={"optimizer_seed":seed,"step":step})
        for model in models.values():
            model.eval()
        path = OUT/f"seed_{seed}.pt"
        with path.open("xb") as stream:
            torch.save({arm:{"state_dict":m.state_dict(),"arm":arm} for arm,m in models.items()},stream)
        receipts[str(seed)] = {"parameter_counts":counts,"shared_initialization_verified":True,
            "steps_each_arm":OPTIONS.optimizer_steps,"batch_index_sha256":batch_sha.hexdigest(),
            "training_array_sha256":digest,"checkpoint_sha256":sha(path),"final_batch_normalized_mse":loss_by_arm}
        bank[seed] = models
    write_new("training_receipts.json",receipts)
    return bank


def enrich(cfg,tape,trace):
    start=cfg.change_tick
    action=trace["action"][start:]
    error=trace["estimate"][start:]-trace["truth"][start:]
    ref=tape.reference[start:]
    track=trace["truth"][start:,0]-ref[:,0]
    return {"tracking_rmse":float(np.sqrt(np.mean(track**2))),
            "position_rmse":float(np.sqrt(np.mean(error[:,0]**2))),
            "velocity_rmse":float(np.sqrt(np.mean(error[:,1]**2))),
            "control_energy":float(np.sum(action**2)*cfg.dt),
            "saturation_fraction":float(np.mean(np.abs(action)>=cfg.max_abs_action))}


def evaluate(bank):
    count = len(EVAL_CELLS)*len(CASES)*(len(OPTIMIZERS)*len(ARMS)+1)
    progress("paired_feedback",0,total=count)
    output = []
    with (OUT/"feedback.jsonl").open("x",encoding="utf-8",buffering=1) as log:
        for regime,delay in EVAL_CELLS:
            tapes,hashes = events.novel_tape_bank(CFG,regime,delay,CASES)
            for optimizer,arm in ((None,CLASSICAL),*((s,a) for s in OPTIMIZERS for a in ARMS)):
                if optimizer is None:
                    traces = [linear.rollout(CFG,t,method=CLASSICAL,closed_loop=True) for t in tapes]
                else:
                    _,batch = events.feedback_batch(CFG,tapes,bank[optimizer][arm],return_traces=True)
                    traces = [{k:batch[k][i] for k in ("truth","estimate","action")} for i in range(len(tapes))]
                for case,tape,identity,trace in zip(CASES,tapes,hashes,traces,strict=True):
                    metrics = enrich(CFG,tape,trace)
                    if not all(np.isfinite(v) for v in metrics.values()):
                        raise FloatingPointError("Nonfinite closed-loop metric")
                    row={"regime":regime,"delay":delay,"case_seed":case,"optimizer_seed":optimizer,"arm":arm,
                         "exogenous_sha256":identity,"failed":False,"metrics":metrics}
                    log.write(json.dumps(row,allow_nan=False,separators=(",",":"))+"\n")
                    output.append(row)
                progress("paired_feedback",len(output),condition={"regime":regime,"delay":delay,"arm":arm,"optimizer_seed":optimizer})
    if len(output)!=count:
        raise RuntimeError("Incomplete closed-loop census")
    return output


def analysis(rows):
    metric_names = tuple(rows[0]["metrics"])
    expected={(r,d,c,a,s) for r,d in EVAL_CELLS for c in CASES
              for a,seeds in ((SINGLE,OPTIMIZERS),(DUAL,OPTIMIZERS),(CLASSICAL,(None,))) for s in seeds}
    records={}
    tapes={}
    for row in rows:
        key=tuple(row[k] for k in ("regime","delay","case_seed","arm","optimizer_seed"))
        if key not in expected or key in records:
            raise ValueError("Duplicate or unexpected paired rollout")
        if tapes.setdefault(key[:3],row["exogenous_sha256"])!=row["exogenous_sha256"]:
            raise ValueError("Pairing mismatch")
        records[key]=[row["metrics"][m] for m in metric_names]
    if records.keys()!=expected:
        raise ValueError("Incomplete statistical inputs")
    rng=np.random.default_rng(9231123)
    draws=5000
    a=rng.multinomial(len(OPTIMIZERS),np.full(len(OPTIMIZERS),1/len(OPTIMIZERS)),draws)
    b=rng.multinomial(len(CASES),np.full(len(CASES),1/len(CASES)),draws)
    weights=(a[:,:,None]*b[:,None,:]).reshape(draws,-1)/(len(OPTIMIZERS)*len(CASES))
    scores={}
    for arm in (*ARMS,CLASSICAL):
        values=np.asarray([[[records[r,d,c,arm,s if arm!=CLASSICAL else None] for c in CASES]
                            for s in OPTIMIZERS] for r,d in EVAL_CELLS])
        scores[arm]=np.concatenate((values.mean(axis=0,keepdims=True),
                                   values[:3].mean(axis=0,keepdims=True),
                                   values[3:].mean(axis=0,keepdims=True),values))
    labels=["pooled_q_r","q_up","r_up",*(f"{r}_delay_{d}" for r,d in EVAL_CELLS)]
    comparisons={"dual_minus_single":(DUAL,SINGLE),"dual_minus_adaptive_kf":(DUAL,CLASSICAL),
                 "single_minus_adaptive_kf":(SINGLE,CLASSICAL)}
    result={"counts":{"rollouts":len(rows),"distinct_scene_seeds":len(CASES),"fits_per_learned_arm":len(OPTIMIZERS),
                      "paired_scene_conditions":len(EVAL_CELLS)*len(CASES)},
            "pairing_verified":True,"by_contrast":{},"absolute":{}}
    def estimate(mat):
        point=mat.mean(axis=(1,2))
        simulated=(weights@mat.transpose(1,2,0,3).reshape(weights.shape[1],-1)).reshape(draws,*point.shape)
        bounds=np.percentile(simulated,[2.5,97.5],axis=0)
        return point,bounds
    for arm,mat in scores.items():
        point,bounds=estimate(mat)
        result["absolute"][arm]={label:{m:{"estimate":float(point[i,j]),"interval_95":bounds[:,i,j].tolist()}
                for j,m in enumerate(metric_names)} for i,label in enumerate(labels)}
    for name,(candidate,comparator) in comparisons.items():
        numerator=scores[candidate]-scores[comparator]
        point,bounds=estimate(numerator)
        desc={}
        for i,label in enumerate(labels):
            desc[label]={m:{"difference":float(point[i,j]),"interval_95":bounds[:,i,j].tolist()}
                         for j,m in enumerate(metric_names)}
        with np.errstate(divide="ignore",invalid="ignore"):
            ref=scores[comparator].mean(axis=(1,2))
            pct=100*point/ref
        for i,label in enumerate(labels):
            for j,m in enumerate(metric_names):
                desc[label][m]["relative_difference_pct"]=float(pct[i,j]) if np.isfinite(pct[i,j]) else None
        result["by_contrast"][name]=desc
    return result


def run():
    seeds=[*OPTIMIZERS,*CASES,*(s for group in TRAINING.values() for s in group)]
    if len(seeds)!=len(set(seeds)):
        raise ValueError("Pilot seed namespaces overlap")
    write_new("protocol.json",{
        "created_at_utc":datetime.now(timezone.utc).isoformat(),"kind":"matched_dual_memory_development",
        "source_code_sha256":SOURCE_HASHES,"local_code_sha256":{"run.py":sha(HOME/"run.py")},
        "config":asdict(CFG),"training_options":asdict(OPTIONS),"training_seeds":TRAINING,
        "optimizer_seeds":OPTIMIZERS,"new_case_seeds":CASES,"conditions":EVAL_CELLS,
        "arms":[SINGLE,DUAL,CLASSICAL],"memory":{"total_state_units_each":OPTIONS.hidden_size,
            "single":"One learned context-dependent decay shared across all 24 nonlinear memory features, tau 15..1500 ms",
            "dual":"Two 12-unit memories, context-dependent fast 15..150 ms and slow 150..1500 ms; shared total capacity and inputs",
            "shared":"Same pre-event history, nominal delayed KF, capture-aligned whitened innovation, action history, drive and residual readout",
            "gain":"Per-unit learned fixed gain, identical gain mechanism in both"},
        "analysis":{"bootstrap_draws":5000,"bootstrap_seed":9231123,"unit":"crossed training-seed and scenario-seed bootstrap",
                    "orientation":"candidate minus comparator; negative favors candidate for errors/cost",
                    "interval":"pointwise 95% percentile, pilot exploratory","selection":"final fixed-step; no validation retuning"},
        "scope":"Synthetic double-integrator pilot; empirical 3-fit variability and 24-scenario bank."})
    STATE["protocol_sha256"]=sha(OUT/"protocol.json")
    total=sum(map(len,TRAINING.values()))
    progress("training_data",0,total=total)
    training=[]
    for regime,delay in TRAIN_CELLS:
        for seed in TRAINING[f"{regime}:{delay}"]:
            training.append(events.open_history(CFG,linear.generate_tape(CFG,regime,delay,seed)))
            progress("training_data",len(training),condition={"regime":regime,"delay":delay})
    bank=train(training)
    rows=evaluate(bank)
    progress("analysis",0,total=1)
    result=analysis(rows)
    write_new("analysis.json",result)
    files=("training_receipts.json","feedback.jsonl","analysis.json")
    write_new("summary.json",{"status":"completed","elapsed_seconds":time.perf_counter()-T0,
        "protocol_sha256":sha(OUT/"protocol.json"),"row_count":len(rows),
        "result_sha256":{name:sha(OUT/name) for name in files},
        "checkpoint_sha256":{f.name:sha(f) for f in OUT.glob("seed_*.pt")},
        "failures":sum(row["failed"] for row in rows),
        "primary_comparison":result["by_contrast"]["dual_minus_single"]})
    STATE.update(status="completed",phase="complete",jobs_completed=1,current_condition=None,
                 total_eta_remaining_seconds_range=None,elapsed_seconds_total=time.perf_counter()-T0)
    (OUT/"progress.json").write_bytes(encoded(STATE))


def smoke():
    torch.set_num_threads(1)
    sample=events.open_history(CFG,linear.generate_tape(CFG,"r_up",4,9239991))
    raw,kf,truth=memory._train_arrays([sample],OPTIONS)
    norm=memory._train_norm(raw,kf,truth,OPTIONS)
    model=InnovationMemory(DUAL,norm)
    tx,tk,te=(torch.from_numpy(np.asarray(sample[k],dtype=np.float32)[None]) for k in ("raw","kf","event"))
    with torch.inference_mode():
        original=model(tx,tk,te,torch.zeros(1,dtype=torch.int64))
        changed=tx.clone()
        changed[:,400:,0]+=123.
        altered=model(changed,tk,te,torch.zeros(1,dtype=torch.int64))
    assert torch.equal(original[:,:400],altered[:,:400])
    carry=model.initial(1)
    zero_event=torch.zeros_like(te[:,0])
    _,_,diagnostic=model.step(tx[:,0],tk[:,0],zero_event,carry)
    assert not diagnostic["innovation_update"].any()
    assert original.shape==(1,CFG.horizon,2)
    print(json.dumps({"status":"ready","model_counts":{a:parameter_count(InnovationMemory(a,norm)) for a in ARMS},
                      "own_feedback_rollouts":len(EVAL_CELLS)*len(CASES)*(len(OPTIMIZERS)*len(ARMS)+1)}))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only",action="store_true")
    args=parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.verify_only:
        smoke()
        return 0
    OUT.mkdir(parents=True,exist_ok=False)
    with (OUT/"worker.log").open("x",encoding="utf-8",buffering=1) as log,redirect_stdout(log),redirect_stderr(log):
        try:
            run()
        except Exception as exc:
            traceback.print_exc()
            STATE.update(status="needs_attention",error=f"{type(exc).__name__}: {exc}",
                         elapsed_seconds_total=time.perf_counter()-T0,total_eta_remaining_seconds_range=None)
            (OUT/"progress.json").write_bytes(encoded(STATE))
            return 1
    return 0


if __name__=="__main__":
    raise SystemExit(main())
