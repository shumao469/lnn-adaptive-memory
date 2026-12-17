"""Reacher CfC/GRU-D state- and control-oriented loss training only."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
import traceback

sys.dont_write_bytecode=True
for name in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[name]="1"

HOME=Path(__file__).resolve().parent
BASE=HOME.parent/"reacher_baselines"
OUT=HOME/"training"
BASE_SCRIPT=BASE/"run_baselines.py"
BASE_SCRIPT_SHA="85e6c454df359d4686c27dfe99194d844336ef033a8152f8623ad7e884109164"
import hashlib
if hashlib.sha256(BASE_SCRIPT.read_bytes()).hexdigest()!=BASE_SCRIPT_SHA:
    raise RuntimeError("The baseline model implementation changed")
spec=importlib.util.spec_from_file_location("objective_baseline_source",BASE_SCRIPT)
base=importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
support,prior=base.support,base.prior
np,torch=base.np,base.torch
KINDS=("cfc","gru_d")
VARIANTS=("pv_weighted","pv_torque")
SEEDS=(8361001,8361002,8361003)
LOSS_SPEC={"position_weight":.35,"velocity_weight":.65,"torque_weight":.25,
           "kp":[52.,48.],"kd":[9.,8.],"torque_rms_floor":.05,
           "error_sign":"predicted residual minus target residual; target = true state - nominal KF",
           "torque_error":"-kp * (pred-target)position - kd * (pred-target)velocity"}


def load():
    plan=json.loads((BASE/"result"/"protocol.json").read_bytes())
    receipt=json.loads((BASE/"result"/"training_summary.json").read_bytes())
    _,_,robots,nominal,_,fixed,_,_=base.margin.load()
    _,_,_,source,scales=prior.load()
    if plan["optimizer_seeds"]!=list(SEEDS) or plan["training_steps_per_fit"]!=prior.MODEL_CFG.optimizer_steps:
        raise RuntimeError("Baseline seeds or optimizer budget changed")
    manifest=json.loads(prior.reacher.raw(prior.reacher.SNAP/prior.reacher.MANIFEST,prior.reacher.EXECUTION))
    rel="scripts/nc_stage2_models.py"
    if manifest["files"][rel]!=plan["baseline_code_sha256"]:
        raise RuntimeError("Baseline core differs from training receipt")
    path=prior.reacher.SNAP/rel
    prior.reacher.raw(path,plan["baseline_code_sha256"])
    sys.path.insert(0,str(path.parent))
    try:
        from nc_stage2_models import RobotObserver
    finally:
        sys.path.remove(str(path.parent))
    if Path(sys.modules[RobotObserver.__module__].__file__).resolve()!=path:
        raise RuntimeError("Loaded a different observer implementation")
    meta=robots.metadata(prior.reacher.TASK)
    target=plan["fixed_residual_parameters"]
    hashes={}
    for kind in KINDS:
        width,nparam=plan["trained_arms"][kind]
        for seed in SEEDS:
            name=f"{kind}_seed{seed}.pt"
            old=receipt[name]
            body=prior.reacher.raw(BASE/"result"/name,old["sha256"])
            import io
            checkpoint=torch.load(io.BytesIO(body),weights_only=True,map_location="cpu")
            if checkpoint["kind"]!=kind or checkpoint["seed"]!=seed or checkpoint["width"]!=width or old["parameters"]!=nparam:
                raise RuntimeError("Original MSE checkpoint metadata differs")
            model,_,count=base.build_baseline(kind,meta,scales,RobotObserver,target,seed,width)
            model.load_state_dict(checkpoint["state_dict"],strict=True)
            if count!=nparam or not all(torch.isfinite(t).all() for t in model.state_dict().values()):
                raise RuntimeError("Original MSE checkpoint cannot be loaded exactly")
            hashes[name]=old["sha256"]
    return plan,receipt,meta,nominal,source,scales,RobotObserver,hashes


def progress(phase,done,total,*,force=False,**current):
    base.progress(phase,done,total,force=force,**current)


def torque_scales(arrays,meta,cfg):
    raw,_,_,target=arrays
    active=(raw[:,:,2:4]>.5).all(-1)&(raw[:,:,6:8]<=cfg.max_observation_age_seconds).all(-1)
    active[:,:cfg.startup_ticks]=False
    if not active.any():
        raise RuntimeError("No active training samples for torque normalization")
    kp=np.asarray(LOSS_SPEC["kp"],np.float32)
    kd=np.asarray(LOSS_SPEC["kd"],np.float32)
    delta=kp*target[:,:,:2]+kd*target[:,:,2:]
    return np.maximum(np.sqrt(np.mean(delta[active]**2,axis=0)),LOSS_SPEC["torque_rms_floor"]).astype(np.float32)


def training_objective(residual,target,model,variant,torque_scale):
    normalized=(residual-target)/model.residual_rms
    position=normalized[:,:,:2].square().mean()
    velocity=normalized[:,:,2:].square().mean()
    state=LOSS_SPEC["position_weight"]*position+LOSS_SPEC["velocity_weight"]*velocity
    error=residual-target
    kp=residual.new_tensor(LOSS_SPEC["kp"])
    kd=residual.new_tensor(LOSS_SPEC["kd"])
    signed=-(kp*error[:,:,:2]+kd*error[:,:,2:])
    torque=(signed/torque_scale).square().mean()
    loss=state+LOSS_SPEC["torque_weight"]*torque if variant=="pv_torque" else state
    return loss,position,velocity,torque


def fit_pair(kind,seed,meta,scales,observer_class,width,nparam,target_params,arrays,expected_batch,torque_scale,number):
    models={variant:base.build_baseline(kind,meta,scales,observer_class,target_params,seed,width)[0]
            for variant in VARIANTS}
    for name,value in models[VARIANTS[0]].state_dict().items():
        if not torch.equal(value,models[VARIANTS[1]].state_dict()[name]):
            raise RuntimeError("Objective variants started from different weights")
    cfg=prior.MODEL_CFG
    rng=np.random.default_rng(np.random.SeedSequence([seed,0x52454143]))
    sampler=base._Digest()
    optimizers={variant:torch.optim.AdamW(m.parameters(),lr=cfg.learning_rate,weight_decay=cfg.weight_decay)
                for variant,m in models.items()}
    scale=torch.from_numpy(torque_scale)
    window=np.arange(cfg.sequence_length)
    last={}
    for step in range(1,cfg.optimizer_steps+1):
        episodes=rng.integers(len(arrays[0]),size=cfg.batch_size)
        offsets=rng.integers(arrays[0].shape[1]-cfg.sequence_length+1,size=cfg.batch_size)
        sampler.update(episodes,offsets)
        index=episodes[:,None],offsets[:,None]+window
        raw,kf,event,target=(torch.from_numpy(a[index]) for a in arrays)
        for variant,model in models.items():
            residual=model(raw,kf,event,torch.from_numpy(offsets))
            values=training_objective(residual[:,cfg.burn_in:],target[:,cfg.burn_in:],model,variant,scale)
            loss=values[0]
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite loss for {kind}, {variant}")
            opt=optimizers[variant]
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            last[variant]={"loss":float(loss.detach()),"normalized_position_mse":float(values[1].detach()),
                "normalized_velocity_mse":float(values[2].detach()),"normalized_signed_torque_mse":float(values[3].detach())}
        progress("train",(number*cfg.optimizer_steps+step)*len(VARIANTS),
                 len(KINDS)*len(SEEDS)*len(VARIANTS)*cfg.optimizer_steps,kind=kind,seed=seed,step=step)
    if sampler.hexdigest()!=expected_batch:
        raise RuntimeError("Training minibatches changed relative to exact MSE baseline")
    return {variant:model.eval() for variant,model in models.items()},last,sampler.hexdigest()


def run(inputs):
    plan,old_receipts,meta,nominal,source,scales,observer_class,old_hashes=inputs
    cfg=prior.MODEL_CFG
    loss={"pv_weighted":{"position_weight":.35,"velocity_weight":.65,"torque_weight":0.},
          "pv_torque":{"position_weight":.35,"velocity_weight":.65,"torque_weight":.25}}
    support.new_json("protocol.json",{
        "kind":"reacher_loss_training_only","frozen_at_utc":support.now(),"kinds":KINDS,"variants":VARIANTS,
        "optimizer_seeds":SEEDS,"training_config":asdict(cfg),"widths_and_parameters":{k:plan["trained_arms"][k] for k in KINDS},
        "loss":loss,"signed_torque_definition":LOSS_SPEC,"source_baseline_script_sha256":BASE_SCRIPT_SHA,
        "source_baseline_protocol_sha256":support.digest(BASE/"result"/"protocol.json"),
        "source_MSE_checkpoint_sha256":old_hashes,"source_core_sha256":plan["baseline_code_sha256"],
        "training_archive_sha256":prior.ARCHIVE_DIGEST,
        "code_sha256":support.digest(Path(__file__)),
        "data_usage":"The exact archived 128 training histories and original minibatch streams. Evaluation data are not loaded.",
        "normalization":"State axes use original training residual_rms. Signed PD torque axes use training-only RMS of kp*target_position+kd*target_velocity on active original training samples.",
        "model_selection":"Final192steps; no evaluation-based model or loss-weight selection",
    })
    pin=support.digest(OUT/"protocol.json")
    progress("prepare_inputs",0,len(source[0]),force=True,protocol_sha256=pin)
    arrays=prior.prepare_training(meta,nominal,source)
    raw,kf,events,targets=arrays
    if not np.array_equal(targets,source[2]):
        raise RuntimeError("Training residual targets changed")
    scales_torque=torque_scales(arrays,meta,cfg)
    support.new_json("normalization.json",{
        "torque_error_rms_per_axis_nm":scales_torque.tolist(),"residual_rms_per_state_axis":scales["residual_rms"].tolist(),
        "training_array_sha256":prior.reacher.sha(b"".join(np.ascontiguousarray(a).tobytes() for a in arrays)),
        "sample_definition":"original archive, active original warmup/present/age gate for torque scale",
    })
    receipts={}
    for number,(kind,seed) in enumerate((k,s) for k in KINDS for s in SEEDS):
        width,nparam=plan["trained_arms"][kind]
        old_name=f"{kind}_seed{seed}.pt"
        models,last,batch_hash=fit_pair(kind,seed,meta,scales,observer_class,width,nparam,
                    plan["fixed_residual_parameters"],arrays,old_receipts[old_name]["training_batch_index_sha256"],
                    scales_torque,number)
        for variant,model in models.items():
            name=f"{kind}__{variant}__seed{seed}.pt"
            payload={"state_dict":model.state_dict(),"protocol_sha256":pin,"kind":kind,"seed":seed,"width":width,
                     "objective_variant":variant,"loss_config":loss[variant],
                     "source_MSE_checkpoint_sha256":old_hashes[old_name],"torque_error_rms_per_axis_nm":scales_torque.tolist()}
            with (OUT/name).open("xb") as stream:
                torch.save(payload,stream)
            receipts[name]={"sha256":support.digest(OUT/name),"kind":kind,"objective_variant":variant,
                "seed":seed,"width":width,"parameters":nparam,"steps":cfg.optimizer_steps,
                "training_batch_index_sha256":batch_hash,"final_batch":last[variant],
                "same_initialization_as_objective_pair":True,"source_MSE_checkpoint_sha256":old_hashes[old_name]}
    support.new_json("training_summary.json",receipts)
    support.new_json("summary.json",{"status":"completed","elapsed_seconds":time.perf_counter()-support.t0,
        "protocol_sha256":pin,"trained_fits":len(receipts),"evaluation_performed":False,
        "checkpoint_sha256":{name:r["sha256"] for name,r in receipts.items()},
        "result_sha256":{name:support.digest(OUT/name) for name in ("training_summary.json","normalization.json")},
    })
    support.update(force=True,status="completed",phase="complete",jobs_completed=1,jobs_expected=1,
                   current=None,total_eta_remaining_seconds_range=None)


def verify():
    # The target residual is true - KF. Controller(estimated) - controller(true)
    # is exactly -Kp*residual_error_position - Kd*residual_error_velocity.
    e=np.array([.01,-.02,.03,-.04],np.float32)
    predicted=np.array([.1,.2,.3,.4],np.float32)
    target=predicted-e
    kf=np.array([.05,.15,.25,.35],np.float32)
    reference=np.array([.3,.2,.1,0.],np.float32)
    kp=np.asarray(LOSS_SPEC["kp"])
    kd=np.asarray(LOSS_SPEC["kd"])
    controller=lambda x:kp*(reference[:2]-x[:2])+kd*(reference[2:]-x[2:])
    np.testing.assert_allclose(controller(kf+predicted)-controller(kf+target),
                               -kp*(predicted-target)[:2]-kd*(predicted-target)[2:],rtol=1e-5,atol=1e-6)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only",action="store_true")
    args=parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    verify()
    inputs=load()
    if args.verify_only:
        print(json.dumps({"status":"ready","seeds":SEEDS,"kinds":KINDS,"variants":VARIANTS,
                          "new_fits":len(SEEDS)*len(KINDS)*len(VARIANTS),"steps":prior.MODEL_CFG.optimizer_steps}))
        return 0
    OUT.mkdir(parents=True,exist_ok=False)
    support.OUT=OUT
    support.t0=support.stage_start=time.perf_counter()
    support.STATUS.update(status="running",pid=os.getpid())
    try:
        run(inputs)
    except Exception as exc:
        support.update(force=True,status="needs_attention",error=f"{type(exc).__name__}: {exc}")
        traceback.print_exc()
        return 1
    return 0


if __name__=="__main__":
    raise SystemExit(main())
