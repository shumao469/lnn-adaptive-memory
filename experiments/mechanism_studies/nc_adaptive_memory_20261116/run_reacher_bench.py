"""Paired ideal and hardware-constrained Reacher software bench."""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
import json
import math
from pathlib import Path
import time
import traceback

import run as support
import run_reacher_ff as ff
from reacher_retest_residual import predictor
from reacher_virtual_bench import FirstOrderActuator, quantized_state


np,torch= support.np,support.torch
prior,margin=ff.prior,ff.margin
HOME=Path(__file__).resolve().parent
OUT=HOME/"runs"/"reacher_bench_20261116"
PARENT_PLAN="6e558f83038ef01bdb8f04e5ba7734f0c98d05a75b738fa2756a6c4a50b049af"
PARENT_SUMMARY="ab5b46822fc5a40df710c7f734e13ea09e88b8a326820801fb4f7daf00a1aef2"
POOL=range(8401001,8401513)
CASE_COUNT=32
PROFILES={"ideal":{"encoder_counts":None,"actuator_lag_seconds":0.},
          "virtual_bench":{"encoder_counts":16384,"actuator_lag_seconds":.010}}
STAGES={"prepare_inputs":(3,8),"calibration":(1,4),"paired_feedback":(75,145),"paired_analysis":(2,10)}


def load():
    data,limit,_,alpha=ff.load()
    plan=json.loads(prior.reacher.raw(ff.OUT/"protocol.json",PARENT_PLAN))
    receipt=json.loads(prior.reacher.raw(ff.OUT/"summary.json",PARENT_SUMMARY))
    if not (receipt["status"]=="completed" and receipt["checks_passed"] and receipt["protocol_sha256"]==PARENT_PLAN
            and plan["checkpoint_sha256"]==data[1] and plan["velocity_innovation_retention"]==alpha
            and plan["design"]["minimum_reference_tip_speed_rms_m_s"]==limit
            and plan["analysis"]==ff.stats.analysis_plan(thresholds=margin.MARGINS)):
        raise RuntimeError("Passing parent test or its registered inputs changed")
    for f,d in plan["code_sha256"].items():
        prior.reacher.raw(HOME/f,d)
    earlier=json.loads(prior.reacher.raw(prior.reacher.PRIOR_VALIDATION,prior.reacher.PRIOR_PLAN))
    if (set(POOL)&set(ff.POOL) or set(POOL)&{n for g in earlier["case_seeds_by_task"].values() for n in g}):
        raise ValueError("New bench seeds overlap earlier evaluation")
    return data,plan,limit,alpha


def progress(phase,done,*,begin=None,condition=None,force=False):
    if begin is not None:
        support.stage(phase,begin)
    total=support.STATUS["jobs_expected"]
    elapsed=time.perf_counter()-support.stage_start
    remaining=total-done
    eta=tuple(b*remaining/total for b in STAGES[phase])
    if done and elapsed>5:
        prediction=elapsed*remaining/done
        eta=(.80*prediction,1.40*prediction)
    subsequent=tuple(STAGES)[tuple(STAGES).index(phase)+1:]
    eta=[eta[i]+sum(STAGES[p][i] for p in subsequent) for i in range(2)]
    support.update(force=force or begin is not None,jobs_completed=done,current_condition=condition,
                   total_eta_remaining_seconds_range=eta)


def select_cases(robots,plant,threshold):
    result={}
    for seed in POOL:
        plant.reset(robots._episode_stream(seed)[0])
        speed=ff._reference_features(plant)["tip_reference_speed_rms_m_s"]
        if speed>=threshold:
            result[seed]=speed
            progress("prepare_inputs",len(result),condition={"case_seed":seed})
            if len(result)==CASE_COUNT:
                return result
    raise ValueError("Insufficient reference-speed-qualified virtual bench scenarios")


def verify_chain(robots,plant,cases):
    spec=PROFILES["virtual_bench"]
    counts,lag=spec["encoder_counts"],spec["actuator_lag_seconds"]
    lsb=math.tau/counts
    angles=np.linspace(-math.pi,math.pi,1001)
    maximum=max(np.max(np.abs(quantized_state([a,-a,0,0],counts)[:2]-[a,-a])) for a in angles)
    if maximum>lsb/2+1e-14:
        raise RuntimeError("Encoder quantization check failed")
    motor=FirstOrderActuator(plant.dt,lag,plant.limit,interval_average=True)
    applied=motor.step(np.ones(2))
    increment=-math.expm1(-plant.dt/lag)
    expected_mean=1.-lag/plant.dt*increment
    np.testing.assert_allclose(applied,expected_mean,rtol=1e-14)
    np.testing.assert_allclose(motor.boundary_torque,increment,rtol=1e-14)
    before,after=[],[]
    for seed in cases:
        for delay in margin.DELAYS:
            _,sensor,_,_=prior.reacher.exogenous(np,robots,seed,delay,"r_up")
            for channel in sensor.acquisition:
                if any(arrival-tick!=delay for tick,(arrival,_) in channel.items()):
                    raise ValueError("Added delivery delay calibration failed")
                if delay==0:
                    before.extend(noise for tick,(_,noise) in channel.items() if tick<prior.reacher.SHIFT)
                    after.extend(noise for tick,(_,noise) in channel.items() if tick>=prior.reacher.SHIFT)
    return {"mechanism":"software chain check","encoder_lsb_rad":lsb,"maximum_rounding_error_rad":maximum,
            "unit_step_first_interval_average":expected_mean,"unit_step_first_interval_end":increment,
            "added_packet_delays_ms":[0,40,80],"nominal_software_actuator_time_constant_s":lag,
            "injected_noise_empirical_standard_deviation_rad_before":float(np.std(before)),
            "injected_noise_empirical_standard_deviation_rad_after":float(np.std(after))}


def rollout(robots,plant,observer_factory,model,table,local,profile,alpha,delay,seed):
    plant_seed,sensor,torque,torque_hash=prior.reacher.exogenous(np,robots,seed,delay,"r_up")
    plant.reset(plant_seed)
    initial=plant.state().tolist()
    reference=[plant.amplitudes.tolist(),plant.angular_frequency.tolist(),plant.phases.tolist()]
    identity=prior.reacher.sha(support.encoded({"initial":initial,"reference_parameters":reference,
                                  "sensor":sensor.schedule_sha256,"torque":torque_hash}))
    spec=PROFILES[profile]
    counts=spec["encoder_counts"]
    motor=FirstOrderActuator(plant.dt,spec["actuator_lag_seconds"],plant.limit,interval_average=True)
    observer=observer_factory(plant.info)
    residual=predictor(model,observer) if model is not None else None
    previous=None
    applied=np.zeros(2)
    local_a,local_b,local_c,_=local
    errors,commands,actual,elapsed_ms=[],[],[],[]
    fault=None
    penalty=robots._PENALTY[prior.reacher.TASK]
    for tick in range(prior.reacher.HORIZON):
        state=plant.state()
        started=time.perf_counter_ns()
        sensor_state=quantized_state(state,counts) if counts is not None else state
        raw=robots._feature(sensor,tick,sensor_state,plant.dt,applied)
        estimate=observer(raw)
        if residual is not None:
            estimate+=residual(raw,estimate)
            if previous is not None and tick>=model.cfg.startup_ticks:
                projected=local_a[2:]@previous+local_b[2:]@applied+local_c[2:]
                estimate[2:]=projected+alpha*(estimate[2:]-projected)
            previous=estimate.copy()
        if not np.isfinite(estimate).all():
            fault="nonfinite_estimate"
            break
        command=ff.acceleration_ff_command(plant,estimate,tick,table)
        applied=motor.step(command)
        elapsed_ms.append((time.perf_counter_ns()-started)*1e-6)
        plant.data.qfrc_applied[:]=0.
        plant.data.qfrc_applied[:2]=torque[tick]
        plant.step(applied,tick+1)
        fault=plant.failure(plant.state())
        e=plant.tracking_error(plant.state())
        if not math.isfinite(e):
            fault=fault or "nonfinite_tracking"
        commands.append(command)
        actual.append(applied)
        errors.append(max(penalty,e) if fault and math.isfinite(e) else penalty if fault else e)
        if fault:
            break
    start=prior.reacher.SHIFT
    cmd=np.asarray(commands,dtype=np.float64).reshape(-1,2)[start:]
    act=np.asarray(actual,dtype=np.float64).reshape(-1,2)[start:]
    padded=np.asarray(errors+[max(penalty,errors[-1] if errors else penalty)]*(prior.reacher.HORIZON-len(errors)))
    saturated=int(np.any(np.abs(cmd)>=plant.limit,axis=1).sum())
    applied_saturated=int(np.any(np.abs(act)>=plant.limit,axis=1).sum())
    return {"case_seed":seed,"regime":"r_up","delay":delay,"profile":profile,"exogenous_sha256":identity,
            "failed":fault is not None,"failure_reason":fault,"completed_ticks":len(commands),
            "post_shift_ticks":len(act),"requested_limit_ticks":saturated,"applied_limit_ticks":applied_saturated,
            "command_cost_nm2s":float(np.square(cmd).sum()*plant.dt),
            "host_compute_ms_p99":float(np.quantile(elapsed_ms,.99)) if elapsed_ms else None,
            "host_compute_over_20ms_ticks":sum(x>20 for x in elapsed_ms),
            "metrics":{"tracking_rmse":float(np.sqrt(np.mean(np.square(padded[start:])))),
                       "control_energy":float(np.square(act).sum()*plant.dt),
                       "saturation_fraction":saturated/max(1,len(cmd))}}


def analyze(rows,cases,optimizers):
    by_profile={}
    for name in PROFILES:
        subset=[r for r in rows if r["profile"]==name]
        result=margin.stats.analyze(subset,cases,optimizers,**margin.MARGINS)
        tail={}
        for delay in margin.DELAYS:
            tail[str(delay)]={}
            for arm in (prior.RESIDUAL,prior.KALMAN):
                group=[r for r in subset if r["delay"]==delay and r["arm"]==arm]
                tail[str(delay)][arm]={"exceed_5mm":sum(r["metrics"]["tracking_rmse"]>.005 for r in group),
                                      "n":len(group),"requested_limit_ticks":sum(r["requested_limit_ticks"] for r in group),
                                      "applied_limit_ticks":sum(r["applied_limit_ticks"] for r in group)}
        result["tail_and_saturation"]=tail
        by_profile[name]=result
    identities={}
    for row in rows:
        key=(row["case_seed"],row["delay"])
        if identities.setdefault(key,row["exogenous_sha256"])!=row["exogenous_sha256"]:
            raise RuntimeError("Cross-profile pairing changed")
    return {"by_profile":by_profile,"gates":by_profile["virtual_bench"]["gates"],"cross_profile_pairing_verified":True}


def run(data,parent,threshold,alpha):
    old,hashes,robots,nominal,adaptive,models,_,_=data
    plant=robots._Simulator(prior.reacher.TASK)
    detached=robots._Simulator(prior.reacher.TASK)
    try:
        progress("prepare_inputs",0,begin=CASE_COUNT)
        cases=select_cases(robots,plant,threshold)
        total=len(cases)*len(margin.DELAYS)*len(PROFILES)*(len(models)+1)
        support.new_json("protocol.json",{
            "kind":"software_virtual_2R_bench","created_at_utc":support.now(),
            "parent_protocol_sha256":PARENT_PLAN,"parent_summary_sha256":PARENT_SUMMARY,
            "code_sha256":{f:support.digest(HOME/f) for f in ("run_reacher_bench.py","reacher_virtual_bench.py",
                "run_reacher_ff.py","reacher_accel_ff.py","reacher_margin_stats.py","Reacher_2R_Bench_Pilot.md")},
            "optimizer_seeds":list(models),"checkpoint_sha256":hashes,
            "reference_speed_min_rms_m_s":threshold,"case_selection":"first 32 in seed range satisfying parent fast reference cutoff",
            "case_reference_speed_rms_m_s":cases,"profiles":PROFILES,"delays_ticks":margin.DELAYS,
            "controller":parent["design"]["shared_original_PD"],"feedforward":parent["design"]["added_feedforward"],
            "velocity_innovation_retention":alpha,"r_up_noise_sd_rad":[.001,.003],"regime":"r_up",
            "torque_input":"exact first-order interval mean held across MuJoCo step, known to next observation update",
            "control_cost":"sum over post-shift held mean applied torque squared times control step; includes FF",
            "analysis":margin.stats.analysis_plan(**margin.MARGINS),"primary_profile":"virtual_bench",
            "physical_hardware_run":False,
        })
        pin=support.digest(OUT/"protocol.json")
        support.update(force=True,protocol_sha256=pin,started_at=support.now())
        progress("calibration",0,begin=1)
        calibration=verify_chain(robots,plant,cases)
        support.new_json("virtual_calibration.json",calibration)
        local=robots.nominal_local_model(prior.reacher.TASK)
        tables=ff.build_tables(robots,plant,detached,cases)
        progress("calibration",1)
        progress("paired_feedback",0,begin=total)
        rows=[]
        with (OUT/"feedback.jsonl").open("x",encoding="utf-8",buffering=1) as log:
            for delay in margin.DELAYS:
                for case in cases:
                    for profile in PROFILES:
                        for seed in (None,*models):
                            row=rollout(robots,plant,adaptive if seed is None else nominal,models.get(seed),
                                        tables[case],local,profile,alpha,delay,case)
                            row.update(optimizer_seed=seed,arm=prior.KALMAN if seed is None else prior.RESIDUAL)
                            rows.append(row)
                            support.append(log,row)
                            progress("paired_feedback",len(rows),
                                condition={"delay":delay,"profile":profile,"case_seed":case,"arm":row["arm"]})
    finally:
        plant.close()
        detached.close()
    progress("paired_analysis",0,begin=1)
    result=analyze(rows,tuple(cases),tuple(models))
    support.new_json("analysis.json",result)
    failures=Counter(f"{r['profile']}/{r['arm']}" for r in rows if r["failed"])
    names=("feedback.jsonl","analysis.json","virtual_calibration.json")
    support.new_json("summary.json",{"status":"completed","elapsed_seconds":time.perf_counter()-support.t0,
        "protocol_sha256":pin,"rollouts":len(rows),"paired_scenes":len(cases)*len(margin.DELAYS),
        "checks_passed":result["gates"]["passed"],"failure_counts":dict(failures),
        "result_sha256":{f:support.digest(OUT/f) for f in names}})
    support.update(force=True,status="completed",phase="complete",jobs_completed=1,
                   current_condition=None,total_eta_remaining_seconds_range=None)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only",action="store_true")
    args=parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    inputs=load()
    if args.verify_only:
        (_,_,robots,nominal,_,models,_,_),_,threshold,alpha=inputs
        plant=robots._Simulator(prior.reacher.TASK)
        detached=robots._Simulator(prior.reacher.TASK)
        try:
            case=8401901
            table=ff.build_tables(robots,plant,detached,(case,))[case]
            local=robots.nominal_local_model(prior.reacher.TASK)
            model=next(iter(models.values()))
            standard=ff.speed.DiagnosticSimulator(ff.FeedforwardPlant(plant,table),local,retention=alpha)
            expected=prior.rollout(robots,standard,nominal,model,"r_up",4,case)
            ideal,bench=(rollout(robots,plant,nominal,model,table,local,profile,alpha,4,case) for profile in PROFILES)
            if ideal["metrics"]!=expected["metrics"] or bench["failed"] or bench["exogenous_sha256"]!=ideal["exogenous_sha256"]:
                raise RuntimeError("Virtual chain did not reproduce ideal behavior or preserve pairing")
            calibration=verify_chain(robots,plant,(case,))
        finally:
            plant.close()
            detached.close()
        print(json.dumps({"status":"ready","reference_speed_cutoff":threshold,"virtual_calibration":calibration}))
        return 0
    support.OUT=OUT
    support.t0=support.stage_start=time.perf_counter()
    OUT.mkdir(parents=True,exist_ok=False)
    with (OUT/"worker.log").open("x",encoding="utf-8",buffering=1) as log,redirect_stdout(log),redirect_stderr(log):
        try:
            run(*inputs)
        except Exception as exc:
            traceback.print_exc()
            support.update(force=True,status="needs_attention",error=f"{type(exc).__name__}: {exc}",
                           total_eta_remaining_seconds_range=None)
            return 1
    return 0


if __name__=="__main__":
    raise SystemExit(main())
