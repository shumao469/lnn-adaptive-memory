"""Recompute fixed-action observation kernels with double precision."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import probe_tau as probe

np, torch, linear = probe.np, probe.torch, probe.linear
TARGET = probe.OUT / "kernel_precision_float64.json"
SOURCE = 212
LAGS = 60
EPS = (0.001, 0.0005)


def history(cfg, tape, perturb):
    """Capture-time payloads, then replay only causally received observations."""
    events = {}
    for p in tape.packets:
        source = p.source_tick
        y = float(tape.truth[source,0] + tape.measurement_increments[source])
        value = y + perturb if source == SOURCE else y
        events.setdefault(p.arrival_tick, []).append(
            linear.Packet(source,p.arrival_tick,value,p.quality,p.quality_present)
        )
    observer = linear.DelayedKalman(cfg)
    raw = np.zeros((cfg.horizon,len(linear.FEATURES)),dtype=np.float64)
    kf = np.zeros((cfg.horizon,2),dtype=np.float64)
    latest = None
    for k in range(cfg.horizon):
        action = float(tape.action[k-1]) if k else 0.
        received = events.get(k,())
        newest = max(received,key=lambda p:p.source_tick,default=None)
        fresh = newest is not None and (latest is None or newest.source_tick > latest.source_tick)
        if fresh:
            latest = newest
        kf[k],_ = observer.step(k,action,received)
        age = (k-latest.source_tick)*cfg.dt if latest else (k+1)*cfg.dt
        raw[k] = [latest.value if latest else 0.,latest is not None,fresh,age,cfg.dt,action,
                  latest.quality if latest else 0.,latest.quality_present if latest else 0.]
    return raw,kf


def contrasts(series, arrival, dt):
    if not np.array_equal(series[:,:arrival],np.broadcast_to(series[0,:arrival],series[:,:arrival].shape)):
        raise ValueError("Precision replay changed a pre-delivery estimate")
    a,b = [(series[2*i,arrival:arrival+LAGS]-series[2*i+1,arrival:arrival+LAGS])/(2*eps)
           for i,eps in enumerate(EPS)]
    position = a[:,0]
    gain = float(position[0])
    area = float(np.sum(np.abs(position))*dt)
    age = (np.arange(LAGS)+arrival-SOURCE)*dt
    cent = float(np.dot(age,np.abs(position))*dt/area)
    rel = float(np.linalg.norm(position-b[:,0])/np.linalg.norm(position))
    return {"arrival_position_sensitivity":gain,"position_kernel_area_seconds":area,
            "weighted_physical_age_seconds":cent,"halving_relative_l2":rel},position


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    cfg,train_ids,ids,bank,hashes = probe.load_inputs()
    source_plan = probe.OUT / "protocol.json"
    plan_raw = source_plan.read_bytes()
    plan = json.loads(plan_raw)
    if plan["checkpoint_sha256"] != hashes or plan["kernel_source_tick"] != SOURCE:
        raise ValueError("Precision check does not match the paired probe")
    raw_train,kf_train = probe.calibrate_bank(cfg,train_ids)
    for opt in ids:
        bank[opt][probe.CLAMP],_ = probe.clamp_model(bank[opt][probe.REGULAR],raw_train,kf_train)
        bank[opt] = {arm: copy.deepcopy(m).double().eval() for arm,m in bank[opt].items()}
    case = plan["case_seeds"][0]
    details = []
    for r,d in probe.CELLS:
        t = linear.generate_tape(cfg,r,d,case)
        a = next(p.arrival_tick for p in t.packets if p.source_tick == SOURCE)
        tapes = [history(cfg,t,sign*eps) for eps in EPS for sign in (1,-1)]
        raw,kf = (np.stack([row[i] for row in tapes]) for i in (0,1))
        base = linear.rollout(cfg,t)
        r0,k0 = history(cfg,t,0.)
        if not (np.array_equal(base["raw"],r0.astype(np.float32))
                and np.array_equal(base["kf"],k0.astype(np.float32))):
            raise ValueError("Float64 replay differs from established causal implementation")
        kf_scalar,kf_kernel = contrasts(kf,a,cfg.dt)
        raw_tensor,kf_tensor = map(torch.from_numpy,(raw,kf))
        for opt in ids:
            metrics,curves = {},{}
            with torch.inference_mode():
                for arm,m in bank[opt].items():
                    estimates = (kf_tensor+m(raw_tensor,kf_tensor)).numpy()
                    metrics[arm],curves[arm] = contrasts(estimates,a,cfg.dt)
            details.append({"regime":r,"delay":d,"case_seed":case,"optimizer_seed":opt,
                            "fixed_kf":kf_scalar,"arms":metrics,
                            "static_to_adaptive_kernel_l2_relative_to_fixed_kf":float(
                                np.linalg.norm(curves["learned_static"]-curves[probe.REGULAR])/np.linalg.norm(kf_kernel)),
                            "clamp_to_adaptive_kernel_l2_relative_to_fixed_kf":float(
                                np.linalg.norm(curves[probe.CLAMP]-curves[probe.REGULAR])/np.linalg.norm(kf_kernel))})
    result = {"status":"completed_float64_probe","plan_sha256":probe.sha(plan_raw),"kernel_groups":len(details),
              "scope":"same fixed open-loop histories and trained parameters promoted to float64 for numerical sensitivity",
              "maximum_adaptive_step_halving_discrepancy": max(x["arms"][probe.REGULAR]["halving_relative_l2"] for x in details),
              "median_static_to_adaptive_kernel_l2_relative_to_fixed_kf":float(np.median([
                  x["static_to_adaptive_kernel_l2_relative_to_fixed_kf"] for x in details])),
              "median_clamp_to_adaptive_kernel_l2_relative_to_fixed_kf":float(np.median([
                  x["clamp_to_adaptive_kernel_l2_relative_to_fixed_kf"] for x in details])),
              "details":details}
    with TARGET.open("xb") as stream:
        stream.write(probe.pilot.encoded(result))
    print(json.dumps({k:v for k,v in result.items() if k!="details"},allow_nan=False))


if __name__ == "__main__":
    main()
