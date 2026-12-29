"""Public-flight offline replay of robust causal innovation adaptation."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
import csv
import hashlib
import json
import math
import os
import sys
import time
import traceback
import urllib.request
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PREVIOUS = ROOT / "nc_flight_replay_20261123"
OUT = HERE / "outputs"
SRC = HERE / "source"
COMMIT = "934a1ab92c458cad99c9278a5cb63bf68af6e56c"
CONDITIONS = ("nominal", "R_step", "outliers")
DELAYS = (0., .04, .08)
TRAIN_IDS = [f"B2_circle_{s}_rep2" for s in ("slow","medium","fast")] + [f"B8_star_{s}_rep1" for s in ("slow","medium","fast")]
TEST_IDS = [f"B2_circle_{s}_rep1" for s in ("slow","medium","fast")] + [f"B8_star_{s}_rep2" for s in ("slow","medium","fast")]
START = time.time()

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def write(name, value):
    p = OUT / name
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf8")
    os.replace(tmp, p)

def status(stage, done, total, **extra):
    elapsed = time.time() - START
    eta = elapsed / done * (total-done) if done else None
    record = {"status":stage, "completed":done, "total":total, "pid":os.getpid(),
              "updated_at_utc":datetime.now(timezone.utc).isoformat(),
              "elapsed_seconds":round(elapsed,1), "estimated_remaining_seconds":round(eta,1) if eta else None,
              "scope":"Recorded motion; injected packet noise/delay; offline estimator, no physical closed loop.", **extra}
    write("status.json",record)
    (OUT / "progress.html").write_text('<meta charset="utf-8"><meta http-equiv="refresh" content="5"><title>NanoBench replay</title><h2>Recorded-flight replay</h2><pre>'+json.dumps(record,indent=2)+'</pre>',encoding="utf8")

def fetch():
    tree = json.loads((PREVIOUS / "source/github_tree.json").read_bytes())
    index = {entry["path"]: entry for entry in tree["tree"]}
    files = []
    for fid in TEST_IDS:
        for suffix in (".csv", "_metadata.yaml"):
            remote = f"datasets/dataset/{fid}{suffix}"
            target = SRC / f"{fid}{suffix}"
            target.parent.mkdir(parents=True,exist_ok=True)
            if not target.exists():
                url = f"https://raw.githubusercontent.com/syediu/nanobench/{COMMIT}/{remote}"
                with urllib.request.urlopen(url,timeout=60) as response:
                    data = response.read()
                target.write_bytes(data)
            data = target.read_bytes()
            blob = hashlib.sha1(b"blob "+str(len(data)).encode()+b"\0"+data).hexdigest()
            if blob != index[remote]["sha"]: raise ValueError(f"Git blob mismatch {remote}")
            files.append({"path":remote,"sha256":hashlib.sha256(data).hexdigest(),"git_blob_sha1":blob})
    return files

def load(fid, train):
    p = PREVIOUS / "source/datasets/dataset" / f"{fid}.csv" if train else SRC / f"{fid}.csv"
    arr=np.loadtxt(p,delimiter=",",skiprows=1,usecols=(0,1,2,3))
    if not np.isfinite(arr).all() or not (np.diff(arr[:,0])>0).all(): raise ValueError(fid)
    absolute=(float(arr[0,0]),float(arr[-1,0]))
    arr[:,0]-=arr[0,0]
    return arr[:,0],arr[:,1:],absolute

def channel(fid,t,p,condition,rep):
    seed=int.from_bytes(hashlib.sha256(f"nme_20261124|{fid}|{condition}|{rep}".encode()).digest()[:8],"little")
    rng=np.random.default_rng(seed)
    idx=[]; i=0
    while i<len(t):
        idx.append(i); i += 1+int(rng.random()<.2)
    acq=np.asarray(idx)
    sigma=np.full(len(acq),.01)
    if condition=="R_step": sigma[t[acq]>=.45*t[-1]]=.05
    y=p[acq]+rng.normal(size=(len(acq),3))*sigma[:,None]
    if condition=="outliers":
        hit=rng.random(len(acq))<.02
        y[hit]+=rng.normal(0,.1,size=(int(hit.sum()),3))
    jitter=rng.integers(0,2,size=len(acq))*.01
    # Preserve acquisition order with the recorded, slightly nonuniform timing.
    jitter=np.maximum.accumulate(t[acq]+jitter)-t[acq]
    return acq,y,jitter

def replay(t,truth,acq,y,jitter,delay,q,r,tau,clip):
    arrivals=t[acq]+delay+jitter
    if np.any(np.diff(arrivals)<-1e-5): raise ValueError("out-of-order packet")
    pos=np.zeros(3); vel=np.zeros(3)
    p00,p01,p11=r,0.,1.
    last=0.; r_est=r; j=0; started=False
    pred=np.zeros_like(truth)
    for i,now in enumerate(t):
        while j<len(acq) and arrivals[j]<=now+1e-8:
            when=t[acq[j]]
            if not started:
                pos=y[j].copy(); last=when; started=True
            else:
                dt=when-last
                pos+=dt*vel
                p00+=2*dt*p01+dt*dt*p11+q*dt**3/3
                p01+=dt*p11+q*dt**2/2
                p11+=q*dt
                innovation=y[j]-pos
                if clip:
                    std=math.sqrt(p00+r_est)
                    innovation=np.clip(innovation,-clip*std,clip*std)
                a,b=p00,p01
                k0,k1=a/(a+r_est),b/(a+r_est)
                pos+=k0*innovation
                vel+=k1*innovation
                p00=(1-k0)*a; p01=(1-k0)*b; p11-=k1*b
                if tau is not None:
                    decay=math.exp(-dt/tau)
                    proxy=float(innovation@innovation/3)-a
                    r_est=min(.01,max(.000025,decay*r_est+(1-decay)*proxy))
                last=when
            j+=1
        if started: pred[i]=pos+(now-last)*vel
    distances=np.linalg.norm(pred[t>=2]-truth[t>=2],axis=1)
    return float(np.sqrt(np.mean(distances**2)))

def worker(item):
    fid,train,condition,rep,delay,candidates=item
    t,p,_=load(fid,train)
    acq,y,jitter=channel(fid,t,p,condition,rep)
    result=[]
    for model,q,r,tau,clip in candidates:
        value=replay(t,p,acq,y,jitter,delay,q,r,tau,clip)
        result.append({"flight_id":fid,"condition":condition,"rep":rep,"delay_ms":int(delay*1000),
                       "model":model,"q":q,"r":r,"tau":tau,"clip":clip,"rmse_m":value})
    return result

def run_jobs(jobs,stage,offset,total):
    rows=[]; done=offset
    with ProcessPoolExecutor(max_workers=6) as pool:
        futures=[pool.submit(worker,j) for j in jobs]
        for future in as_completed(futures):
            output=future.result()
            rows.extend(output); done+=len(output)
            status(stage,done,total,latest=output[0]["flight_id"])
    return rows,done

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((PREVIOUS/"download_manifest.json").read_bytes())
    for item in manifest["files"]:
        if sha(PREVIOUS/"source"/item["path"])!=item["sha256"]: raise ValueError("Previous source hash")
    protocol={"locked_at_utc":datetime.now(timezone.utc).isoformat(),"kind":"offline prospective development replay",
      "source_commit":COMMIT,"old_source_manifest_sha256":sha(PREVIOUS/"download_manifest.json"),"code_sha256":sha(__file__),
      "calibration_flights":TRAIN_IDS,"new_evaluation_flights":TEST_IDS,
      "algorithm":"Robust adaptive-R KF clips each coordinate of innovation at 3 predictive standard deviations before state and EWMA R updates; 3 is fixed beforehand. Same timestamp-aware constant velocity prediction, covariance and packet interface.",
      "baselines":"Fixed covariance KF; uncensored adaptive-R KF. q grid [.03,.3,3], R fixed grid [.0001,.0009,.0025], tau adaptive grid [.2,.8]. Both adaptive-R start .0001. Each independently calibrated over same conditions and equal flight weights.",
      "calibration":"all three stress types at 40ms synthetic delay and replicate 22, six previously used training flights",
      "evaluation":"three stress types, 0/40/80ms synthetic added delay, two corruption replicates 220,221, six new recorded flights, score current state after 2 seconds.",
      "timing":"CSV timestamps represent real recorded sampling; acquisition thinning, delay, jitter, noise and outliers are synthetically injected. Synthetic arrivals are made nondecreasing in acquisition order via a cumulative maximum.",
      "units":"3D Vicon position RMSE m; cluster uncertainty resamples flights, with replicates averaged inside flight",
      "limitations":"No controller re-execution, measured latency, physical closed loop, model novelty claim, or untouched formal holdout."}
    if (OUT/"protocol.json").exists(): raise RuntimeError("Use a new output folder for a fresh locked run")
    write("protocol.json",protocol)
    status("fetch_pinned_public_inputs",0,1)
    files=fetch()
    write("download_manifest.json",{"source_commit":COMMIT,"files":files})
    audit=[]
    for fid in TRAIN_IDS+TEST_IDS:
        t,p,(a,b)=load(fid,fid in TRAIN_IDS)
        audit.append({"flight_id":fid,"split":"train" if fid in TRAIN_IDS else "new_evaluation",
                      "start":a,"end":b,"rows":len(t),"median_dt":float(np.median(np.diff(t))),
                      "position_sha256":hashlib.sha256(np.round(p,9).tobytes()).hexdigest()})
    if len({x["position_sha256"] for x in audit})!=12: raise ValueError("duplicate flights")
    for i,a in enumerate(audit):
        for b in audit[i+1:]:
            if not (a["end"]<b["start"] or b["end"]<a["start"]): raise ValueError(f"overlap {a['flight_id']} {b['flight_id']}")
    write("flight_audit.json",{"flights":audit,"non_overlapping":True})
    candidates=[]
    for q in (.03,.3,3.):
        for r in (.0001,.0009,.0025): candidates.append(("fixed",q,r,None,None))
        for tau in (.2,.8):
            candidates.append(("adaptive_R",q,.0001,tau,None))
            candidates.append(("robust_adaptive_R",q,.0001,tau,3.))
    total=6*3*len(candidates)+6*3*3*2*3
    jobs=[(fid,True,cond,22,.04,candidates) for fid in TRAIN_IDS for cond in CONDITIONS]
    rows,done=run_jobs(jobs,"calibration",0,total)
    best={}
    for model in ("fixed","adaptive_R","robust_adaptive_R"):
        keys={(x["q"],x["r"],x["tau"],x["clip"]) for x in rows if x["model"]==model}
        vals=[(float(np.mean([x["rmse_m"] for x in rows if x["model"]==model and (x["q"],x["r"],x["tau"],x["clip"])==key])),key) for key in keys]
        score,key=min(vals,key=lambda pair:pair[0])
        best[model]={"params":key,"mean_calibration_rmse_m":score}
    write("calibration.json",{"selected":best,"all_rows":rows})
    chosen=[(m,*best[m]["params"]) for m in best]
    jobs=[(fid,False,c,rep,d,chosen) for fid in TEST_IDS for c in CONDITIONS for rep in (220,221) for d in DELAYS]
    rows,done=run_jobs(jobs,"new_flight_paired_evaluation",done,total)
    with (OUT/"results.csv").open("w",newline="",encoding="utf8") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys()); writer.writeheader(); writer.writerows(rows)
    aggregates=[]
    rng=np.random.default_rng(20261124)
    for cond in CONDITIONS:
        for delay in (0,40,80):
            per=[]
            for fid in TEST_IDS:
                means={m:np.mean([v["rmse_m"] for v in rows if v["flight_id"]==fid and v["model"]==m and v["delay_ms"]==delay and v["condition"]==cond]) for m in best}
                per.append(means)
            for model in ("fixed","robust_adaptive_R"):
                differences=np.array([x[model]-x["adaptive_R"] for x in per])
                boot=differences[rng.integers(0,6,(10000,6))].mean(axis=1)
                aggregates.append({"condition":cond,"delay_ms":delay,"candidate":model,
                    "mean_candidate_rmse_m":float(np.mean([x[model] for x in per])),
                    "mean_adaptive_rmse_m":float(np.mean([x["adaptive_R"] for x in per])),
                    "mean_difference_m":float(differences.mean()),"flight_cluster_95_m":np.quantile(boot,[.025,.975]).tolist(),
                    "flight_count":6,"channel_replicates":2})
    write("summary.json",{"status":"completed","elapsed_seconds":round(time.time()-START,2),
         "calibration_runs":6*3*len(candidates),"evaluation_runs":len(rows),"aggregates":aggregates,
         "hashes":{name:sha(OUT/name) for name in ("protocol.json","download_manifest.json","flight_audit.json","calibration.json","results.csv")},
         "scope":protocol["limitations"]})
    status("completed",done,total)

if __name__=="__main__":
    try: main()
    except Exception as e:
        OUT.mkdir(parents=True,exist_ok=True)
        status("failed",0,1,error=str(e))
        (OUT/"error.txt").write_text(traceback.format_exc(),encoding="utf8")
        raise
