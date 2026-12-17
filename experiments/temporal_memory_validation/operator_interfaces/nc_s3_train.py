"""S3 one-shot CPU trainer. Its executable namespace has no held-out input."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import platform
from pathlib import Path
import subprocess
import sys
import time
import uuid

import numpy as np
import torch
from nc_s2b import Journal, now, optimizer_step, save_checkpoint
from nc_s2b_data import build_data, check_zero_equivalence
from nc_s2b_models import normalization
from nc_s3_models import MODEL_NAMES, active_parameter_counts, make_model, frozen_tau_prescription
from nc_robots import metadata

CONTROL=Path('control/s3_20261110')
WORK=Path('runs/s3_20261110')
DRAFT=Path('configs/s3_execution_draft_20261111.json')
PACKAGES=('torch','numpy','mujoco','gymnasium','scipy','ncps')


def sha(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle,'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write_new(path,obj):
    with Path(path).open('x',encoding='utf-8') as stream:
        json.dump(obj,stream,ensure_ascii=False,allow_nan=False,indent=2)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())


def config_for_task(cfg,task):
    return {**cfg,'external_hidden_sizes':cfg['external_hidden_sizes_by_task'][task]}


def build_registry(cfg):
    require_false=('gpu_enabled','formal_test_enabled','reuse_npj_data','reuse_npj_checkpoints','reuse_s2_data','automatic_submission_enabled')
    if cfg['device']!='cpu' or cfg['threads']!=1 or any(cfg.get(k) is not False for k in require_false):
        raise ValueError('Unapproved compute, study, or input policy')
    if (tuple(cfg['models'])!=MODEL_NAMES or cfg['tasks']!=['inverted_pendulum','reacher']
            or cfg['risk_models']!=['learned_static','state_age'] or cfg['validation_ticks']!=150
            or cfg['efficacy_optimizer_seeds_per_task']!=12 or cfg['nominal_risk_optimizer_seeds_per_task']!=128
            or cfg['intervention_scope']!='nominal_and_primary_stress' or cfg['optimizer_steps']!=640):
        raise ValueError('Wrong task, model, condition, or numerical budget')
    rows,lanes,seen=[],{},set()
    for task in cfg['tasks']:
        start=cfg['optimizer_seed_start'][task]
        all_ids=list(range(start,start+128))
        if seen.intersection(all_ids) or min(all_ids)<4_000_000 or max(all_ids)>=5_000_000:
            raise ValueError('Training seed lanes overlap or leave the public training namespace')
        seen.update(all_ids)
        lanes[task]={'efficacy_optimizer_seeds':all_ids[:12],'nominal_risk_optimizer_seeds':all_ids,
                     'training_data_seed':cfg['train_data_seeds'][task]}
        for seed in all_ids:
            for name in cfg['models'] if seed in all_ids[:12] else cfg['risk_models']:
                job=f'{task}__{name}__seed{seed}'
                rows.append(dict(job_id=job,task=task,model=name,optimizer_seed=seed,
                                 selected_checkpoint_path=(WORK/'checkpoints'/f'{job}.pt').as_posix()))
    if len(rows)!=728 or len(set(cfg['train_data_seeds'].values()))!=2 or not all(3_400_000<=s<3_500_000 for s in cfg['train_data_seeds'].values()):
        raise ValueError('Bad independent public training registry')
    return {'schema_version':1,'kind':'nc_s3_training_registry','training_jobs':rows,'design_lanes':lanes}


def current_runtime():
    actual=Path(sys._base_executable).resolve()
    return {'python_version':platform.python_version(),'platform':sys.platform,'machine':platform.machine(),
            'python_base_executable':str(actual),'python_base_sha256':sha(actual),
            'packages':{k:importlib.metadata.version(k) for k in PACKAGES},
            'package_record_sha256':{k:hashlib.sha256(importlib.metadata.distribution(k).read_text('RECORD').encode('utf-8')).hexdigest() for k in PACKAGES}}


def release_preflight(args):
    manifest=args.root/CONTROL/'execution_manifest.json'
    if sha(manifest)!=args.expected_execution_sha256:
        raise RuntimeError('Unanchored execution manifest')
    executor=read(manifest)
    release=Path(args.release_python).resolve()
    env=read(args.root/CONTROL/'public/training_environment.json')
    if (str(release)!=env['release_python']['path'] or sha(release)!=env['release_python']['sha256']
            or sha(args.root/CONTROL/'public/training_environment.json')!=executor['files'][(CONTROL/'public/training_environment.json').as_posix()]
            or sha(args.root/'scripts/nc_s3_release.py')!=executor['files']['scripts/nc_s3_release.py']):
        raise RuntimeError('Verification runtime or verifier is not the anchored version')
    completed=subprocess.run([str(release),'-B',str(args.root/'scripts/nc_s3_release.py'),'--root',str(args.root),'--mode','train',
               '--expected-execution-sha256',args.expected_execution_sha256,'--trust-bundle',str(args.trust_bundle),
               '--expected-trust-sha256',args.expected_trust_sha256],capture_output=True,text=True,encoding='utf-8',timeout=60)
    if completed.returncode:
        raise RuntimeError('Independent train release failed: '+completed.stdout[:1600])
    result=json.loads(completed.stdout)
    if (result['status']!='verified_metadata_only' or result['phase']!='train' or result['train_authorization_verified'] is not True
            or result['holdout_commitment_signature_verified'] is not True or result['execution_manifest_sha256']!=args.expected_execution_sha256
            or result['registered_training_jobs']!=728 or result['holdout_seed_material_accessed']):
        raise RuntimeError('Incomplete independent release')
    if current_runtime()!=env['scientific_runtime']:
        raise RuntimeError('Scientific environment drift; do not continue')
    return result,executor


def run(args):
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='-1':
        raise RuntimeError('CPU-only admission required')
    nonce=os.environ.get('NC_RUN_NONCE','')
    uuid.UUID(nonce)
    release,manifest=release_preflight(args)
    cfg=read(args.root/DRAFT)
    registry=build_registry(cfg)
    if registry!=read(args.root/CONTROL/'registry.json') or registry['training_jobs']!=manifest['training_jobs']:
        raise RuntimeError('Registration differs from reviewed execution manifest')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    work=args.root/WORK
    work.mkdir(parents=True,exist_ok=True)
    write_new(work/'train_claim.json',{'schema_version':1,'kind':'nc_s3_one_shot_train_claim','claimed_at':now(),
                 'execution_manifest_sha256':args.expected_execution_sha256,'run_nonce':nonce,
                 'train_authorization_sha256':release['train_authorization_sha256'],'holdout_seed_material_accessed':False})
    (work/'checkpoints').mkdir(exist_ok=False)
    jobs=registry['training_jobs']
    status=Journal(work/'training_progress.sqlite3',{'status':'running','phase':'train_data','run_nonce':nonce,'pid':os.getpid(),
       'started_at':now(),'jobs_completed':0,'jobs_expected':len(jobs),'optimizer_steps':0,
       'total_optimizer_steps':len(jobs)*cfg['optimizer_steps'],'current_job':None,'heldout_seed_material_accessed':False})
    artifacts,datasets,timings=[],{},[]
    try:
        for task in cfg['tasks']:
            status.emit('train_data',current_task=task)
            tc=config_for_task(cfg,task)
            seed=registry['design_lanes'][task]['training_data_seed']
            eq=check_zero_equivalence(task,tc,seed+1000)
            if not eq['passed']:
                raise RuntimeError('KF zero-equivalence failed for '+task)
            x,k,y,receipt=build_data(task,{**tc,'training_data_seed':seed})
            norm=normalization(x,k,y,metadata(task),tc)
            counts=active_parameter_counts(task,tc,norm)
            p=counts['learned_static']
            if any(abs(n-p)/p>.05 for n in counts.values()):
                raise RuntimeError('Active capacity audit exceeds 5% of matched-static in '+task)
            data=work/f'train_{task}.npz'
            with data.open('xb') as stream:
                np.savez_compressed(stream,raw=x,kf=k,target=y,**norm)
            data_sha=sha(data)
            write_new(work/f'train_{task}_receipt.json',{**receipt,'dataset_sha256':data_sha,
                         'zero_equivalence':eq,'active_trainable_parameters':counts})
            datasets[task]=((torch.from_numpy(x),torch.from_numpy(k),torch.from_numpy(y)),norm,data_sha,receipt['training_only_kf_command_rms'])
        for job in jobs:
            start=time.perf_counter()
            last=start
            task,name,seed=job['task'],job['model'],job['optimizer_seed']
            tc=config_for_task(cfg,task)
            x,norm,data_hash,rms=datasets[task]
            torch.manual_seed(seed)
            np.random.seed(seed)
            model=make_model(name,task,tc,norm)
            opt=torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=cfg['learning_rate'],weight_decay=cfg['weight_decay'])
            rng=np.random.default_rng(seed+1500000)
            status.emit('training',current_job=job['job_id'],current_job_steps=0)
            for step in range(1,cfg['optimizer_steps']+1):
                loss=optimizer_step(model,opt,x,rng,tc)
                status.state['optimizer_steps']+=1
                if time.perf_counter()-last>=10:
                    status.emit('training',current_job_steps=step,train_loss=loss)
                    last=time.perf_counter()
            tape=None
            if name=='state_age' and seed in registry['design_lanes'][task]['efficacy_optimizer_seeds']:
                t=frozen_tau_prescription(model,x[0],x[1],horizon=cfg['validation_ticks'],permutation_seed=seed+1800000,startup=cfg['warmup_ticks'])
                tape={k:torch.as_tensor(t[k]).detach().cpu() for k in ('median_tau','permuted_tau_tape')}
            checkpoint={'schema_version':1,'job_id':job['job_id'],'task':task,'model':name,'optimizer_seed':seed,
                'step':cfg['optimizer_steps'],'state_dict':model.state_dict(),'training_dataset_sha256':data_hash,
                'norm':{k:np.asarray(v).tolist() for k,v in norm.items()},'training_only_kf_command_rms':rms,'tau_prescription':tape}
            path=args.root/job['selected_checkpoint_path']
            digest=save_checkpoint(path,checkpoint)
            artifacts.append({'job_id':job['job_id'],'path':job['selected_checkpoint_path'],'sha256':digest})
            timings.append(time.perf_counter()-start)
            status.state['jobs_completed']+=1
            remaining=len(jobs)-status.state['jobs_completed']
            sec=remaining*float(np.median(timings))
            status.emit('training',current_job_steps=cfg['optimizer_steps'],eta_remaining_seconds_range=[sec*.65,sec*1.75])
        checkpoint_manifest=args.root/CONTROL/'checkpoint_manifest.json'
        write_new(checkpoint_manifest,{'schema_version':1,'kind':'nc_s3_frozen_checkpoint_manifest','frozen_at_utc':now(),
                  'execution_manifest_sha256':args.expected_execution_sha256,'train_authorization_sha256':release['train_authorization_sha256'],
                  'checkpoints':artifacts})
        write_new(work/'train_completion_receipt.json',{'schema_version':1,'kind':'nc_s3_train_completion_receipt','status':'completed',
                  'completed_at_utc':now(),'execution_manifest_sha256':args.expected_execution_sha256,
                  'train_authorization_sha256':release['train_authorization_sha256'],'checkpoint_manifest_sha256':sha(checkpoint_manifest),
                  'completed_training_jobs':len(artifacts)})
        status.emit('train_complete',status='completed',current_job=None,eta_remaining_seconds_range=[0.,0.])
    except BaseException as error:
        status.emit(status='needs_attention',error=f'{type(error).__name__}: {error}')
        raise
    finally:
        status.db.close()


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--expected-execution-sha256',required=True)
    p.add_argument('--trust-bundle',type=Path,required=True)
    p.add_argument('--expected-trust-sha256',required=True)
    p.add_argument('--release-python',type=Path,required=True)
    args=p.parse_args()
    args.root=args.root.resolve()
    run(args)
