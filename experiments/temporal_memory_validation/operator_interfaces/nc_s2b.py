"""NC-only qualification with a conditional, bounded development calibration branch."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import sqlite3
import sys
import time
import uuid

import numpy as np
import torch

from nc_robots import Condition, metadata
from nc_s2b_data import build_data, check_zero_equivalence, evaluate_pair
from nc_s2b_models import ADAPTIVE, STATIC, ResidualObserver, normalization, residual_factory

RUN = 's2b_20261110'


def now():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def new_json(path, obj):
    with Path(path).open('x', encoding='utf-8') as stream:
        json.dump(obj, stream, ensure_ascii=False, allow_nan=False, indent=2)


class Journal:
    def __init__(self, path, initial):
        self.db = sqlite3.connect(path, timeout=10)
        if self.db.execute('PRAGMA journal_mode=WAL').fetchone()[0].lower() != 'wal':
            raise RuntimeError('WAL unavailable')
        self.db.execute('PRAGMA synchronous=FULL')
        self.db.execute('CREATE TABLE IF NOT EXISTS events(id INTEGER PRIMARY KEY, created_at TEXT NOT NULL, payload_json TEXT NOT NULL)')
        self.db.commit()
        self.state = initial

    def emit(self, phase=None, **patch):
        if phase:
            self.state['phase'] = phase
        self.state.update(patch, updated_at=now())
        with self.db:
            self.db.execute('INSERT INTO events(created_at,payload_json) VALUES (?,?)', (self.state['updated_at'],json.dumps(self.state,allow_nan=False,ensure_ascii=False)))


def config_check(cfg, design):
    negative = ('gpu_enabled','formal_test_enabled','formal_s3_execution_enabled','automatic_submission_enabled',
                'reuse_npj_data','reuse_npj_checkpoints','reuse_s2_data')
    if cfg['device'] != 'cpu' or cfg['threads'] != 1 or any(cfg.get(k) is not False for k in negative):
        raise ValueError('Only isolated one-thread CPU development is permitted')
    gate = design['s2b_development_gate']
    if cfg['tasks'] != gate['tasks'] or cfg['models'] != gate['arm_pair'] or cfg['models'] != [STATIC,ADAPTIVE]:
        raise ValueError('Task or arm differs from the locked gate')
    seeds = cfg['qualification_optimization_seeds'] + cfg['variance_additional_optimization_seeds']
    if len(set(seeds)) != 8 or len(seeds) != 8 or len(cfg['qualification_optimization_seeds']) != 3:
        raise ValueError('Wrong staged optimization seed registry')
    if cfg['validation_conditions'] != gate['qualification_conditions'] or cfg['validation_episodes_per_condition'] != 16:
        raise ValueError('Wrong locked qualification cases')
    if cfg['validation_ticks'] != design['confirmatory_design']['horizon_control_ticks_each_task'] or cfg['warmup_ticks'] != 24:
        raise ValueError('Wrong locked horizon or startup')
    if not 0 < cfg['sequence_length'] <= cfg['train_ticks'] or cfg['optimizer_steps'] < 1 or cfg['checkpoint_interval'] < 1:
        raise ValueError('Invalid optimizer configuration')
    # Check registered public identifiers as well as the private train spawn domain.
    banks = [cfg[k] for k in ('training_data_seed','qualification_episode_seed','calibration_episode_seed','equivalence_episode_seed')]
    used = set()
    for base in banks:
        for ti in range(len(cfg['tasks'])):
            for value in range(base + ti*cfg['per_task_seed_offset'],base + ti*cfg['per_task_seed_offset'] + cfg['train_episodes']):
                if value in used or value < 2_000_000:
                    raise ValueError('Dataset seeds overlap or leave the NC S2b namespace')
                used.add(value)


def verify_source(root, config, cfg):
    manifest_file = root/'configs/s2b_launch_20261110.json'
    expected = os.environ.get('NC_S2B_LAUNCH_MANIFEST_SHA256')
    if not expected or sha(manifest_file) != expected or os.environ.get('CUDA_VISIBLE_DEVICES') != '-1':
        raise RuntimeError('Launch manifest or CPU-only environment missing')
    manifest = read(manifest_file)
    required = {'configs/s2b_20261110.json','configs/stage3_20261110.json','scripts/nc_s2b.py','scripts/nc_s2b_models.py',
                'scripts/nc_s2b_data.py','scripts/nc_s2b_stats.py','scripts/nc_robots.py','scripts/nc_stage2_classical.py'}
    if (manifest.get('schema_version') != 1 or manifest.get('approved_scope') != 'cpu_development_only'
            or not required <= manifest['files'].keys() or config != root/'configs/s2b_20261110.json'):
        raise RuntimeError('Unapproved launch identity')
    for rel, digest in manifest['files'].items():
        path = (root/rel).resolve()
        if not path.is_relative_to(root) or sha(path) != digest:
            raise RuntimeError('Source drift: '+rel)
    if sha(root/'configs/stage3_20261110.json') != cfg['s3_science_lock_sha256']:
        raise RuntimeError('S3 science lock changed')
    return manifest


def optimizer_step(model, opt, tensors, rng, cfg):
    x,k,y = tensors
    b, n = cfg['batch_size'], cfg['sequence_length']
    ep = rng.integers(len(x),size=b)
    start = rng.integers(x.shape[1]-n+1,size=b)
    time_idx = start[:,None]+np.arange(n)[None]
    pred = model(x[ep[:,None],time_idx],k[ep[:,None],time_idx])
    # All ticks, including startup, are directly supervised.
    loss = ((pred-y[ep[:,None],time_idx])/model.residual_rms).square().mean()
    if not torch.isfinite(loss):
        raise FloatingPointError('Nonfinite residual regression loss')
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
    opt.step()
    return float(loss.detach())


def init_model(arm, task, cfg, norm, seed):
    torch.manual_seed(seed)
    model = ResidualObserver(arm,metadata(task),cfg,norm)
    opt = torch.optim.AdamW(model.parameters(),lr=cfg['learning_rate'],weight_decay=cfg['weight_decay'])
    return model,opt


def save_checkpoint(path, payload):
    with path.open('xb') as stream:
        torch.save(payload,stream)
        stream.flush()
        os.fsync(stream.fileno())
    return sha(path)


def canonical_condition(row, design):
    if row == 'nominal':
        return 'nominal'
    s = design['confirmatory_design']['primary_stress_cell']
    g = design['confirmatory_design']['factorial_grid']
    return Condition(gap_min=s['acquisition_gap_ticks'][0],gap_max=s['acquisition_gap_ticks'][1],
                     delay_min=s['delivery_delay_ticks'][0],delay_max=s['delivery_delay_ticks'][1],
                     dropout=s['packet_drop_probability'],noise_sd=g['noise_sd_native_position_units'],
                     mass_scale=s['mass_scale'],damping_scale=s['damping_scale'],shift_fraction=g['dynamics_change_fraction'])


def smoke(cfg):
    tiny = {**cfg,'train_episodes':4,'train_ticks':48,'validation_ticks':32,'batch_size':2}
    for task in cfg['tasks']:
        eq = check_zero_equivalence(task,cfg,cfg['equivalence_episode_seed'])
        assert eq['passed'], eq
        x,k,y,receipt = build_data(task,tiny)
        norm = normalization(x,k,y,metadata(task),cfg)
        for arm in cfg['models']:
            model,opt = init_model(arm,task,cfg,norm,84101)
            xx,kk,yy = [torch.from_numpy(z) for z in (x,k,y)]
            with torch.inference_mode():
                assert torch.count_nonzero(model(xx[:1],kk[:1])) == 0
            loss = optimizer_step(model,opt,(xx,kk,yy),np.random.default_rng(11),tiny)
            row = evaluate_pair(task,tiny,residual_factory(model),'combined',cfg['qualification_episode_seed'],receipt['training_only_kf_command_rms'])
            assert math.isfinite(row['tracking_rmse']) and row['completed_steps'] == tiny['validation_ticks']
            print(json.dumps({'task':task,'arm':arm,'loss':loss,'rollout_steps':row['completed_steps'],'zero_equivalence_passed':True}),flush=True)


def main(root,config,smoke_only):
    cfg, design = read(config),read(root/'configs/stage3_20261110.json')
    config_check(cfg,design)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    if smoke_only:
        smoke(cfg)
        return
    from nc_s2b_stats import qualify, variance_calibration

    manifest = verify_source(root,config,cfg)
    nonce = os.environ.get('NC_RUN_NONCE','')
    uuid.UUID(nonce)
    work = root/'runs'/RUN
    work.mkdir(parents=True,exist_ok=True)
    new_json(work/'worker_identity.json',{'pid':os.getpid(),'nonce':nonce,'source_manifest':manifest,'python':sys.version,
             'packages':{k:importlib.metadata.version(k) for k in ('torch','numpy','mujoco','gymnasium','scipy')},
             'created_at':now(),'npj_inputs_read':False,'prior_s2_outcomes_read':False,'formal_test_started':False})
    initial = cfg['qualification_optimization_seeds']
    extra = cfg['variance_additional_optimization_seeds']
    tasks,arms,conds = cfg['tasks'],cfg['models'],cfg['validation_conditions']
    steps, per_cell = cfg['optimizer_steps'],cfg['validation_episodes_per_condition']
    jobs_q = len(initial)*len(tasks)*len(arms)
    jobs_v = len(extra)*len(tasks)*len(arms)
    rolls_per = per_cell*len(conds)
    specs = lambda ids: [dict(task=t,optimization_seed=s,variant=a) for t in tasks for s in ids for a in arms]
    new_json(work/'registry.json',{'initial':specs(initial),'conditional_extra':specs(extra),'scope':cfg['scope'],
                                  'case_seed_banks':{k:cfg[k] for k in ('qualification_episode_seed','calibration_episode_seed')}})
    stamp = time.perf_counter()
    j = Journal(work/'progress.sqlite3',{'status':'running','pid':os.getpid(),'run_nonce':nonce,'started_at':now(),
        'jobs_completed':0,'jobs_expected':jobs_q,'optimizer_steps':0,'total_optimizer_steps':jobs_q*steps,
        'current_job_steps':0,'qualification_rollouts_completed':0,'qualification_rollouts_expected':jobs_q*rolls_per,
        'qualification_pairs_completed':0,'qualification_pairs_expected':jobs_q*rolls_per//2,
        'classical_rollouts_completed':0,'classical_rollouts_expected':len(tasks)*rolls_per,
        'qualification_gate':'pending','variance_gate':'conditional_not_started','s3_gate':'not_released',
        'formal_test_started':False,'npj_reruns_launched':0,'device':'cpu','threads':1,'results_path':str(work)})
    data, kf, equivalent = {},{},{}
    job_results, saved, engagement = [],{},{}
    durations, optimizer_profiles, classical_durations = [],[],[]

    def q_eta():
        remaining = jobs_q - j.state['jobs_completed']
        if durations:
            sec = float(np.median(durations))
            label = '完成任务实测训练＋资格闭环耗时；剩余初始阶段'
        elif optimizer_profiles and classical_durations:
            sec = float(np.mean(optimizer_profiles))*steps+2.5*float(np.mean(classical_durations))*rolls_per
            label = '容量实测：优化步与完整经典闭环；待首个完整任务校准'
        else:
            return {}
        return dict(eta_remaining_seconds_range=[max(0.,remaining)*sec*.72,max(0.,remaining)*sec*1.65],eta_basis=label)

    def v_eta():
        remaining_jobs = jobs_v - j.state['variance_jobs_completed']
        remaining_exact = j.state['variance_rollouts_expected'] - max(jobs_v*rolls_per,j.state['variance_rollouts_completed'])
        sec = float(np.median(durations))*remaining_jobs + float(np.mean(classical_durations))*3.*remaining_exact
        return dict(eta_remaining_seconds_range=[max(0.,sec)*.70,max(0.,sec)*1.70],eta_basis='初始资格阶段实测；额外训练和全时域校准')

    def episode_seeds(task,key):
        base = cfg[key]+tasks.index(task)*cfg['per_task_seed_offset']
        return list(range(base,base+per_cell))

    def run_job(task,seed,arm,variance=False):
        job_id = f'{task}__{arm}__seed{seed}'
        dest = work/'jobs'/job_id
        dest.mkdir(parents=True,exist_ok=False)
        tensors,norm,rms,data_hash = data[task]
        model,opt = init_model(arm,task,cfg,norm,seed)
        rng = np.random.default_rng(seed+3100000)
        phase = 'variance_training' if variance else 'training'
        start = last = time.perf_counter()
        j.emit(phase,current_job=job_id,current_job_steps=0)
        for step in range(1,steps+1):
            loss = optimizer_step(model,opt,tensors,rng,cfg)
            j.state['optimizer_steps'] += 1
            if step % cfg['checkpoint_interval'] == 0 or step == steps:
                path = dest/f'step_{step:06d}.pt'
                final_hash = save_checkpoint(path,{'model':model.state_dict(),'optimizer':opt.state_dict(),'step':step,'job_id':job_id,
                            'numpy_rng':rng.bit_generator.state,'torch_rng':torch.get_rng_state(),'data_sha256':data_hash,'config_sha256':sha(config)})
            if time.perf_counter()-last >= 5:
                j.emit(phase,current_job_steps=step,training_loss=loss)
                last = time.perf_counter()
        result = {'task':task,'variant':arm,'optimization_seed':seed,'job_id':job_id,'base':{},
                  'checkpoint_sha256':final_hash,'train_data_sha256':data_hash,'development_only':True,
                  'active_trainable_parameters':sum(p.numel() for p in model.parameters() if p.requires_grad)}
        predictor = residual_factory(model)
        for cond in conds:
            j.emit('variance_qualification' if variance else 'qualification',current_job_steps=steps,current_condition=cond)
            rr = []
            for case in episode_seeds(task,'qualification_episode_seed'):
                rr.append(evaluate_pair(task,cfg,predictor,cond,case,rms))
                j.state['variance_rollouts_completed' if variance else 'qualification_rollouts_completed'] += 1
            result['base'][cond] = rr
            j.emit()
        combine = result['base']['combined']
        engagement[(task,seed,arm)] = {'changed_ticks':sum(r['changed_ticks'] for r in combine),
             'eligible_ticks':sum(r['eligible_ticks'] for r in combine),'training_only_kf_command_rms':rms}
        result['command_engagement'] = engagement[(task,seed,arm)]
        result['wall_seconds'] = time.perf_counter()-start
        new_json(dest/'development_result.json',result)
        matched = next((r for r in job_results if r['task'] == task and r['optimization_seed'] == seed),None)
        if matched is not None:
            match_keys = ('seed','task','condition','condition_spec','initial_state','horizon','schedule_sha256','dynamics_shift_tick')
            if not all(all(first[key] == second[key] for key in match_keys) for cond in conds
                       for first,second in zip(matched['base'][cond],result['base'][cond],strict=True)):
                raise RuntimeError('Pair matching failed: '+job_id)
            j.state['variance_pairs_completed' if variance else 'qualification_pairs_completed'] += rolls_per
        job_results.append(result)
        saved[(task,seed,arm)] = (path,final_hash)
        if variance:
            j.state['variance_jobs_completed'] += 1
        else:
            j.state['jobs_completed'] += 1
            durations.append(result['wall_seconds'])
        j.emit(**(v_eta() if variance else q_eta()))

    def gate(ids):
        eligible_rows = [r for r in job_results if r['optimization_seed'] in ids]
        return qualify({'jobs':eligible_rows,'kf':kf,'zero_residual_equivalence':equivalent},engagement,
                       {**cfg,'stage3_protocol':design,'active_optimization_seeds':ids})

    try:
        for task in tasks:
            j.emit('equivalence',current_task=task)
            eq = check_zero_equivalence(task,cfg,cfg['equivalence_episode_seed']+tasks.index(task)*cfg['per_task_seed_offset'])
            equivalent[task] = bool(eq['passed'])
            new_json(work/f'zero_equivalence_{task}.json',eq)
            if not equivalent[task]:
                raise RuntimeError('Zero residual is not bit-exact for '+task)
            j.emit('data_generation',zero_residual_equivalence=equivalent)
            x,k,y,receipt = build_data(task,{**cfg,'training_data_seed':cfg['training_data_seed']+tasks.index(task)*cfg['per_task_seed_offset']})
            norm = normalization(x,k,y,metadata(task),cfg)
            archive = work/f'train_{task}.npz'
            with archive.open('xb') as stream:
                np.savez_compressed(stream,raw=x,kf=k,target=y,**norm)
            data_hash = sha(archive)
            new_json(work/f'train_{task}_receipt.json',{**receipt,'archive_sha256':data_hash,
                     'normalization':{n:np.asarray(v).tolist() for n,v in norm.items()}})
            rms = receipt['training_only_kf_command_rms']
            data[task] = ((torch.from_numpy(x),torch.from_numpy(k),torch.from_numpy(y)),norm,rms,data_hash)
            kf[task] = {}
            for cond in conds:
                j.emit('classical_validation',current_condition=cond)
                start = time.perf_counter()
                kf[task][cond] = [evaluate_pair(task,cfg,None,cond,s,rms) for s in episode_seeds(task,'qualification_episode_seed')]
                classical_durations.append((time.perf_counter()-start)/per_cell)
                j.state['classical_rollouts_completed'] += per_cell
            new_json(work/f'kf_qualification_{task}.json',kf[task])
            j.emit('capacity')
            capacities = {}
            for arm in arms:
                model,opt = init_model(arm,task,cfg,norm,83001)
                rng = np.random.default_rng(83002)
                optimizer_step(model,opt,data[task][0],rng,cfg)
                start = time.perf_counter()
                for _ in range(cfg['profile_train_steps']):
                    optimizer_step(model,opt,data[task][0],rng,cfg)
                sec = (time.perf_counter()-start)/cfg['profile_train_steps']
                capacities[arm] = {'sec_per_optimizer_step':sec,'active_parameters':sum(p.numel() for p in model.parameters())}
                optimizer_profiles.append(sec)
            counts = [r['active_parameters'] for r in capacities.values()]
            if max(counts)/min(counts) > 1.05:
                raise RuntimeError('Static/adaptive active capacity gap exceeds 5%')
            new_json(work/f'capacity_{task}.json',capacities)
            j.emit('capacity',**q_eta())

        for spec in specs(initial):
            run_job(spec['task'],spec['optimization_seed'],spec['variant'])
        q = gate(initial)
        new_json(work/'qualification_gate.json',q)
        if q['status'] == 'invalid_development_data':
            raise RuntimeError('Initial qualification audit invalid: '+q.get('error','unknown metadata inconsistency'))
        j.emit('qualification_gate',qualification_gate='passed' if q['passed'] else 'failed',current_job=None,
               qualification_nonpass_count=len(q.get('nonpass_reasons',[])),eta_remaining_seconds_range=[0.,0.])
        status = 'completed_s2b_qualification_failed'
        variance = None
        if q['passed']:
            all_ids = initial + extra
            calibration_total = len(all_ids)*len(tasks)*len(arms)*2*per_cell
            remaining_rough = float(np.median(durations))*jobs_v + float(np.mean(classical_durations))*3.*calibration_total
            j.emit('variance_training',variance_gate='running',variance_jobs_completed=0,variance_jobs_expected=jobs_v,
                   variance_rollouts_completed=0,variance_rollouts_expected=jobs_v*rolls_per+calibration_total,
                   variance_pairs_completed=0,variance_pairs_expected=(jobs_v*rolls_per+calibration_total)//2,
                   total_optimizer_steps=(jobs_q+jobs_v)*steps,eta_remaining_seconds_range=[remaining_rough*.7,remaining_rough*1.7],
                   eta_basis='初始资格阶段实测；额外训练和全时域校准')
            for spec in specs(extra):
                run_job(spec['task'],spec['optimization_seed'],spec['variant'],True)
            full_gate = gate(all_ids)
            new_json(work/'eight_seed_qualification_gate.json',full_gate)
            if full_gate['status'] == 'invalid_development_data':
                raise RuntimeError('Eight-seed qualification audit invalid: '+full_gate.get('error','unknown metadata inconsistency'))
            status = 'completed_s2b_variance_blocked'
            if full_gate['passed']:
                exact_rows = []
                for task in tasks:
                    _,_,rms,_ = data[task]
                    for opt_seed in all_ids:
                        for arm in arms:
                            path, digest = saved[(task,opt_seed,arm)]
                            if sha(path) != digest:
                                raise RuntimeError('Calibration checkpoint hash differs')
                            model,_ = init_model(arm,task,cfg,data[task][1],opt_seed)
                            model.load_state_dict(torch.load(path,map_location='cpu',weights_only=False)['model'])
                            row = {'task':task,'variant':arm,'optimization_seed':opt_seed,'base':{}}
                            pred = residual_factory(model)
                            for condition in ('nominal','combined'):
                                j.emit('variance_calibration',current_job=f'{task}/{arm}/{opt_seed}',current_condition=condition)
                                rr = []
                                for seed in episode_seeds(task,'calibration_episode_seed'):
                                    item = evaluate_pair(task,cfg,pred,canonical_condition(condition,design),seed,rms)
                                    item['condition'] = condition
                                    rr.append(item)
                                    j.state['variance_rollouts_completed'] += 1
                                row['base'][condition] = rr
                                j.emit(**v_eta())
                            paired = next((r for r in exact_rows if r['task'] == task and r['optimization_seed'] == opt_seed),None)
                            if paired is not None:
                                keys = ('seed','initial_state','schedule_sha256','condition_spec','dynamics_shift_tick')
                                if not all(all(a[k] == b[k] for k in keys) for cond in ('nominal','combined')
                                           for a,b in zip(paired['base'][cond],row['base'][cond],strict=True)):
                                    raise RuntimeError('Exact stress calibration pairing failed')
                                j.state['variance_pairs_completed'] += 2*per_cell
                            exact_rows.append(row)
                new_json(work/'variance_exact_cell_development.json',exact_rows)
                variance = variance_calibration(exact_rows,{**cfg,'stage3_protocol':design,'active_optimization_seeds':all_ids},qualification=full_gate)
                new_json(work/'variance_calibration.json',variance)
                if variance['status'] == 'invalid_development_data':
                    raise RuntimeError('Exact-cell variance audit invalid: '+variance.get('error','unknown metadata inconsistency'))
                selected = variance.get('selected') or variance.get('selected_design')
                status = 'completed_s2b_awaiting_s3_release' if selected else 'completed_s2b_variance_blocked'
                j.state['variance_gate'] = variance['status']
                if selected:
                    new_json(work/'s3_planning_handoff.json',{'status':'conditional_sizing_only',
                        'science_lock_sha256':cfg['s3_science_lock_sha256'],'variance_sha256':sha(work/'variance_calibration.json'),
                        'selected':selected,'failure_risk_precision':variance.get('failure_risk_precision'),
                        'formal_training_authorized':False,'formal_test_authorized':False,
                        'requires':['formal implementation and full numerical registry freeze','independent review','protected held-out commitment']})
            else:
                j.state['variance_gate'] = 'eight_seed_qualification_failed'
        else:
            j.state['variance_gate'] = 'not_started_qualification_failed'
        new_json(work/'s2b_summary.json',{'status':status,'elapsed_seconds':time.perf_counter()-stamp,'initial_gate_passed':q['passed'],
                 'initial_jobs':j.state['jobs_completed'],'initial_rollouts':j.state['qualification_rollouts_completed'],
                 'variance_jobs':j.state.get('variance_jobs_completed',0),'variance_rollouts':j.state.get('variance_rollouts_completed',0),
                 'variance_status':j.state['variance_gate'],'s3_training_started':False,'formal_test_created':False,
                 's3_release_blockers':['no frozen numerical execution/implementation manifest','no independent protocol and release approval','no formal held-out commitment']})
        j.emit('complete',status=status,s3_gate='blocked_execution_freeze_and_independent_release',current_job=None,
               eta_remaining_seconds_range=[0.,0.],eta_basis='当前获准阶段已结束；S3 无工期承诺')
    except BaseException as exc:
        j.emit(status='needs_attention',error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        j.db.close()


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--config',type=Path,required=True)
    p.add_argument('--smoke',action='store_true')
    a=p.parse_args()
    main(a.root.resolve(),a.config.resolve(),a.smoke)
