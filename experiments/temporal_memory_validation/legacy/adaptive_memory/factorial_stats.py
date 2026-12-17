"""Pre-outcome paired 2×2 tau-by-innovation-gain development analysis.

Pure data-in, report-out: no simulator, optimizer, filesystem or holdout I/O.
The training-seed and scenario axes cross; 5×16 rows are not 80 trained models.
"""
from __future__ import annotations

import math
import re
from numbers import Real
from collections.abc import Mapping

import numpy as np

FF = 'fixed_tau_fixed_gain'
AF = 'adaptive_tau_fixed_gain'
FA = 'fixed_tau_adaptive_gain'
AA = 'adaptive_tau_adaptive_gain'
ARMS = (FF, AF, FA, AA)
ADAPTIVE_KF, FIXED_KF = 'adaptive_kf', 'fixed_kf'
REGIMES = ('nominal', 'q_up', 'r_up', 'ab_switch')
DELAYS = (0, 2, 4)
CELLS = tuple((r, d) for r in REGIMES for d in DELAYS)
OPTIMIZERS, CASES = 5, 16
EPS = 1e-8
BOOTSTRAPS = 4000
BOOTSTRAP_SEED = 2026111602
PRACTICAL_REDUCTION = .02
PRACTICAL_LOG_REDUCTION = -math.log1p(-PRACTICAL_REDUCTION)
PHASE_METRICS = {'open_loop': 'position_rmse', 'closed_loop': 'tracking_rmse'}
CONTRASTS = {
    'tau_main': ((FF, AF, .5), (FA, AA, .5)),
    'gain_main': ((FF, FA, .5), (AF, AA, .5)),
    'tau_x_gain': ((FA, AA, 1.), (FF, AF, -1.)),
    'tau_at_fixed_gain': ((FF, AF, 1.),),
    'tau_at_adaptive_gain': ((FA, AA, 1.),),
    'gain_at_fixed_tau': ((FF, FA, 1.),),
    'gain_at_adaptive_tau': ((AF, AA, 1.),),
}
PRIMARY_EFFECTS = ('tau_main', 'gain_main', 'tau_x_gain')
PRIMARY_GROUPS = ('q_up', 'r_up', 'q_minus_r')
KF_GROUPS = ('q_up', 'r_up', 'q_r_average')
ALIASES = {'position_rmse': ('position_rmse', 'post_position_rmse'),
           'velocity_rmse': ('velocity_rmse', 'post_velocity_rmse'),
           'tracking_rmse': ('tracking_rmse',), 'command_rms': ('command_rms',)}
FAILURE_FIELDS = ('failed', 'hard_failure', 'control_failure')
STRUCTURAL_FIELDS = ('case_id', 'schedule_sha256', 'exogenous_sha256', 'reference_sha256', 'initial_state', 'horizon')


class InvalidFactorial(ValueError):
    pass


def need(condition, msg):
    if not condition:
        raise InvalidFactorial(msg)


def _seeds(values, n, label):
    ids = tuple(values)
    need(len(ids) == n and all(type(x) is int and 0 <= x < 2**63 and not 900_000_000 <= x <= 999_999_999 for x in ids)
         and len(set(ids)) == n, f'Invalid {label} seed registry')
    return tuple(sorted(ids))


def _number(value, label):
    need(not isinstance(value, (bool, np.bool_)) and isinstance(value, Real) and math.isfinite(value) and value >= 0,
         f'Invalid {label}')
    return float(value)


def _metric(row, name):
    values = [_number(row[k], name) for k in ALIASES[name] if k in row]
    need(len(set(values)) <= 1, f'Disagreeing {name} aliases')
    return values[0] if values else None


def _failure(row):
    vals = [row[k] for k in FAILURE_FIELDS if k in row]
    need(all(type(v) is bool for v in vals) and len(set(vals)) <= 1, 'Invalid or inconsistent failure flags')
    return vals[0] if vals else None


def _signature(field, value):
    if field.endswith('_sha256'):
        need(isinstance(value, str) and re.fullmatch('[0-9a-f]{64}', value), 'Malformed paired metadata digest')
    elif field == 'horizon':
        need(type(value) is int and value > 0, 'Invalid horizon metadata')
    elif field == 'case_id':
        need((type(value) is int and value >= 0) or (isinstance(value, str) and value), 'Invalid case identity metadata')
    elif field == 'initial_state':
        need(isinstance(value, (list, tuple)) and value and
             all(type(x) in (int, float) and math.isfinite(x) for x in value), 'Invalid initial-state metadata')
        return tuple(value)
    return value


def _index(rows, opts, cases, phase):
    need(phase in PHASE_METRICS, 'Distinguish open_loop estimation from closed_loop feedback')
    idx, signatures, counts = {}, {}, {}
    common_metrics, any_metrics = set(ALIASES), set()
    failure_presence, common_fields, any_fields = set(), set(STRUCTURAL_FIELDS), set()
    for row in rows:
        need(isinstance(row, Mapping) and {'regime', 'delay', 'case_seed', 'optimizer_seed', 'arm'} <= set(row),
             'Missing factorial rollout identity')
        r, d, e, s, arm = (row[k] for k in ('regime', 'delay', 'case_seed', 'optimizer_seed', 'arm'))
        need(r in REGIMES and type(d) is int and d in DELAYS and type(e) is int and e in cases
             and arm in (*ARMS, ADAPTIVE_KF, FIXED_KF), 'Out-of-registry cell or observer')
        need((type(s) is int and s in opts) if arm in ARMS else s is None, 'Wrong optimizer identity for arm')
        if 'closed_loop' in row:
            need(type(row['closed_loop']) is bool and row['closed_loop'] == (phase == 'closed_loop'),
                 'Open-loop and feedback rows mixed')
        key = (r, d, e, s, arm)
        need(key not in idx, 'Duplicate factorial rollout identity')
        metrics = {k: v for k in ALIASES if (v := _metric(row, k)) is not None}
        common_metrics &= set(metrics)
        any_metrics |= set(metrics)
        fields = set(STRUCTURAL_FIELDS) & set(row)
        common_fields &= fields
        any_fields |= fields
        for f in fields:
            identity = (f,) if f == 'horizon' else (e, f) if f in ('case_id','initial_state','reference_sha256') else (r,d,e,f)
            val = _signature(f, row[f])
            need(signatures.setdefault(identity, val) == val, 'Paired metadata differs: ' + f)
        failed = _failure(row)
        failure_presence.add(failed is not None)
        idx[key] = metrics, failed
        counts[arm] = counts.get(arm, 0) + 1
    need(PHASE_METRICS[phase] in common_metrics and 'position_rmse' in common_metrics,
         'Incomplete primary endpoint or position estimation metric')
    need(common_metrics == any_metrics and len(failure_presence) == 1 and common_fields == any_fields,
         'Partially captured metric, failure or pairing metadata')
    arms = (*ARMS, ADAPTIVE_KF, *((FIXED_KF,) if FIXED_KF in counts else ()))
    expected = {(r, d, e, s, a) for r, d in CELLS for e in cases for a in arms for s in (opts if a in ARMS else (None,))}
    need(set(idx) == expected, 'Missing or unexpected factorial rollout identities')
    return idx, arms, sorted(common_metrics), failure_presence == {True}, sorted(common_fields)


def _weights(reps, seed):
    rng = np.random.default_rng(seed)
    return (rng.multinomial(OPTIMIZERS, np.full(OPTIMIZERS, 1/OPTIMIZERS), size=reps)/OPTIMIZERS,
            rng.multinomial(CASES, np.full(CASES, 1/CASES), size=reps)/CASES)


def _reduction(log_effect):
    return float(-100*math.expm1(-float(log_effect)))


def _interval(matrix, weights):
    wo, wc = weights
    draws = np.sum((wo @ matrix)*wc, axis=1)
    center = float(np.mean(matrix))
    lo, hi = (float(v) for v in np.quantile(draws, (.025, .975)))
    return {'mean_log_rmse_reduction': center, 'descriptive_percentile_ci95': [lo, hi],
            'geometric_reduction_pct': _reduction(center),
            'geometric_reduction_pct_descriptive_ci95': [_reduction(lo), _reduction(hi)]}, draws


def _simultaneous(entries):
    """Approximate, descriptive max-standardized intervals, not a hypothesis test."""
    center = np.array([o['mean_log_rmse_reduction'] for o, _ in entries])
    draws = np.column_stack([d for _, d in entries])
    sd = draws.std(axis=0, ddof=1)
    valid = sd > 1e-14
    if valid.any():
        maximum = np.max(np.abs((draws[:, valid] - center[valid])/sd[valid]), axis=1)
        critical = float(np.quantile(maximum, .95))
    else:
        critical = 0.
    for i, (out, _) in enumerate(entries):
        lo, hi = float(center[i]-critical*sd[i]), float(center[i]+critical*sd[i])
        out['descriptive_simultaneous_interval_95'] = [lo,hi]
        out['geometric_reduction_pct_descriptive_simultaneous_interval_95'] = [_reduction(lo),_reduction(hi)]
        out['bootstrap_degenerate'] = bool(not valid[i])
    return {'size': len(entries), 'nondegenerate': int(valid.sum()), 'absolute_max_bootstrap_critical_value': critical}


def _report(matrices, weights, *, interaction=False):
    groups = {r: sum(matrices[r, d] for d in DELAYS)/len(DELAYS) for r in REGIMES}
    groups['q_minus_r'] = groups['q_up'] - groups['r_up']
    groups['q_r_average'] = (groups['q_up'] + groups['r_up'])/2
    effects, draws = {}, {}
    for name, values in groups.items():
        effects[name], draws[name] = _interval(values, weights)
        if interaction or name == 'q_minus_r':
            effects[name]['scale_interpretation'] = 'percentage transform of a ratio of paired RMSE ratios, not a literal RMSE reduction'
    cell_effects = {str(d): {r: _interval(matrices[r,d], weights)[0] for r in REGIMES} for d in DELAYS}
    if interaction:
        for cells in cell_effects.values():
            for value in cells.values():
                value['scale_interpretation'] = 'percentage transform of a ratio of paired RMSE ratios, not a literal RMSE reduction'
    return {'delay_averaged': effects, 'by_delay': cell_effects}, draws


def _matrices(data, arms, opts, cases, metric):
    found = {}
    for r, d in CELLS:
        for arm in arms:
            x = np.array([[data[r, d, e, s, arm][0][metric] for e in cases] for s in (opts if arm in ARMS else (None,))])
            # Classical scoring remains one outcome per scenario; replication
            # is only to express the paired contrast against each model seed.
            found[r, d, arm] = x if arm in ARMS else np.broadcast_to(x, (OPTIMIZERS, CASES))
    return found


def _absolute(data, arms, metrics, opts, cases, has_failures):
    absolute, paired = {str(d): {} for d in DELAYS}, {str(d): {} for d in DELAYS}
    for r, d in CELLS:
        info, fail_pair = {}, {}
        if has_failures:
            kf_fail = np.array([data[r,d,e,None,ADAPTIVE_KF][1] for e in cases], dtype=bool)[None,:]
        for arm in arms:
            records = [[data[r,d,e,s,arm] for e in cases] for s in (opts if arm in ARMS else (None,))]
            flat = [x for rr in records for x in rr]
            item = {'rollouts': len(flat), 'optimizer_replicates': len(opts) if arm in ARMS else 0,
                    'scenarios': len(cases), 'mean': {m: math.fsum(x[0][m] for x in flat)/len(flat) for m in metrics},
                    'failures': sum(x[1] for x in flat) if has_failures else None}
            if has_failures:
                item['failure_fraction'] = item['failures']/len(flat)
                if arm in ARMS:
                    a = np.array([[x[1] for x in rr] for rr in records], dtype=bool)
                    fail_pair[arm] = {'both_pass': int(np.sum(~a & ~kf_fail)), 'both_fail': int(np.sum(a & kf_fail)),
                                      'arm_only_fails': int(np.sum(a & ~kf_fail)), 'adaptive_kf_only_fails': int(np.sum(~a & kf_fail)),
                                      'common_kf_repeat_is_not_independent': True}
            info[arm] = item
        absolute[str(d)][r] = info
        paired[str(d)][r] = fail_pair
    totals = {a: {'rollouts': sum(absolute[str(d)][r][a]['rollouts'] for r,d in CELLS),
                  'failures': sum(absolute[str(d)][r][a]['failures'] for r,d in CELLS) if has_failures else None} for a in arms}
    return absolute, totals, paired if has_failures else None


def analyze(rows, optimizer_seeds, case_seeds, *, phase='closed_loop',
            bootstrap_reps=BOOTSTRAPS, bootstrap_seed=BOOTSTRAP_SEED):
    """Require full prospective crossing; report all arms, never a selected winner."""
    opts, cases = _seeds(optimizer_seeds, OPTIMIZERS, 'optimizer'), _seeds(case_seeds, CASES, 'scenario')
    need(not set(opts)&set(cases), 'Optimizer and scenario banks overlap')
    need(type(bootstrap_reps) is int and 1000 <= bootstrap_reps <= 100000 and type(bootstrap_seed) is int
         and 0 <= bootstrap_seed < 2**63, 'Invalid bootstrap budget/seed')
    data, arms, metrics, failed, metadata = _index(rows, opts, cases, phase)
    primary, weights = PHASE_METRICS[phase], _weights(bootstrap_reps, bootstrap_seed)
    outputs = {}
    # Command RMS is exposure/effort, not itself a tracking win.
    for metric in [m for m in metrics if m != 'command_rms' and (phase != 'open_loop' or m != 'tracking_rmse')]:
        log = {k: np.log(x+EPS) for k,x in _matrices(data, arms, opts, cases, metric).items()}
        effects, comparisons, factorial_family, benchmark_family = {}, {}, [], []
        for name, terms in CONTRASTS.items():
            matrices = {(r,d): sum(w*(log[r,d,a]-log[r,d,b]) for a,b,w in terms) for r,d in CELLS}
            card, draws = _report(matrices,weights,interaction=name == 'tau_x_gain')
            effects[name] = card
            if name in PRIMARY_EFFECTS:
                factorial_family.extend((card['delay_averaged'][g],draws[g]) for g in PRIMARY_GROUPS)
        for arm in ARMS:
            matrices = {(r,d): log[r,d,ADAPTIVE_KF]-log[r,d,arm] for r,d in CELLS}
            card, draws = _report(matrices,weights)
            comparisons[arm] = card
            benchmark_family.extend((card['delay_averaged'][g],draws[g]) for g in KF_GROUPS)
        is_primary = phase == 'closed_loop' and metric == primary
        f_bands = _simultaneous(factorial_family) if is_primary else None
        k_bands = _simultaneous(benchmark_family) if is_primary else None
        if is_primary:
            for arm in ARMS:
                for group in KF_GROUPS:
                    out = comparisons[arm]['delay_averaged'][group]
                    lo, hi = out['descriptive_simultaneous_interval_95']
                    out['point_reaches_2pct_engineering_target'] = out['mean_log_rmse_reduction'] >= PRACTICAL_LOG_REDUCTION
                    out['descriptive_interval_relative_to_target'] = (
                        'entirely_above_or_at' if lo >= PRACTICAL_LOG_REDUCTION else
                        'entirely_below' if hi < PRACTICAL_LOG_REDUCTION else 'overlaps')
        outputs[metric] = {'scope': ('primary_development_feedback' if is_primary else
                                    'separate_open_loop_estimation' if phase == 'open_loop' else 'secondary_feedback_estimation'),
                           'factorial': effects, 'each_arm_vs_adaptive_kf': comparisons,
                           'simultaneous_factorial_family': f_bands, 'simultaneous_adaptive_kf_family': k_bands}
    absolute, totals, pairs = _absolute(data,arms,metrics,opts,cases,failed)
    return {'schema_version': 1, 'phase': phase, 'primary_metric': primary, 'evidence_scope': 'development_simulation_only',
            'no_outcome_selected_best_test': True, 'no_confirmatory_or_hardware_claims': True,
            'optimizer_seeds': list(opts), 'case_seeds': list(cases), 'bootstrap_repetitions': bootstrap_reps,
            'bootstrap_seed': bootstrap_seed, 'complete_paired_rollouts': len(data),
            'additional_paired_metadata_checked_for_every_row': metadata, 'absolute_by_delay': absolute,
            'absolute_total_counts': totals, 'failure_flags_logged': failed, 'paired_failure_counts_vs_adaptive_kf': pairs,
            'engineering_target_relative_reduction': PRACTICAL_REDUCTION,
            'engineering_target_log_reduction': PRACTICAL_LOG_REDUCTION, 'metrics': outputs}


def analysis_plan():
    return {'schema_version': 1, 'design': 'tau fixed/adaptive × innovation gain fixed/adaptive',
            'scope': 'development simulation; operating boundaries not formal claims',
            'conditions': [{'regime': r,'delay_ticks': d} for r,d in CELLS], 'learned_arms': list(ARMS),
            'classical_required': ADAPTIVE_KF,'classical_optional': FIXED_KF,
            'optimizer_seeds_per_condition': OPTIMIZERS,'paired_scenarios_per_condition': CASES,
            'primary': 'closed-loop post-change tracking RMSE; log reference minus log candidate, positive favors candidate',
            'primary_regimes': ['q_up','r_up'],'supporting_regimes': ['nominal','ab_switch'],
            'aggregation': 'mean paired log contrasts; equally average delay 0/2/4, separately for Q and R; Q−R difference uses same matched draws',
            'main_effects': {'tau': 'mean tau contrast across each gain setting', 'gain': 'mean gain contrast across each tau setting',
                             'tau_x_gain': 'tau contrast under adaptive gain minus tau contrast under fixed gain'},
            'simple_effects': list(CONTRASTS)[3:],'eps': EPS,
            'bootstrap': {'repetitions': BOOTSTRAPS,'seed': BOOTSTRAP_SEED,
                          'unit': 'crossed optimizer and scenario axes, shared resample weights across arms, conditions and delays',
                          'interval': 'pointwise descriptive percentile 95%; separate max-standardized 95% families for primary feedback',
                          'caution': 'five optimizer seeds; approximate intervals, no calibrated p-values or confirmatory decision'},
            'factorial_family': {'effects': list(PRIMARY_EFFECTS),'groups': list(PRIMARY_GROUPS)},
            'adaptive_kf_family': {'arms': list(ARMS),'groups': list(KF_GROUPS),'no_outcome_selected_best_test': True},
            'engineering_target_relative_reduction': PRACTICAL_REDUCTION,
            'engineering_target_log_reduction': PRACTICAL_LOG_REDUCTION,
            'engineering_target_scope': 'prospective practical reference vs adaptive KF, not equivalence/noninferiority or safety',
            'secondary': 'open-loop estimation separate; feedback position/velocity and effort supporting; observed failures retained'}
