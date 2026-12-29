"""Synthetic-only tests of the pre-outcome 2×2 analysis."""
from __future__ import annotations

import hashlib
import json
import math
import unittest

import factorial_stats as fs


OPTS = tuple(range(5))
CASES = tuple(range(200, 216))
VALUES = {fs.FF: 0.,fs.AF: -.04,fs.FA: -.06,fs.AA: -.16,fs.ADAPTIVE_KF: -.12,fs.FIXED_KF: .04}


def fixture(phase='closed_loop', *, fixed=True):
    rows = []
    for r,d in fs.CELLS:
        for idx,e in enumerate(CASES):
            spell = hashlib.sha256(f'{r}:{d}:{e}'.encode()).hexdigest()
            for a in (*fs.ARMS,fs.ADAPTIVE_KF,*((fs.FIXED_KF,) if fixed else ())):
                for s in OPTS if a in fs.ARMS else (None,):
                    # Under R, remove the combined-arm synergy.
                    w = VALUES[a] + (.06 if r == 'r_up' and a == fs.AA else 0)
                    if a in fs.ARMS:
                        w += .0007*(s-2)*(idx-7.5)
                    pos = math.exp(-2+w+.001*idx+.001*d) - fs.EPS
                    row = {'regime':r,'delay':d,'optimizer_seed':s,'case_seed':e,'arm':a,
                           'position_rmse':pos,'velocity_rmse':pos*2,'command_rms':.05,
                           'closed_loop':phase == 'closed_loop','schedule_sha256':spell,'horizon':150}
                    if phase == 'closed_loop':
                        row.update(tracking_rmse=pos,failed=(r=='ab_switch' and d==4 and a==fs.AA and e==CASES[0]))
                    rows.append(row)
    return rows


def avg(result, effect, group='q_up'):
    return result['metrics'][result['primary_metric']]['factorial'][effect]['delay_averaged'][group]['mean_log_rmse_reduction']


class FactorialTest(unittest.TestCase):
    def test_closed_loop_factorial_identity_marginal_and_simple(self):
        result = fs.analyze(fixture(),OPTS,CASES,bootstrap_reps=1000)
        self.assertEqual(result['complete_paired_rollouts'], 4224)
        summary = result['metrics']['tracking_rmse']
        self.assertAlmostEqual(avg(result,'tau_at_fixed_gain'), .04, places=12)
        self.assertAlmostEqual(avg(result,'tau_at_adaptive_gain'), .10, places=12)
        self.assertAlmostEqual(avg(result,'gain_at_fixed_tau'), .06, places=12)
        self.assertAlmostEqual(avg(result,'gain_at_adaptive_tau'), .12, places=12)
        self.assertAlmostEqual(avg(result,'tau_main'), .07, places=12)
        self.assertAlmostEqual(avg(result,'gain_main'), .09, places=12)
        self.assertAlmostEqual(avg(result,'tau_x_gain'), .06, places=12)
        self.assertAlmostEqual(avg(result,'tau_x_gain','r_up'), 0., places=12)
        self.assertAlmostEqual(avg(result,'tau_x_gain','q_minus_r'), .06, places=12)
        self.assertEqual(summary['simultaneous_factorial_family']['size'], 9)
        self.assertEqual(summary['simultaneous_adaptive_kf_family']['size'], 12)
        self.assertEqual(set(summary['each_arm_vs_adaptive_kf']),set(fs.ARMS))
        both = summary['each_arm_vs_adaptive_kf'][fs.AA]['delay_averaged']['q_up']
        self.assertAlmostEqual(both['mean_log_rmse_reduction'], .04, places=12)
        self.assertTrue(both['point_reaches_2pct_engineering_target'])
        self.assertTrue(result['no_outcome_selected_best_test'])
        self.assertEqual(result['absolute_total_counts'][fs.AA]['failures'],5)
        self.assertEqual(result['absolute_total_counts'][fs.ADAPTIVE_KF]['rollouts'],192)
        self.assertEqual(result['paired_failure_counts_vs_adaptive_kf']['4']['ab_switch'][fs.AA]['arm_only_fails'],5)
        self.assertNotIn('command_rms',result['metrics'])
        json.dumps(result,allow_nan=False)

    def test_open_loop_only_optional_classical_and_byte_stable_pair_order(self):
        rows = fixture('open_loop',fixed=False)
        forward = fs.analyze(rows,OPTS,CASES,phase='open_loop',bootstrap_reps=1000)
        reverse = fs.analyze(list(reversed(rows)),list(reversed(OPTS)),list(reversed(CASES)),
                             phase='open_loop',bootstrap_reps=1000)
        self.assertEqual(forward,reverse)
        self.assertEqual(forward['complete_paired_rollouts'],4032)
        self.assertEqual(forward['primary_metric'],'position_rmse')
        self.assertIsNone(forward['metrics']['position_rmse']['simultaneous_factorial_family'])
        self.assertNotIn('tracking_rmse',forward['metrics'])
        self.assertFalse(forward['failure_flags_logged'])
        self.assertIsNone(forward['absolute_total_counts'][fs.FF]['failures'])
        self.assertIsNone(forward['paired_failure_counts_vs_adaptive_kf'])

    def test_reject_incomplete_pairing_phase_swaps_and_invalid_scores(self):
        rows = fixture()
        for altered,msg in ((rows[:-1],'Missing or unexpected'),
                            ([*rows,rows[0]],'Duplicate'),
                            ([{**rows[0],'schedule_sha256':'a'*64},*rows[1:]],'Paired metadata differs'),
                            ([{**rows[0],'closed_loop':False},*rows[1:]],'rows mixed'),
                            ([{**rows[0],'tracking_rmse':float('nan')},*rows[1:]],'Invalid tracking_rmse'),
                            ([{**rows[0],'horizon':151},*rows[1:]],'Paired metadata differs')):
            with self.subTest(msg=msg),self.assertRaisesRegex(fs.InvalidFactorial,msg):
                fs.analyze(altered,OPTS,CASES,bootstrap_reps=1000)
        with self.assertRaisesRegex(fs.InvalidFactorial,'scenario seed registry'):
            fs.analyze(rows,OPTS,(*CASES[:-1],900_000_001),bootstrap_reps=1000)


if __name__ == '__main__':
    unittest.main()
