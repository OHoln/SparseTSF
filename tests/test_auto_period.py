"""Synthetic-data tests for auto_period.py (spec M1 acceptance item 1, plus robustness).

Run from the repo root:  python tests/test_auto_period.py
Each scenario is checked over SEEDS random seeds; every seed must pass.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from auto_period import estimate_period  # noqa: E402
import synthetic as syn  # noqa: E402

L = 720
SEEDS = range(20)


def _passed_periods(res):
    return {c.period for c in res.candidates if c.passed}


# ---- spec acceptance: period 24, 24+168, no period ----------------------------

def test_period_24():
    for s in SEEDS:
        r = estimate_period(syn.periodic([24], seed=s), L)
        assert not r.no_period and r.detected_period == 24 and r.w == 24, (s, r.w, r.detected_period)


def test_period_24_and_168():
    # spec criterion: the main period is 24 (not 168, not a harmonic).
    # Whether 168 is also found as a secondary candidate is NOT asserted here:
    # with k = 5 it is not (see docs/M1_devlog.md, step 2, and
    # scripts/M1/tune_auto_period.py, which reports it as a diagnostic).
    for s in SEEDS:
        r = estimate_period(syn.periodic([24, 168], seed=s), L)
        assert not r.no_period and r.detected_period == 24 and r.w == 24, (s, r.w, r.detected_period)


def test_refine_never_moves_short_periods():
    for s in range(5):
        r = estimate_period(syn.periodic([24, 168], seed=s), L)
        for c in r.candidates:
            if c.fft_period <= 48:
                assert c.period == c.fft_period, (s, c)


def test_no_period_random_walk():
    for s in SEEDS:
        r = estimate_period(syn.random_walk(seed=s), L)
        assert r.no_period and r.w == 2, (s, r.w, r.detected_period)


def test_no_period_ar1():
    for s in SEEDS:
        r = estimate_period(syn.ar1(seed=s), L)
        assert r.no_period and r.w == 2, (s, r.w, r.detected_period)


# ---- robustness: long periods (ETTm1-like 96, Weather-like 144) ----------------

def test_period_96_divisors():
    for s in range(5):  # longer series, fewer seeds
        r = estimate_period(syn.periodic([96], T=syn.ETTM_TRAIN_T, seed=s), L)
        assert r.detected_period == 96, (s, r.detected_period)
        assert r.final_candidates == [24, 16, 12, 8, 6], (s, r.final_candidates)


def test_period_144_divisors():
    for s in range(5):
        r = estimate_period(syn.periodic([144], T=syn.WEATHER_TRAIN_T, seed=s), L)
        assert r.detected_period == 144, (s, r.detected_period)
        assert r.final_candidates == [24, 18, 16, 12, 9], (s, r.final_candidates)


# ---- unit checks ---------------------------------------------------------------

def test_harmonic_merge_12_into_24():
    # "two peaks per day": the 12-step component dominates, so 12 is the top
    # FFT peak and passes the ACF check; it must be merged into 24 (spec step 4).
    for s in SEEDS:
        r = estimate_period(syn.periodic([24], harmonics=(0.4, 1.0), seed=s), L)
        c12 = [c for c in r.candidates if c.period == 12]
        assert c12 and c12[0].passed, (s, 'merge path not exercised', c12)
        assert c12[0].merged_into == 24, (s, c12[0])
        assert r.detected_period == 24 and r.w == 24, (s, r.w, r.detected_period)


def test_output_contract():
    r = estimate_period(syn.periodic([24]), L)
    d = r.to_dict()
    for key in ['w', 'confidence', 'no_period', 'detected_period', 'final_candidates', 'candidates']:
        assert key in d
    assert 1 <= len(r.final_candidates) <= 5
    assert all(2 <= c.period <= L // 4 for c in r.candidates)
    assert len({c.period for c in r.candidates}) == len(r.candidates)


def test_single_channel_and_constant_channel():
    x = syn.periodic([24], C=1)
    assert estimate_period(x[:, 0], L).w == 24
    x2 = np.hstack([syn.periodic([24], C=3), np.ones((x.shape[0], 1))])
    assert estimate_period(x2, L).w == 24


# ---- v2 preset (docs/M1_devlog.md, step 8) ---------------------------------------
from auto_period import PRESETS  # noqa: E402
V2 = PRESETS['v2']


def test_function_default_is_v1_pipeline_default_is_v2():
    # docs/M1_devlog.md step 14: estimate_period() keyword defaults stay the v1 values ...
    for s in range(3):
        x = syn.periodic([24, 168], seed=s)
        assert estimate_period(x, L).to_dict() == estimate_period(x, L, **PRESETS['v1']).to_dict()
    # ... while the training pipeline defaults to v2
    import argparse
    import ast
    import m1_select
    assert m1_select.ap_version(argparse.Namespace()) == 'v2'
    assert m1_select.ap_version(argparse.Namespace(ap_version='v1')) == 'v1'
    # run_longExp.py parses argv at import time, so read its --ap_version default statically
    with open(os.path.join(os.path.dirname(HERE), 'run_longExp.py'), encoding='utf-8') as f:
        tree = ast.parse(f.read())
    defaults = [kw.value.value for node in ast.walk(tree)
                if isinstance(node, ast.Call) and getattr(node.func, 'attr', None) == 'add_argument'
                and node.args and getattr(node.args[0], 'value', None) == '--ap_version'
                for kw in node.keywords if kw.arg == 'default']
    assert defaults == ['v2'], defaults


def test_v2_flat_acf_long_period():
    # Weather-like flat ACF: v1 misses 144 by one step (diagnostic C), v2 must not
    for s in range(10):
        r = estimate_period(syn.smooth_periodic(144, ar_std=0.05, seed=s), L, **V2)
        assert r.detected_period == 144, (s, r.detected_period, r.no_period)
        assert r.final_candidates == [24, 16, 8, 4, 2], (s, r.final_candidates)


def test_v2_spread_divisors():
    r = estimate_period(syn.periodic([96], T=syn.ETTM_TRAIN_T, seed=0), L, **V2)
    assert r.detected_period == 96 and r.final_candidates == [24, 12, 8, 4, 2], r.final_candidates
    r = estimate_period(syn.periodic([144], T=syn.WEATHER_TRAIN_T, seed=0), L, **V2)
    assert r.detected_period == 144 and r.final_candidates == [24, 16, 8, 4, 2], r.final_candidates


def test_v2_keeps_earlier_scenarios():
    for s in SEEDS:
        assert estimate_period(syn.periodic([24], seed=s), L, **V2).w == 24, s
        assert estimate_period(syn.periodic([24, 168], seed=s), L, **V2).w == 24, s
        assert estimate_period(syn.periodic([24], harmonics=(0.4, 1.0), seed=s), L, **V2).w == 24, s
        r = estimate_period(syn.random_walk(seed=s), L, **V2)
        assert r.no_period and r.w == 2, s
        r = estimate_period(syn.ar1(seed=s), L, **V2)
        assert r.no_period and r.w == 2, s


def test_v2_near_duplicates_are_one_peak():
    r = estimate_period(syn.smooth_periodic(144, ar_std=0.05, seed=0), L, **V2)
    heads = [c for c in r.candidates if c.passed and c.merged_into is None]
    periods = sorted(c.period for c in heads)
    assert all(b - a > 1 for a, b in zip(periods, periods[1:])), periods


if __name__ == '__main__':
    tests = [v for k, v in list(globals().items()) if k.startswith('test_')]
    failed = 0
    for t in tests:
        try:
            t()
            print('PASS', t.__name__)
        except AssertionError as e:
            failed += 1
            print('FAIL', t.__name__, e)
    print('{} passed, {} failed'.format(len(tests) - failed, failed))
    sys.exit(1 if failed else 0)
