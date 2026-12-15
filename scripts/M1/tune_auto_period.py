"""Threshold grid for auto_period.py on SYNTHETIC data only (spec: thresholds
may be tuned on synthetic data, never on test-set results).

Run from the repo root:
    python scripts/M1/tune_auto_period.py
Writes docs/M1_threshold_grid.csv and prints a summary.
"""
import itertools
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [ROOT, os.path.join(ROOT, 'tests')]
from auto_period import estimate_period  # noqa: E402
import synthetic as syn  # noqa: E402

L = 720
SEEDS = range(20)
NOISES = [0.5, 1.0, 2.0]
ACF_THRS = [0.2, 0.3, 0.4]
HARM_RATIOS = [0.8, 0.9, 0.95]

# name -> (generator(seed, noise), expected detected period or None for no period)
SCENARIOS = {
    'p24':        (lambda s, n: syn.periodic([24], noise=n, seed=s), 24),
    'p24+168':    (lambda s, n: syn.periodic([24, 168], noise=n, seed=s), 24),
    'two_peak24': (lambda s, n: syn.periodic([24], harmonics=(0.4, 1.0), noise=n, seed=s), 24),
    'random_walk': (lambda s, n: syn.random_walk(seed=s), None),
    'ar1_0.9':    (lambda s, n: syn.ar1(seed=s), None),
}


def correct(res, expected):
    if expected is None:
        return res.no_period
    return (not res.no_period) and res.detected_period == expected


def main():
    rows = []
    for acf_thr, harm in itertools.product(ACF_THRS, HARM_RATIOS):
        for name, (gen, expected) in SCENARIOS.items():
            noises = NOISES if expected is not None else [0.0]
            for noise in noises:
                for s in SEEDS:
                    r = estimate_period(gen(s, noise), L, acf_thr=acf_thr, harm_ratio=harm)
                    rows.append(dict(acf_thr=acf_thr, harm_ratio=harm, scenario=name, noise=noise,
                                     seed=s, correct=correct(r, expected), w=r.w,
                                     detected=r.detected_period, no_period=r.no_period,
                                     confidence=r.confidence,
                                     found_168=any(c.passed and abs(c.period - 168) <= 1
                                                   for c in r.candidates)))
    df = pd.DataFrame(rows)
    out = os.path.join(ROOT, 'docs', 'M1_threshold_grid.csv')
    df.to_csv(out, index=False)

    pd.set_option('display.width', 200)
    print('Accuracy (fraction of seeds correct) by threshold pair and scenario/noise:')
    acc = df.pivot_table(index=['acf_thr', 'harm_ratio'], columns=['scenario', 'noise'],
                         values='correct', aggfunc='mean')
    print(acc.round(2).to_string())
    print('\nOverall accuracy by threshold pair:')
    print(df.groupby(['acf_thr', 'harm_ratio'])['correct'].mean().round(3).to_string())

    base = df[(df.acf_thr == 0.3) & (df.harm_ratio == 0.9)]
    print('\nAt the initial thresholds (0.3, 0.9):')
    print('confidence by scenario (mean / min / max):')
    print(base.groupby('scenario')['confidence'].agg(['mean', 'min', 'max']).round(3).to_string())
    print('diagnostic: 168 found as a passed candidate in p24+168: {:.2f}'.format(
        base[base.scenario == 'p24+168']['found_168'].mean()))
    print('\nwrote', out)


if __name__ == '__main__':
    main()
