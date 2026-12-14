"""M1 diagnostics on SYNTHETIC data only (docs/M1_devlog.md, step 8).

C : how often the spec version (v1) misses a long period by one step when the ACF
    is flat around it (Weather-like), and whether v2 (peak_tol = 1) fixes it.
D : regression of v1 vs v2 on every earlier synthetic scenario, incl. no-period ones.
F : effect of the FFT candidate count k on 24 + 168.
Writes docs/M1_diag_flat_acf.csv; prints a summary. No real dataset is read.

Run from the repo root:  python scripts/M1/diag_flat_acf.py
"""
import csv
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'tests'))
from auto_period import estimate_period, PRESETS, _divisors_in  # noqa: E402
import synthetic as syn  # noqa: E402

L = 720
OUT = os.path.join(ROOT, 'docs', 'M1_diag_flat_acf.csv')


def run(name, gen, seeds, true_p, configs):
    rows = []
    for cfg_name, kw in configs.items():
        det_exact = det_pm1 = nop = aligned = n_final = sec168 = 0
        for s in seeds:
            r = estimate_period(gen(s), L, **kw)
            if true_p is None:
                nop += r.no_period
            else:
                det_exact += r.detected_period == true_p
                det_pm1 += r.detected_period is not None and abs(r.detected_period - true_p) <= 1
                nop += r.no_period
                aligned += all(true_p % w == 0 or w == true_p for w in r.final_candidates) and not r.no_period
            n_final += len(r.final_candidates)
            sec168 += any(c.passed and abs(c.period - 168) <= 1 for c in r.candidates)
        n = len(seeds)
        rows.append(dict(scenario=name, config=cfg_name, seeds=n,
                         detected_exact=det_exact / n if true_p else '',
                         detected_pm1=det_pm1 / n if true_p else '',
                         no_period=nop / n,
                         candidates_divide_true_p=aligned / n if true_p else '',
                         mean_final_candidates=n_final / n,
                         passed_168=sec168 / n))
    return rows


def main():
    v = {k: dict(PRESETS[k]) for k in PRESETS}
    rows = []
    # C: flat-ACF long periods
    for p, T, C in [(144, syn.WEATHER_TRAIN_T, 21), (96, syn.ETTM_TRAIN_T, 7)]:
        for ar_std in (0.05, 0.1, 0.2):
            rows += run('flat_p{}_ar{}'.format(p, ar_std),
                        lambda s, p=p, T=T, C=C, a=ar_std: syn.smooth_periodic(p, T=T, C=C, ar_std=a, seed=s),
                        range(10), p, v)
    # D: regression on the earlier scenarios
    S = range(20)
    for noise in (0.5, 1.0, 2.0):
        rows += run('p24_noise{}'.format(noise), lambda s, n=noise: syn.periodic([24], noise=n, seed=s), S, 24, v)
        rows += run('p24_168_noise{}'.format(noise), lambda s, n=noise: syn.periodic([24, 168], noise=n, seed=s), S, 24, v)
    rows += run('two_peak24', lambda s: syn.periodic([24], harmonics=(0.4, 1.0), seed=s), S, 24, v)
    rows += run('p96', lambda s: syn.periodic([96], T=syn.ETTM_TRAIN_T, seed=s), range(5), 96, v)
    rows += run('p144', lambda s: syn.periodic([144], T=syn.WEATHER_TRAIN_T, seed=s), range(5), 144, v)
    rows += run('random_walk', lambda s: syn.random_walk(seed=s), range(50), None, v)
    rows += run('ar1', lambda s: syn.ar1(seed=s), range(50), None, v)
    # F: k on 24 + 168 (v1 settings otherwise)
    kcfg = {'v1_k{}'.format(k): dict(PRESETS['v1'], k=k) for k in (5, 8, 10, 15)}
    for noise in (0.5, 1.0):
        rows += run('F_p24_168_noise{}'.format(noise), lambda s, n=noise: syn.periodic([24, 168], noise=n, seed=s), S, 24, kcfg)
    rows += run('F_random_walk', lambda s: syn.random_walk(seed=s), range(50), None, kcfg)
    rows += run('F_ar1', lambda s: syn.ar1(seed=s), range(50), None, kcfg)

    with open(OUT, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r)


if __name__ == '__main__':
    main()
