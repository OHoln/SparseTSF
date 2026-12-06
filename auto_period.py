"""M1: estimate the SparseTSF period w from the TRAINING split only.

Pipeline (docs/spec.md, section M1):
  1. detrend   : first difference per channel, z-score, Hann window
  2. FFT       : rFFT amplitude averaged over channels, DC removed;
                 top-k distinct periods p = round(N / f) with 2 <= p <= L/4
  3. ACF check : ACF of the raw (undifferenced) series, averaged over channels;
                 keep p if ACF(p) is a local maximum and ACF(p) >= acf_thr (0.2)
  4. harmonics : if 2p or 3p (+-1) also passed and its ACF >= harm_ratio*ACF(p),
                 p is merged into that multiple (12 -> 24)
  5. no period : nothing passed -> w = 2, confidence = max candidate ACF
  6. long p    : p > long_thr -> candidates become divisors of p in [2, 24]
                 (largest max_final of them)
  7. the validation-set choice among final_candidates is done by the caller
     (run_longExp.py), never here: this module only sees training data.

Usage:
    from auto_period import estimate_period
    res = estimate_period(train_array, L=720, k=5)
    res.w, res.confidence, res.final_candidates, res.to_dict()
"""
from dataclasses import dataclass, field, asdict
from typing import List, Optional

import numpy as np


@dataclass
class Candidate:
    period: int                 # period after optional ACF refinement
    fft_period: int             # raw round(N / f) from the spectrum
    amplitude: float            # channel-averaged rFFT amplitude of its strongest bin
    acf: float = float('nan')
    local_max: bool = False
    passed: bool = False
    merged_into: Optional[int] = None


@dataclass
class PeriodResult:
    w: int
    confidence: float
    no_period: bool
    detected_period: Optional[int]          # main period before divisor expansion
    final_candidates: List[int]             # <= max_final values for validation choice
    candidates: List[Candidate] = field(default_factory=list)
    params: dict = field(default_factory=dict)

    def to_dict(self):
        return asdict(self)


def _as_2d(train):
    x = np.asarray(train, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    if x.ndim != 2:
        raise ValueError('train must be (T, C), got shape {}'.format(x.shape))
    std = x.std(axis=0)
    keep = std > 1e-12                       # constant channels carry no period
    if not keep.any():
        raise ValueError('all channels are constant')
    return x[:, keep]


def _zscore(x):
    return (x - x.mean(axis=0)) / x.std(axis=0)


def channel_mean_spectrum(x):
    """Steps 1-2: amplitude spectrum of the differenced, Hann-windowed series."""
    d = np.diff(x, axis=0)
    d = d[:, d.std(axis=0) > 1e-12]
    d = _zscore(d) * np.hanning(d.shape[0])[:, None]
    amp = np.abs(np.fft.rfft(d, axis=0)).mean(axis=1)
    return amp, d.shape[0]                   # amp[0] is the DC term


def channel_mean_acf(x, max_lag):
    """ACF of the raw series (per channel, then averaged), lags 0..max_lag."""
    z = _zscore(x)
    T = z.shape[0]
    n_fft = 1 << int(np.ceil(np.log2(2 * T)))
    spec = np.fft.rfft(z, n=n_fft, axis=0)
    acov = np.fft.irfft(spec * np.conj(spec), n=n_fft, axis=0)[:max_lag + 1]
    acf = acov / acov[0]
    return acf.mean(axis=1)


def _is_local_max(acf, p):
    return acf[p] >= acf[p - 1] and acf[p] >= acf[p + 1]


def _divisors_in(p, lo, hi):
    return [d for d in range(lo, hi + 1) if p % d == 0]


# Thresholds are fixed after tuning on synthetic data only (docs/M1_devlog.md,
# step 2): acf_thr 0.3 -> 0.2 on 2026-12-04; harm_ratio 0.9 and long_thr 48 kept.
def _pick_divisors(p, max_divisor, max_final, how):
    divs = _divisors_in(p, 2, max_divisor)            # ascending
    if how == 'largest' or len(divs) <= max_final:
        picked = divs[-max_final:]
    elif how == 'spread':
        # evenly spaced by rank over all divisors, always keeping the smallest and largest
        idx = np.unique(np.round(np.linspace(0, len(divs) - 1, max_final)).astype(int))
        picked = [divs[i] for i in idx]
    else:
        raise ValueError('divisor_pick must be "largest" or "spread"')
    return sorted(picked, reverse=True)


# Named presets. v1 follows the spec literally (every result up to 2026-12-06); v2 adds the
# two changes chosen on synthetic data / the validation split (docs/M1_devlog.md, step 8).
# The pipeline default is v2 (run_longExp.py --ap_version, docs/M1_devlog.md step 14);
# the keyword defaults of estimate_period() below are still the v1 values.
PRESETS = {
    'v1': dict(peak_tol=0, divisor_pick='largest'),
    'v2': dict(peak_tol=1, divisor_pick='spread'),
}


def estimate_period(train, L, k=5, acf_thr=0.2, harm_ratio=0.9, long_thr=48,
                    max_divisor=24, max_final=5, refine=True, peak_tol=0,
                    divisor_pick='largest'):
    """Estimate the period w from a training array of shape (T, C).

    peak_tol: 0 = spec (ACF(p) itself must be a local maximum). With peak_tol = t > 0 a
        candidate passes the local-max check if the ACF has a local maximum within
        p +- t, and passed candidates within t of each other count as one peak, kept
        at the member with the largest FFT amplitude (the others get merged_into it).
    divisor_pick: for p > long_thr, which divisors in [2, max_divisor] to keep when
        there are more than max_final: 'largest' (v1) or 'spread' (evenly spaced by
        rank, always including the smallest and the largest).

    refine: the FFT grid is coarse for long periods (bin spacing ~ p^2 / N, e.g.
        about 3 for p = 168, N = 8639), so round(N / f) can miss the true lag by
        a few steps. With refine=True a candidate whose half bin spacing
        round(p^2 / (2N)) is >= 1 is moved to the highest-ACF lag within that
        range before the local-max check; short periods are never moved.
        With refine=False the spec is followed literally.
    """
    x = _as_2d(train)
    p_max = int(L // 4)
    if p_max < 2:
        raise ValueError('L must be >= 8 so that L/4 >= 2')

    amp, N = channel_mean_spectrum(x)
    order = np.argsort(amp[1:])[::-1] + 1    # frequency bins by amplitude, DC removed

    max_lag = p_max + int(np.ceil(p_max ** 2 / (2 * N))) + 2
    acf = channel_mean_acf(x, max_lag)

    # step 2: top-k distinct candidate periods
    cands, seen = [], set()
    for f in order:
        p = int(round(N / f))
        if p < 2 or p > p_max:
            continue
        # half the FFT bin spacing, in lags; 0 for short periods (grid is exact enough)
        half = int(round(p * p / (2.0 * N))) if refine else 0
        if half >= 1:
            lo, hi = max(2, p - half), min(p_max, p + half)
            p_ref = lo + int(np.argmax(acf[lo:hi + 1]))
        else:
            p_ref = p
        if p_ref in seen:
            continue
        seen.add(p_ref)
        cands.append(Candidate(period=p_ref, fft_period=p, amplitude=float(amp[f])))
        if len(cands) == k:
            break

    # step 3: ACF verification on the raw series
    for c in cands:
        c.acf = float(acf[c.period])
        lags = range(max(2, c.period - peak_tol), min(max_lag - 1, c.period + peak_tol) + 1)
        c.local_max = bool(any(_is_local_max(acf, q) for q in lags))
        c.passed = c.local_max and c.acf >= acf_thr

    passed = sorted([c for c in cands if c.passed], key=lambda c: c.period)
    params = dict(L=L, k=k, acf_thr=acf_thr, harm_ratio=harm_ratio, long_thr=long_thr,
                  max_divisor=max_divisor, max_final=max_final, refine=refine, N=N,
                  peak_tol=peak_tol, divisor_pick=divisor_pick)

    # peak_tol > 0: passed candidates within peak_tol of each other are one peak,
    # kept at the member with the largest FFT amplitude
    if peak_tol > 0:
        for c in sorted(passed, key=lambda c: c.amplitude, reverse=True):
            if c.merged_into is not None:
                continue
            for q in passed:
                if q is not c and q.merged_into is None and abs(q.period - c.period) <= peak_tol \
                        and q.amplitude <= c.amplitude:
                    q.merged_into = c.period
    heads = [c for c in passed if c.merged_into is None]

    # step 5: no period
    if not passed:
        conf = max((c.acf for c in cands), default=float('nan'))
        return PeriodResult(w=2, confidence=float(conf), no_period=True, detected_period=None,
                            final_candidates=[2], candidates=cands, params=params)

    # step 4: merge harmonics into their multiple (2p first, then 3p; tolerance +-1)
    by_period = {c.period: c for c in passed}
    for c in heads:
        for mult in (2, 3):
            target = [q for q in heads
                      if q is not c and abs(q.period - mult * c.period) <= 1
                      and q.acf >= harm_ratio * c.acf]
            if target:
                c.merged_into = max(target, key=lambda q: q.acf).period
                break

    def root(c):
        while c.merged_into is not None:
            c = by_period[c.merged_into]
        return c

    # main period = surviving group with the largest FFT amplitude (any member)
    groups = {}
    for c in passed:
        r = root(c)
        groups[r.period] = max(groups.get(r.period, 0.0), c.amplitude)
    survivors = sorted(groups, key=lambda p: groups[p], reverse=True)
    main = survivors[0]

    # step 6: long periods -> largest divisors in [2, max_divisor]
    final = []
    for p in survivors:
        opts = [p] if p <= long_thr else _pick_divisors(p, max_divisor, max_final, divisor_pick)
        for o in opts:
            if o not in final:
                final.append(o)
    final = final[:max_final]
    if not final:                            # e.g. a prime p > long_thr
        final = [2]

    return PeriodResult(w=final[0], confidence=float(by_period[main].acf), no_period=False,
                        detected_period=main, final_candidates=final, candidates=cands,
                        params=params)


if __name__ == '__main__':
    import argparse
    import json
    import pandas as pd

    ap = argparse.ArgumentParser(description='Estimate the SparseTSF period from a CSV training split.')
    ap.add_argument('csv')
    ap.add_argument('--train_rows', type=int, required=True, help='number of leading rows in the training split')
    ap.add_argument('--L', type=int, default=720)
    ap.add_argument('--k', type=int, default=5)
    a = ap.parse_args()
    df = pd.read_csv(a.csv)
    data = df.drop(columns=[c for c in df.columns if c == 'date']).values[:a.train_rows]
    print(json.dumps(estimate_period(data, a.L, a.k).to_dict(), indent=2))
