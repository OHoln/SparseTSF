"""Synthetic series for testing and tuning auto_period.py.

All generators return a float array of shape (T, C). Thresholds of
auto_period.py may only be tuned on these series, never on test-set results.
"""
import numpy as np

ETTH_TRAIN_T = 12 * 30 * 24        # 8640, ETTh1/ETTh2 training length
ETTM_TRAIN_T = 12 * 30 * 24 * 4    # 34560, ETTm1 training length
WEATHER_TRAIN_T = 36887            # int(52696 * 0.7), Weather training length


def _periodic(t, period, rng, harmonics=(1.0, 0.5, 0.3)):
    """One periodic component with a few harmonics and random phases."""
    out = np.zeros_like(t, dtype=np.float64)
    for h, a in enumerate(harmonics, start=1):
        out += a * np.sin(2 * np.pi * h * t / period + rng.uniform(0, 2 * np.pi))
    return out


def periodic(periods, T=ETTH_TRAIN_T, C=7, noise=0.5, weights=None,
             trend=0.5, drift=0.02, seed=0, harmonics=(1.0, 0.5, 0.3)):
    """Sum of periodic components + Gaussian noise + linear trend + slow random drift.

    periods : e.g. [24] or [24, 168]
    weights : amplitude of each period (default 1.0, 0.6, ...)
    harmonics: amplitudes of the 1st, 2nd, ... harmonic of every period;
               e.g. (0.4, 1.0) gives a "two peaks per day" shape where the
               12-step component dominates the 24-step one
    noise   : std of white noise relative to a unit-amplitude fundamental
    trend   : total linear change over the whole series (per channel, random sign)
    drift   : std of the random-walk increments (non-stationary level)
    """
    rng = np.random.default_rng(seed)
    t = np.arange(T, dtype=np.float64)
    if weights is None:
        weights = [1.0] + [0.6] * (len(periods) - 1)
    x = np.empty((T, C))
    for c in range(C):
        s = sum(w * rng.uniform(0.7, 1.3) * _periodic(t, p, rng, harmonics) for p, w in zip(periods, weights))
        s += noise * rng.standard_normal(T)
        s += rng.choice([-1, 1]) * trend * t / T
        s += np.cumsum(drift * rng.standard_normal(T))
        x[:, c] = rng.uniform(0.5, 20) * s + rng.uniform(-50, 50)   # arbitrary scale/offset
    return x


def random_walk(T=ETTH_TRAIN_T, C=8, seed=0):
    """Exchange-rate-like: independent random walks, no period."""
    rng = np.random.default_rng(seed)
    return np.cumsum(rng.standard_normal((T, C)), axis=0)


def ar1(phi=0.9, T=ETTH_TRAIN_T, C=7, seed=0):
    """Stationary AR(1) noise, no period."""
    rng = np.random.default_rng(seed)
    e = rng.standard_normal((T, C))
    x = np.empty_like(e)
    x[0] = e[0]
    for i in range(1, T):
        x[i] = phi * x[i - 1] + e[i]
    return x


def smooth_periodic(period, T=WEATHER_TRAIN_T, C=21, ar_phi=0.995, ar_std=0.1,
                    white=0.05, seed=0):
    """Weather-like long period with a FLAT ACF around the period (M1 diagnostic C).

    One pure sinusoid per channel (no harmonics) plus strongly autocorrelated AR(1)
    noise. A sinusoid's ACF is flat near its peak (cos(2*pi*d/period) ~ 1 for small d),
    so with noise the local maximum of the ACF can land 1 step away from the period.
    ar_std : std of the AR(1) innovations (stationary std = ar_std / sqrt(1 - ar_phi^2))
    """
    rng = np.random.default_rng(seed)
    t = np.arange(T, dtype=np.float64)
    x = np.empty((T, C))
    for c in range(C):
        s = rng.uniform(0.7, 1.3) * np.sin(2 * np.pi * t / period + rng.uniform(0, 2 * np.pi))
        e = ar_std * rng.standard_normal(T)
        a = np.empty(T)
        a[0] = e[0]
        for i in range(1, T):
            a[i] = ar_phi * a[i - 1] + e[i]
        s += a + white * rng.standard_normal(T)
        x[:, c] = rng.uniform(0.5, 20) * s + rng.uniform(-50, 50)
    return x
