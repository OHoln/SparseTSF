"""M1 glue between auto_period.py and the training script (run_longExp.py).

- estimate_cached : run estimate_period on the TRAINING split only and cache it
                    in auto_period_cache/{dataset}_L{seq_len}_k{k}.json
- select_period   : spec M1 step 7. If there is more than one final candidate,
                    train each once (seed SELECT_SEED, H = SELECT_H) and keep the one
                    with the lowest validation MSE. Only the validation split is
                    looked at; the choice is cached so other H / seeds reuse it.
- append_result   : one row in results.csv, columns exactly as in docs/spec.md.
"""
import copy
import csv
import json
import os
import random
import time

import numpy as np
import torch

from auto_period import estimate_period, PRESETS
from data_provider.data_factory import data_provider

ROOT = os.path.dirname(os.path.abspath(__file__))
CACHE_DIR = os.path.join(ROOT, 'auto_period_cache')
RESULTS_CSV = os.path.join(ROOT, 'results.csv')
RESULTS_COLUMNS = ['exp', 'model', 'dataset', 'L', 'H', 'w', 'variant', 'train_ratio',
                   'corruption', 'seed', 'mse', 'mae', 'params', 'epoch_time_s']

SELECT_SEED = 2023   # first seed of the repo's fix_seed_list (docs/spec.md, M1 step 7)
SELECT_H = 96


def dataset_name(args):
    """ETT files are named by --data; custom datasets by their file name."""
    if args.data == 'custom':
        return os.path.splitext(os.path.basename(args.data_path))[0]
    return args.data


def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)


def ap_version(args):
    return getattr(args, 'ap_version', 'v2')   # same default as run_longExp.py --ap_version


def _cache_path(args):
    # v1 keeps its original file name so earlier caches stay valid
    suffix = '' if ap_version(args) == 'v1' else '_' + ap_version(args)
    return os.path.join(CACHE_DIR, '{}_L{}_k{}{}.json'.format(dataset_name(args), args.seq_len, args.ap_k, suffix))


def _load(path):
    if os.path.exists(path):
        with open(path, encoding='utf-8') as f:
            return json.load(f)
    return None


def _save(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def estimate_cached(args):
    """Period estimate from the training split (data_x of flag='train' is exactly
    the training rows, standardized with the train-fitted scaler)."""
    path = _cache_path(args)
    cache = _load(path)
    if cache is not None:
        return cache
    train_set, _ = data_provider(args, 'train')
    train = np.asarray(train_set.data_x)
    res = estimate_period(train, L=args.seq_len, k=args.ap_k, **PRESETS[ap_version(args)])
    cache = dict(dataset=dataset_name(args), data_path=args.data_path, train_shape=list(train.shape),
                 estimate=res.to_dict(), selections={})
    _save(path, cache)
    print('[M1] estimate ({}) for {}: w={} detected={} no_period={} confidence={:.3f} final={}'.format(
        ap_version(args), cache['dataset'], res.w, res.detected_period, res.no_period, res.confidence, res.final_candidates))
    return cache


def _selection_key(args):
    # everything that changes a candidate's validation MSE
    return 'seed{}_H{}_{}_lr{}_ep{}_pat{}_bs{}'.format(
        SELECT_SEED, SELECT_H, args.model_type, args.learning_rate, args.train_epochs,
        args.patience, args.batch_size)


def select_period(args, Exp):
    """Return the chosen w and the cache entry describing how it was chosen."""
    path = _cache_path(args)
    cache = estimate_cached(args)
    key = _selection_key(args)
    if key in cache['selections']:
        sel = cache['selections'][key]
        print('[M1] cached selection {}: w={}'.format(key, sel['w']))
        return sel['w'], sel

    cands = cache['estimate']['final_candidates']
    sel = dict(candidates=cands, val_mse={}, train_runs=0, seconds=0.0)
    if len(cands) == 1:
        sel['w'] = cands[0]
    else:
        t0 = time.time()
        for w in cands:
            a = copy.deepcopy(args)
            a.period_len, a.pred_len = w, SELECT_H
            set_seed(SELECT_SEED)
            setting = 'M1sel_{}_sl{}_pl{}_{}_w{}_seed{}'.format(
                dataset_name(a), a.seq_len, a.pred_len, a.model_type, w, SELECT_SEED)
            exp = Exp(a)
            print('[M1] selection run: {}'.format(setting))
            exp.train(setting)                      # early stopping on the validation split
            vali_data, vali_loader = exp._get_data(flag='val')
            sel['val_mse'][str(w)] = float(exp.vali(vali_data, vali_loader, exp._select_criterion()))
            sel['train_runs'] += 1
            torch.cuda.empty_cache()
        sel['seconds'] = time.time() - t0
        sel['w'] = int(min(cands, key=lambda w: sel['val_mse'][str(w)]))
    cache['selections'][key] = sel
    _save(path, cache)
    print('[M1] selected w={} from {} (val MSE {}, {} training runs)'.format(
        sel['w'], cands, sel['val_mse'], sel['train_runs']))
    return sel['w'], sel


def append_result(row, path=RESULTS_CSV):
    missing = [c for c in RESULTS_COLUMNS if c not in row]
    if missing:
        raise ValueError('results row is missing {}'.format(missing))
    new = not os.path.exists(path)
    with open(path, 'a', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=RESULTS_COLUMNS)
        if new:
            w.writeheader()
        w.writerow({c: row[c] for c in RESULTS_COLUMNS})
