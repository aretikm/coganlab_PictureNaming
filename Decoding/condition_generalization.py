"""
Cross-condition token decoding: does the intention to speak (LS) change the sensory code
relative to just listening/looking (JL)?

For each modality (sound, image) x electrode group (perception-only, modality-specific SM,
common SM), stimulus-locked, a 2x2 of train -> test condition:

            test LS    test JL
  train LS  LS-LS      LS-JL
  train JL  JL-LS      JL-JL

Matched folds: LS and JL are subsampled to the same number of trials per token, each is
split with StratifiedKFold, and in fold k ONE classifier trained on condition A's training
split is scored on A's held-out trials (within) and on B's held-out trials of the same
size (cross). So within and cross come from the same classifier and the same train size.
The subsample + fold split is repeated n_repeats times and averaged (JL has only 10
pseudo-trials per token, so single splits are noisy).

Two analyses:
  sliding : -0.5 to 2 s, win=10 samples (100 ms), step=2
  single  : one 0 to 1 s window, full resolution (n_ch * 100 features)
Features: (trials, ch, time) -> (trials, ch*time), ordered c1t1, c1t2, ..., c2t1, ...

Null (step 1): shuffle the training labels inside every fold; same subsamples/folds as the
real run, so only the labels differ.

Saves one .npy per modality/group/analysis and rebuilds summary_single.csv.

Usage:  python condition_generalization.py                     # everything
        python condition_generalization.py sound               # one modality
        python condition_generalization.py sound SM_common     # one modality x group
"""
import os
import sys
import csv
import glob
import json

import numpy as np
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC

# sliding_decode sets up sys.path / ROOT and holds the shared NaN-fill + feature helpers
from sliding_decode import ROOT, prep_test, window
from decode_utils import time_perm_cluster_sig
from ieeg.calc.oversample import mixup2

# ----------------------------------------------------------------------------- settings
LOCK = 'stim'                       # JL only exists stimulus-locked
CONDS = ('LS', 'JL')
CELLS = ['LS-LS', 'LS-JL', 'JL-JL', 'JL-LS']   # train-test
CHANCE = 0.25
MODALITIES = ['sound', 'image']     # image only for now; 'visual' (image+text) later

# group label -> key in sig_indices_v2.json (filled in per modality)
GROUPS = {
    'perception':  'sensory_{mod}_AIT',
    'SM_specific': 'SM_{mod}_AIT',
    'SM_common':   'SM_common_AIT',
}

ANALYSES = {
    #          (tmin, tmax), win (samples) or None = whole window, step
    'sliding': dict(tmin=-0.5, tmax=2.0, win=10, step=2),
    'single':  dict(tmin=0.0, tmax=1.0, win=None, step=None),
}


# ----------------------------------------------------------------------------- loading
def load_conditions(root, roi_spec, mod, tmin, tmax, conds=CONDS, lock=LOCK,
                    use_suff='v2', chan_nan_thresh=0.5, trial_nan_thresh=0.5):
    """Load LS and JL trials of one modality on ONE shared channel set.

    Returns {cond: (X (trials, ch, time), y (trials,))}, times, kept channel indices.
    Order matters: empty trial slots (JL slots 10-19 are all-NaN) are dropped first,
    otherwise the channel rule would see every channel as >= 50% NaN in JL.
    """
    stats = os.path.join(root, 'derivatives', 'stats', 'group')
    labels = np.load(os.path.join(stats, 'zscore_labels.npz'), allow_pickle=True)
    epochs = [str(e) for e in labels['0']]
    times = np.round(labels['4'].astype(float), 2)
    z = np.load(os.path.join(stats, 'zscore.npy'), mmap_mode='r')

    if isinstance(roi_spec, str):
        with open(os.path.join(stats, f'sig_indices_{use_suff}.json')) as f:
            roi_spec = json.load(f)[roi_spec]
    ch_idx = np.sort(np.asarray(roi_spec, dtype=int))

    i0 = np.searchsorted(times, tmin - 1e-6)
    i1 = np.searchsorted(times, tmax - 1e-6)

    raw = {}
    for cond in conds:
        arr = np.asarray(z[epochs.index(f'{lock}_{mod}_{cond}')][:, ch_idx][..., i0:i1],
                         dtype=np.float32)                          # (tok, ch, trial, time)
        n_tok, n_ch, n_tr, n_t = arr.shape
        X = arr.transpose(0, 2, 1, 3).reshape(n_tok * n_tr, n_ch, n_t)
        y = np.repeat(np.arange(n_tok), n_tr)
        nonempty = ~np.isnan(X).all(axis=(1, 2))                    # drop empty slots
        raw[cond] = (X[nonempty], y[nonempty])

    keep_ch = np.ones(len(ch_idx), bool)
    for X, _ in raw.values():
        keep_ch &= np.isnan(X).any(-1).mean(0) <= chan_nan_thresh

    data = {}
    for cond, (X, y) in raw.items():
        X = X[:, keep_ch]
        keep_tr = np.isnan(X).any(-1).mean(1) <= trial_nan_thresh
        data[cond] = (X[keep_tr], y[keep_tr])
    return data, times[i0:i1], ch_idx[keep_ch]


# ----------------------------------------------------------------------------- decoding
def prep_train_safe(X, y, rng):
    """Training NaN fill: mixup2 (as in sample_fold), made safe and seeded.

    mixup2 fills a NaN trial from a same-label trial with data in that channel, and crashes
    if there is none. With shuffled labels (null) a label can end up with no data in a
    channel, so those channel x label combos get N(0, 1) first (same as the test fill).
    The seed is drawn from rng up front, and the N(0, 1) fill uses its own generator, so
    real and null runs consume rng identically and get the same test fills.
    """
    seed = int(rng.integers(2 ** 31))
    X = X.copy()
    nan_tr = np.isnan(X).any(-1)                        # (trials, ch)
    fill_rng = np.random.default_rng(seed)
    for lab in np.unique(y):
        m = y == lab
        empty = nan_tr[m].all(0)                        # channels with no data for this label
        if empty.any():
            ix = np.ix_(m, empty)
            sub = X[ix]
            X[ix] = np.where(np.isnan(sub), fill_rng.normal(0, 1, sub.shape), sub)
    # mixup2 draws from the global RNG; seed it once here (passing seed= to mixup2 would
    # reseed for every channel and give every channel the same random sequence)
    np.random.seed(seed)
    mixup2(X, y, 0)
    return np.nan_to_num(X)


def equalize(data, rng):
    """Subsample every condition to the same number of trials per token (min over conds)."""
    toks = np.unique(np.concatenate([y for _, y in data.values()]))
    n_per = {t: min(int((y == t).sum()) for _, y in data.values()) for t in toks}
    out = {}
    for cond, (X, y) in data.items():
        idx = np.concatenate([rng.choice(np.where(y == t)[0], n_per[t], replace=False)
                              for t in toks])
        out[cond] = (X[idx], y[idx])
    return out, n_per


def decode_2x2(data, starts, win, n_splits=5, n_repeats=10, seed=0, perm_seed=None):
    """All four train->test cells with matched folds.

    Returns fold-level accuracy (n_repeats, n_splits, 4, n_windows), cells in CELLS order.
    perm_seed: shuffle the training labels inside every fold (null). The subsamples, folds
    and NaN fills are seeded by `seed` only, so real and null runs differ only in labels.
    """
    perm_rng = None if perm_seed is None else np.random.default_rng(perm_seed)
    out = np.zeros((n_repeats, n_splits, len(CELLS), len(starts)))
    for r in range(n_repeats):
        rng = np.random.default_rng(seed + r)
        d, _ = equalize(data, rng)
        folds = {c: list(StratifiedKFold(n_splits, shuffle=True, random_state=seed + r)
                         .split(np.zeros(len(y)), y))
                 for c, (_, y) in d.items()}
        for k in range(n_splits):
            test = {}
            for c, (X, y) in d.items():
                te = folds[c][k][1]
                test[c] = (prep_test(X[te], rng), y[te])
            for a, b in (('LS', 'JL'), ('JL', 'LS')):
                X, y = d[a]
                tr = folds[a][k][0]
                ytr = y[tr] if perm_rng is None else perm_rng.permutation(y[tr])
                Xtr = prep_train_safe(X[tr], ytr, rng)
                i_within, i_cross = CELLS.index(f'{a}-{a}'), CELLS.index(f'{a}-{b}')
                for w, s in enumerate(starts):
                    clf = SVC(kernel='linear').fit(window(Xtr, s, win), ytr)
                    out[r, k, i_within, w] = clf.score(window(test[a][0], s, win), test[a][1])
                    out[r, k, i_cross, w] = clf.score(window(test[b][0], s, win), test[b][1])
    return out


# ----------------------------------------------------------------------------- driver
def run_one(root, mod, group, analysis, save_dir, n_splits=5, n_repeats=10,
            n_perms=100, n_jobs=-1):
    """One modality x group x analysis: real 2x2, label-shuffle null, significance; save."""
    roi_key = GROUPS[group].format(mod=mod)
    fname = os.path.join(save_dir, f'{mod}_{group}_{analysis}.npy')
    if os.path.exists(fname):
        print(f'skip {fname}')
        return
    cfg = ANALYSES[analysis]
    data, t, ch_kept = load_conditions(root, roi_key, mod, cfg['tmin'], cfg['tmax'])
    assert data['LS'][0].shape[1:] == data['JL'][0].shape[1:]       # same ch x time features

    if cfg['win'] is None:                                          # one window, full res
        win, step, starts = len(t), None, np.array([0])
    else:
        win, step = cfg['win'], cfg['step']
        starts = np.arange(0, len(t) - win + 1, step)
    centers = t[starts + win // 2]
    _, n_per = equalize(data, np.random.default_rng(0))
    print(f'{mod} {group} ({roi_key}) {analysis}: {len(ch_kept)} ch, {win} samples/window '
          f'({len(ch_kept) * win} features), {len(starts)} windows, '
          f'trials/token {list(n_per.values())}')

    fold_acc = decode_2x2(data, starts, win, n_splits, n_repeats)
    acc = fold_acc.mean((0, 1))                                     # (4, n_win)
    null = np.stack(Parallel(n_jobs=n_jobs, backend='loky')(
        delayed(decode_2x2)(data, starts, win, n_splits, n_repeats, perm_seed=s)
        for s in range(1, n_perms + 1))).mean((1, 2))               # (n_perms, 4, n_win)

    sig_mask = np.zeros(acc.shape, bool)
    p_vals = np.zeros(acc.shape)
    for c in range(len(CELLS)):
        if analysis == 'sliding':
            m, p = time_perm_cluster_sig(acc[c], null[:, c], p_thresh=0.05, perms=n_perms, tails=1)
            sig_mask[c], p_vals[c] = np.asarray(m, bool), p
        else:
            p_vals[c] = (np.sum(null[:, c] >= acc[c], axis=0) + 1) / (n_perms + 1)
            sig_mask[c] = p_vals[c] < 0.05

    os.makedirs(save_dir, exist_ok=True)
    np.save(fname, dict(modality=mod, group=group, roi=roi_key, analysis=analysis, lock=LOCK,
                        cells=CELLS, times=centers, accuracy=acc, fold_acc=fold_acc,
                        null=null, p_vs_chance=p_vals, sig_mask=sig_mask,
                        n_channels=len(ch_kept), channels=ch_kept,
                        n_trials_per_token=np.array(list(n_per.values())),
                        win=win, step=step, n_splits=n_splits, n_repeats=n_repeats,
                        n_perms=n_perms, tmin=cfg['tmin'], tmax=cfg['tmax']),
            allow_pickle=True)


def write_summary(save_dir):
    """Rebuild summary_single.csv from every *_single.npy (one row per modality x group x cell)."""
    rows = []
    for f in sorted(glob.glob(os.path.join(save_dir, '*_single.npy'))):
        r = np.load(f, allow_pickle=True).item()
        for c, cell in enumerate(r['cells']):
            tr, te = cell.split('-')
            rows.append(dict(modality=r['modality'], group=r['group'], roi=r['roi'],
                             train=tr, test=te, accuracy=round(float(r['accuracy'][c, 0]), 4),
                             p_vs_chance=round(float(r['p_vs_chance'][c, 0]), 4),
                             n_channels=r['n_channels'],
                             n_trials_per_token=int(r['n_trials_per_token'].min())))
    if not rows:
        return
    out = os.path.join(save_dir, 'summary_single.csv')
    with open(out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f'wrote {out} ({len(rows)} rows)')


if __name__ == '__main__':
    SAVE_DIR = os.path.join(ROOT, 'derivatives', 'decoding', 'condition_generalization')
    mods = sys.argv[1:2] or MODALITIES
    groups = sys.argv[2:3] or list(GROUPS)
    for mod in mods:
        for group in groups:
            for analysis in ANALYSES:
                run_one(ROOT, mod, group, analysis, SAVE_DIR)
    write_summary(SAVE_DIR)
