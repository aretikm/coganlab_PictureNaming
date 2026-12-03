"""
Cross-modal decoding of task intention (LS vs JL).

Is the "I am going to speak" signal shared across modalities? For each electrode group,
stimulus-locked, decode condition (LS vs JL) and test it across modality:

             test sound      test image
  train sound  sound-sound   sound-image
  train image  image-sound   image-image

Matched folds (as in condition_generalization.py): each modality is balanced to the same
number of trials per condition x token (so token cannot drive the condition decoder), split
with StratifiedKFold on condition x token, and in fold k ONE classifier trained on modality
A's training split is scored on A's held-out trials (within) and on the same number of
B's held-out trials (cross). Repeated n_repeats times with new subsamples/splits.

Two metrics per cell:
  accuracy : needs the decision threshold to transfer.
  auc      : ROC AUC of the SVM decision value; threshold-free. LS vs JL is partly an overall
             amplitude difference, and overall amplitude also differs between modalities,
             so a shared LS/JL axis can transfer while the threshold is off (cross accuracy
             near 0.5, cross AUC high). Read AUC for "is the axis shared".

Null: condition labels are shuffled ONCE per permutation at the dataset level (within
modality and within token, so token balance is kept), then the whole pipeline is rerun.

Analyses:
  sliding    : -0.5 to 2 s, win=10 samples (100 ms), step=2
  single     : 0 to 1 s, full resolution
  single_pre : -0.5 to 0 s, full resolution (task set before the stimulus?)

Saves one .npy per group/analysis and rebuilds summary_single.csv.

Usage:  python cross_modal_intention.py               # all groups
        python cross_modal_intention.py SM_common     # one group
"""
import os
import sys
import csv
import glob
import json

import numpy as np
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC

from sliding_decode import ROOT, prep_test, window
from condition_generalization import prep_train_safe
from decode_utils import time_perm_cluster_sig

# ----------------------------------------------------------------------------- settings
LOCK = 'stim'
MODS = ('sound', 'image')
CONDS = ('LS', 'JL')                     # label 0 = LS, 1 = JL
CELLS = ['sound-sound', 'sound-image', 'image-image', 'image-sound']   # train-test
METRICS = ['accuracy', 'auc']
CHANCE = 0.5

# same channels are used for both modalities (cross-modal needs identical features)
GROUPS = {
    'perception_sound': 'sensory_sound_AIT',
    'perception_image': 'sensory_image_AIT',
    'SM_sound':         'SM_sound_AIT',
    'SM_image':         'SM_image_AIT',
    'SM_common':        'SM_common_AIT',
}

ANALYSES = {
    'sliding':    dict(tmin=-0.5, tmax=2.0, win=10, step=2),
    'single':     dict(tmin=0.0, tmax=1.0, win=None, step=None),
    'single_pre': dict(tmin=-0.5, tmax=0.0, win=None, step=None),
}


# ----------------------------------------------------------------------------- loading
def load_intention(root, roi_spec, tmin, tmax, mods=MODS, conds=CONDS, lock=LOCK,
                   use_suff='v2', chan_nan_thresh=0.5, trial_nan_thresh=0.5):
    """Load LS and JL trials of both modalities on ONE shared channel set.

    Returns {mod: (X (trials, ch, time), y_cond (0=LS, 1=JL), tok)}, times, kept channels.
    Empty trial slots (JL slots 10-19) are dropped before the channel rule; the channel
    rule is applied per modality x condition so no epoch can be dominated by NaNs.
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

    raw = {}                                                        # (mod, cond) -> (X, tok)
    for mod in mods:
        for cond in conds:
            arr = np.asarray(z[epochs.index(f'{lock}_{mod}_{cond}')][:, ch_idx][..., i0:i1],
                             dtype=np.float32)                      # (tok, ch, trial, time)
            n_tok, n_ch, n_tr, n_t = arr.shape
            X = arr.transpose(0, 2, 1, 3).reshape(n_tok * n_tr, n_ch, n_t)
            tok = np.repeat(np.arange(n_tok), n_tr)
            nonempty = ~np.isnan(X).all(axis=(1, 2))
            raw[mod, cond] = (X[nonempty], tok[nonempty])

    keep_ch = np.ones(len(ch_idx), bool)
    for X, _ in raw.values():
        keep_ch &= np.isnan(X).any(-1).mean(0) <= chan_nan_thresh

    data = {}
    for mod in mods:
        Xs, ys, toks = [], [], []
        for ci, cond in enumerate(conds):
            X, tok = raw[mod, cond]
            X = X[:, keep_ch]
            keep_tr = np.isnan(X).any(-1).mean(1) <= trial_nan_thresh
            Xs.append(X[keep_tr]); toks.append(tok[keep_tr])
            ys.append(np.full(keep_tr.sum(), ci))
        data[mod] = (np.concatenate(Xs), np.concatenate(ys), np.concatenate(toks))
    return data, times[i0:i1], ch_idx[keep_ch]


# ----------------------------------------------------------------------------- decoding
def balance(data, rng):
    """Subsample every modality to the same n per condition x token (min over all cells)."""
    strata = {(c, t) for _, y, tok in data.values() for c, t in zip(y, tok)}
    n = min(int(((y == c) & (tok == t)).sum()) for _, y, tok in data.values() for c, t in strata)
    out = {}
    for mod, (X, y, tok) in data.items():
        idx = np.concatenate([rng.choice(np.where((y == c) & (tok == t))[0], n, replace=False)
                              for c, t in sorted(strata)])
        out[mod] = (X[idx], y[idx], tok[idx])
    return out, n


def shuffle_conditions(data, rng):
    """Null: permute condition labels within each modality x token, once for the dataset."""
    out = {}
    for mod, (X, y, tok) in data.items():
        y = y.copy()
        for t in np.unique(tok):
            m = np.where(tok == t)[0]
            y[m] = rng.permutation(y[m])
        out[mod] = (X, y, tok)
    return out


def decode_cross_modal(data, starts, win, n_splits=5, n_repeats=10, seed=0, perm_seed=None):
    """All four train->test cells with matched folds.

    Returns (n_repeats, n_splits, 2 metrics, 4 cells, n_windows); metrics in METRICS order,
    cells in CELLS order. perm_seed: shuffle condition labels once (dataset level) first.
    """
    if perm_seed is not None:
        data = shuffle_conditions(data, np.random.default_rng(perm_seed))
    out = np.zeros((n_repeats, n_splits, len(METRICS), len(CELLS), len(starts)))
    for r in range(n_repeats):
        rng = np.random.default_rng(seed + r)
        d, _ = balance(data, rng)
        n_tok = max(int(tok.max()) for _, _, tok in d.values()) + 1
        folds = {m: list(StratifiedKFold(n_splits, shuffle=True, random_state=seed + r)
                         .split(np.zeros(len(y)), y * n_tok + tok))        # condition x token
                 for m, (_, y, tok) in d.items()}
        for k in range(n_splits):
            test = {}
            for m, (X, y, _) in d.items():
                te = folds[m][k][1]
                test[m] = (prep_test(X[te], rng), y[te])
            for a, b in (('sound', 'image'), ('image', 'sound')):
                X, y, _ = d[a]
                tr = folds[a][k][0]
                Xtr = prep_train_safe(X[tr], y[tr], rng)
                i_within, i_cross = CELLS.index(f'{a}-{a}'), CELLS.index(f'{a}-{b}')
                for w, s in enumerate(starts):
                    clf = SVC(kernel='linear').fit(window(Xtr, s, win), y[tr])
                    for ci, tm in ((i_within, a), (i_cross, b)):
                        Xte = window(test[tm][0], s, win)
                        out[r, k, 0, ci, w] = clf.score(Xte, test[tm][1])
                        out[r, k, 1, ci, w] = roc_auc_score(test[tm][1], clf.decision_function(Xte))
    return out


# ----------------------------------------------------------------------------- driver
def significance(real, null, analysis, n_perms):
    """real (2, 4, n_win), null (n_perms, 2, 4, n_win) -> sig mask, p (both (2, 4, n_win))."""
    sig = np.zeros(real.shape, bool)
    p = np.zeros(real.shape)
    for mi in range(real.shape[0]):
        for c in range(real.shape[1]):
            if analysis == 'sliding':
                m, pv = time_perm_cluster_sig(real[mi, c], null[:, mi, c], p_thresh=0.05,
                                              perms=n_perms, tails=1)
                sig[mi, c], p[mi, c] = np.asarray(m, bool), pv
            else:
                p[mi, c] = (np.sum(null[:, mi, c] >= real[mi, c], axis=0) + 1) / (n_perms + 1)
                sig[mi, c] = p[mi, c] < 0.05
    return sig, p


def run_one(root, group, analysis, save_dir, n_splits=5, n_repeats=10, n_perms=200,
            n_jobs=-1):
    """One group x analysis: real 2x2 (accuracy + AUC), dataset-level null, significance."""
    roi_key = GROUPS[group]
    fname = os.path.join(save_dir, f'{group}_{analysis}.npy')
    if os.path.exists(fname):
        print(f'skip {fname}')
        return
    cfg = ANALYSES[analysis]
    data, t, ch_kept = load_intention(root, roi_key, cfg['tmin'], cfg['tmax'])
    assert data['sound'][0].shape[1:] == data['image'][0].shape[1:]  # same ch x time features

    if cfg['win'] is None:
        win, step, starts = len(t), None, np.array([0])
    else:
        win, step = cfg['win'], cfg['step']
        starts = np.arange(0, len(t) - win + 1, step)
    centers = t[starts + win // 2]
    _, n_per = balance(data, np.random.default_rng(0))
    print(f'{group} ({roi_key}) {analysis}: {len(ch_kept)} ch, {win} samples/window '
          f'({len(ch_kept) * win} features), {len(starts)} windows, '
          f'{n_per} trials per condition x token per modality')

    fold = decode_cross_modal(data, starts, win, n_splits, n_repeats)
    real = fold.mean((0, 1))                                        # (2, 4, n_win)
    null = np.stack(Parallel(n_jobs=n_jobs, backend='loky')(
        delayed(decode_cross_modal)(data, starts, win, n_splits, n_repeats, perm_seed=s)
        for s in range(1, n_perms + 1))).mean((1, 2))               # (n_perms, 2, 4, n_win)
    sig, p = significance(real, null, analysis, n_perms)

    os.makedirs(save_dir, exist_ok=True)
    res = dict(group=group, roi=roi_key, analysis=analysis, lock=LOCK, cells=CELLS,
               metrics=METRICS, chance=CHANCE, times=centers,
               n_channels=len(ch_kept), channels=ch_kept, n_per_cond_token=n_per,
               win=win, step=step, n_splits=n_splits, n_repeats=n_repeats, n_perms=n_perms,
               tmin=cfg['tmin'], tmax=cfg['tmax'])
    for mi, metric in enumerate(METRICS):
        res[metric] = real[mi]                                      # (4, n_win)
        res[f'fold_{metric}'] = fold[:, :, mi]                      # (rep, split, 4, n_win)
        res[f'null_{metric}'] = null[:, mi]                         # (n_perms, 4, n_win)
        res[f'p_{metric}'] = p[mi]
        res[f'sig_{metric}'] = sig[mi]
    np.save(fname, res, allow_pickle=True)


def write_summary(save_dir):
    """Rebuild summary_single.csv from every single-window file (one row per group x cell)."""
    rows = []
    for f in sorted(glob.glob(os.path.join(save_dir, '*_single*.npy'))):
        r = np.load(f, allow_pickle=True).item()
        for c, cell in enumerate(r['cells']):
            tr, te = cell.split('-')
            rows.append(dict(group=r['group'], roi=r['roi'], analysis=r['analysis'],
                             window=f"{r['tmin']}-{r['tmax']}", train=tr, test=te,
                             accuracy=round(float(r['accuracy'][c, 0]), 4),
                             p_accuracy=round(float(r['p_accuracy'][c, 0]), 4),
                             auc=round(float(r['auc'][c, 0]), 4),
                             p_auc=round(float(r['p_auc'][c, 0]), 4),
                             n_channels=r['n_channels'], n_per_cond_token=r['n_per_cond_token']))
    if not rows:
        return
    out = os.path.join(save_dir, 'summary_single.csv')
    with open(out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f'wrote {out} ({len(rows)} rows)')


if __name__ == '__main__':
    SAVE_DIR = os.path.join(ROOT, 'derivatives', 'decoding', 'cross_modal_intention')
    groups = sys.argv[1:] or list(GROUPS)
    for group in groups:
        for analysis in ANALYSES:
            run_one(ROOT, group, analysis, SAVE_DIR)
    write_summary(SAVE_DIR)
