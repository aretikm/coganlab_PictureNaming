"""Do PN-defined electrode groups carry word meaning in the Lexical task?

Electrodes are chosen entirely from Picture Naming (group sig_indices_v2.json, e.g. SM_common_AIT =
sensorimotor electrodes active in all three PN modalities). The semantic test uses entirely Lexical
data from the same patients, so selection and test are independent.

Pipeline, per PN electrode group (ROI):
  1. For every patient who did PN and Lexical, load Lexical 'stim' trials (Delay and/or NoDelay,
     all channels, 0-1 s), keep the channels that belong to the ROI (matched by name), and average
     time into N_BINS bins.
  2. Pool patients into pseudo-trials: pseudo-trial k of a word stacks every patient's k-th trial of
     that word (trial order shuffled per patient; NaN where a patient has fewer repeats). Pseudo-trials
     with > 50% missing features are dropped. Repeated N_PAIRINGS times with different random pairings.
  3. Leave-two-words-out ridge decoding (impute -> standardise -> ridge, fitted on training trials
     only), predictions averaged per held-out word, scored with 2v2 (chance 0.5). Same as the
     within-Lexical decoding in playground.ipynb.
  4. Null: shuffle the word -> target mapping (N_PERM times). Ridge predictions are linear in the
     training targets, so each held-out pair is fitted once and every shuffle is scored from that fit
     (identical to refitting, much faster). Observed and null scores are averaged over pairings.

Targets (what is decoded):
  semantic        word2vec embedding
  phoneme         bag-of-phonemes (CMUdict) - control: is there phonological information?
  semantic_resid  word2vec with the part predictable from sound features removed (OLS on the top
                  N_CTRL_PCS principal components of phoneme-bag + place-of-articulation [+ spectrogram]
                  features). The regression is refitted on the training words of every fold and applied
                  to the held-out pair (fitting it on all words makes held-out residuals anti-correlated
                  with sound and pushes 2v2 below chance). Significant = meaning beyond sound features.
  semantic_pc50   word2vec projected onto the top SEM_PCS (50) principal components of word2vec's
                  PCA_VOCAB most frequent words (a fixed basis, as in most embedding studies).
  semantic_resid_pc50   the same, with the sound part removed per fold as for semantic_resid.
                  (Ridge is linear in its targets, so the PCA targets leave the decoder unchanged and only
                  change the space 2v2 is scored in.)

Outputs (in OUT_DIR):
  lexsem_pn_rois.csv          one row per (roi, target): 2v2, null mean / 95th pct, p, FDR p
  lexsem_pn_rois.png          observed 2v2 vs null per ROI and target
  lexsem_pn_rois_nulls.npz    observed and null scores
"""
import json
import os
import sys
import warnings
from collections import Counter, defaultdict
from pathlib import Path
from sys import platform

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# ---------------------------------------------------------------- paths
if platform == "linux":
    lex = "/hpc/home/akm87/scripts/coganlab_Lexical"
elif platform == "darwin":
    lex = "/Users/areti/Documents/Duke/CoganLab/coganlab_Lexical"
else:
    lex = "C:\\Users\\akm87\\Documents\\github\\coganlab_Lexical"
sys.path.append(os.path.join(lex, "Decoding"))
from aligner_utils import load_data  # noqa: E402

PN_root = "C:\\Users\\akm87\\Box\\CoganLab\\BIDS-1.3_PictureNaming"
DELAY_root = "C:\\Users\\akm87\\Box\\CoganLab\\BIDS-1.0_LexicalDecRepDelay"
NODELAY_root = "C:\\Users\\akm87\\Box\\CoganLab\\BIDS-1.0_LexicalDecRepNoDelay"
PN_GROUP = os.path.join(PN_root, "BIDS", "derivatives", "stats", "group")
OUT_DIR = os.path.join(PN_root, "BIDS", "derivatives", "semantic_decoding")

# ---------------------------------------------------------------- settings
ROIS = ["SM_common_AIT", "SM_sound_AIT", "motor_common_AIT", "sensory_sound_AIT", "all_AIT"]
# ROIS = ["motor_common_AIT", "sensory_sound_AIT", "all_AIT"]

# ROIS =  ["SM_common_AIT", "SM_sound_AIT"]
USE_SUFF = "v2"
LEX_COND = "stim"               # Lexical condition (stimulus-locked)
DATA_WINDOW = (0.0, 1.0)
N_BINS = 10                     # time bins per electrode (as bin_time in playground.ipynb)
RIDGE_ALPHA = 10                # fixed in advance (as in the notebook's permutation test)
N_PAIRINGS = 5                  # random pseudo-trial pairings, averaged
N_PERM = 1000
MAX_MISSING = 0.5               # drop pseudo-trials with more missing features than this
N_CTRL_PCS = 10                 # sound-feature PCs regressed out of word2vec for semantic_resid
SEM_PCS = 50                    # word2vec dimensions kept for the *_pc targets (fixed in advance)
PCA_VOCAB = 50000               # PCA basis fitted on word2vec's most frequent words, not the stimulus set
TARGETS = ["semantic", "phoneme", "semantic_resid", f"semantic_pc{SEM_PCS}", f"semantic_resid_pc{SEM_PCS}"]
SEED = 42
REQUIRE_BOTH_LEXICAL = True     # only patients with PN + Lexical Delay + Lexical NoDelay

# ---------------------------------------------------------------- resources
import gensim.downloader as api  # noqa: E402
import cmudict  # noqa: E402
from scipy.io import wavfile  # noqa: E402
from scipy.signal import spectrogram  # noqa: E402

w2v = api.load("word2vec-google-news-300")
pronouncing_dict = cmudict.dict()
place_dict = {
    'bilabial': ['P', 'B', 'M'], 'labiodental': ['F', 'V'], 'dental': ['TH', 'DH'],
    'alveolar': ['T', 'D', 'S', 'Z', 'N', 'L'], 'postalveolar': ['SH', 'ZH', 'CH', 'JH', 'R'],
    'palatal': ['Y'], 'velar': ['K', 'G', 'NG'], 'glottal': ['HH'], 'labial_velar': ['W'],
}
audio_paths = {f.stem.lower(): f for f in sorted((Path(DELAY_root) / "BIDS" / "stimuli").rglob("*.wav"))}


# ---------------------------------------------------------------- word features
def get_phonemes(word):
    return [p.rstrip('012') for p in pronouncing_dict[word.lower()][0]]


def get_spectrogram(sr, audio):
    audio = audio.astype(float)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    audio = audio / np.max(np.abs(audio))
    audio = np.pad(audio, (0, max(0, sr - len(audio))))[:sr]
    f, _, S = spectrogram(audio, fs=sr, window='hann', nperseg=1102, noverlap=661)
    return 10 * np.log10(S[f <= 8000] + 1e-12)


def _pcs(F, k):
    F = (F - F.mean(0)) / np.where(F.std(0) > 0, F.std(0), 1)
    U, S, _ = np.linalg.svd(F, full_matrices=False)
    return U[:, :k] * S[:k]


_VOCAB_PCA = None


def vocab_pca():
    """(mean (300,), basis (300, SEM_PCS), variance fraction) of word2vec over its PCA_VOCAB most frequent words."""
    global _VOCAB_PCA
    if _VOCAB_PCA is None:
        V = np.asarray(w2v.vectors[:PCA_VOCAB], dtype=float)      # gensim keeps vectors in frequency order
        mean = V.mean(0)
        _, S, Vt = np.linalg.svd(V - mean, full_matrices=False)
        _VOCAB_PCA = (mean, Vt[:SEM_PCS].T, (S[:SEM_PCS] ** 2).sum() / (S ** 2).sum())
    return _VOCAB_PCA


def build_targets(words):
    """Dict target -> (E, C): E (n_words, dim) in `words` order; C = sound-control design matrix
    (n_words, 1 + N_CTRL_PCS) if the sound-predictable part of E is to be removed WITHIN each fold, else None."""
    sem = np.stack([w2v[w] for w in words]).astype(float)
    inv = sorted({p for w in words for p in get_phonemes(w)})
    phon = np.array([[get_phonemes(w).count(p) for p in inv] for w in words], dtype=float)
    place = np.array([[sum(p in g for p in get_phonemes(w)) for g in place_dict.values()] for w in words], dtype=float)

    ctrl = [phon, place]
    if all(w in audio_paths for w in words):
        spec = np.stack([get_spectrogram(*wavfile.read(audio_paths[w])).ravel() for w in words])
        ctrl.append(_pcs(spec, N_CTRL_PCS))
        print("  sound controls: phoneme bag + place + spectrogram PCs")
    else:
        print(f"  sound controls: phoneme bag + place (no audio for {[w for w in words if w not in audio_paths][:5]}...)")
    # sound PCs are computed from sound features of all words (no word2vec information involved);
    # the regression of word2vec on them is refitted on the training words of every fold.
    C = np.column_stack([np.ones(len(words)), _pcs(np.column_stack(ctrl), N_CTRL_PCS)])
    beta, *_ = np.linalg.lstsq(C, sem, rcond=None)
    resid = sem - C @ beta
    r2 = 1 - (resid ** 2).sum() / ((sem - sem.mean(0)) ** 2).sum()
    print(f"  word2vec variance explained by {N_CTRL_PCS} sound PCs (all words, descriptive): {r2:.3f} "
          f"(chance level for {N_CTRL_PCS} random predictors ~ {N_CTRL_PCS / (len(words) - 1):.3f})")
    # Low-dimensional semantics, as in most embedding studies: project word2vec onto the top SEM_PCS principal
    # components of a large vocabulary (fixed basis, independent of the stimulus set and of every shuffle,
    # so the permutation test stays valid). Ridge is linear and treats every output dimension alike, so this
    # leaves the fitted decoder unchanged and only changes the space 2v2 is scored in.
    mean, basis, frac = vocab_pca()
    sem_pc = (sem - mean) @ basis
    print(f"  word2vec reduced to {SEM_PCS} dims (PCA on {PCA_VOCAB} most frequent words, "
          f"{frac:.3f} of vocabulary variance)")
    return {"semantic": (sem, None), "phoneme": (phon, None), "semantic_resid": (sem, C),
            f"semantic_pc{SEM_PCS}": (sem_pc, None), f"semantic_resid_pc{SEM_PCS}": (sem_pc, C)}


def fold_residualizer(C, train_words):
    """R (W, W) such that R @ E removes from E the part predicted by C, with the regression fitted on
    the training words only and then applied to all words (incl. the held-out pair)."""
    Q = np.zeros((C.shape[1], len(C)))
    Q[:, train_words] = np.linalg.pinv(C[train_words])
    return np.eye(len(C)) - C @ Q


# ---------------------------------------------------------------- loading
def roi_channels(roi):
    """PN electrode group -> {patient: [channel names]}."""
    labels = np.load(os.path.join(PN_GROUP, "zscore_labels.npz"), allow_pickle=True)
    chan_labels = labels[labels.files[2]]
    with open(os.path.join(PN_GROUP, f"sig_indices_{USE_SUFF}.json")) as f:
        idx = json.load(f)[roi]
    out = defaultdict(list)
    for c in chan_labels[list(idx)]:
        sub, name = str(c).split("-", 1)
        out[sub].append(name)
    return out


def bin_time(X, n_bins):
    chunks = np.array_split(np.arange(X.shape[-1]), n_bins)
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)        # all-NaN chunks stay NaN
        return np.stack([np.nanmean(X[:, :, c], axis=-1) for c in chunks], axis=-1)


def h5_exists(root, sub):
    return os.path.exists(os.path.join(root, "BIDS", "derivatives", "stats", sub, f"{sub}_gamma_perm.h5"))


def load_patients(subs):
    """Lexical trials for each patient: {sub: (binned X (trials, ch, bins), words, ch_names)}."""
    out = {}
    for sub in subs:
        d, n = h5_exists(DELAY_root, sub), h5_exists(NODELAY_root, sub)
        if not (d or n):
            continue
        if REQUIRE_BOTH_LEXICAL and not (d and n):
            print(f"\n--- {sub}: skipped (Lexical {'Delay' if d else 'NoDelay'} only)")
            continue
        mode = "both" if (d and n) else ("delay" if d else "nodelay")
        print(f"\n--- {sub} (Lexical {mode})")
        try:
            X, _, words, ch, _ = load_data(mode, sub, DELAY_root, NODELAY_root, LEX_COND, LEX_COND,
                                           "zscore", w2v, DATA_WINDOW, DATA_WINDOW, use_sig=False)
        except Exception as e:
            print(f"  load failed: {e!r}")
            continue
        out[sub] = (bin_time(np.asarray(X, dtype=np.float32), N_BINS), np.char.lower(words.astype(str)),
                    np.asarray(ch))
    return out


# ---------------------------------------------------------------- pseudo-population
def roi_blocks(patients, chans_by_sub):
    """Per patient: their ROI electrodes' binned data + trial words."""
    blocks = []
    for sub, (B, words, ch) in patients.items():
        names = [c for c in chans_by_sub.get(sub, []) if c in set(ch)]
        if names:
            idx = np.array([np.where(ch == c)[0][0] for c in names])
            blocks.append((sub, B[:, idx, :].reshape(len(B), -1), words))
    return blocks


def usable_words(blocks, vocab):
    """Words with at least one trial from patients holding >= (1 - MAX_MISSING) of the features."""
    n_feat = sum(b.shape[1] for _, b, _ in blocks)
    cover = Counter()
    for _, b, words in blocks:
        for w in set(words):
            cover[w] += b.shape[1]
    return sorted(w for w in vocab if cover[w] / n_feat >= 1 - MAX_MISSING)


def pseudo_trials(blocks, words, rng):
    rows, row_words = [], []
    widths = [b.shape[1] for _, b, _ in blocks]
    for w in words:
        trial_lists = []
        for _, b, tw in blocks:
            tr = np.where(tw == w)[0]
            trial_lists.append(rng.permutation(tr))
        for k in range(max(len(t) for t in trial_lists)):
            parts = [b[t[k]] if k < len(t) else np.full(wd, np.nan, dtype=np.float32)
                     for (_, b, _), t, wd in zip(blocks, trial_lists, widths)]
            row = np.concatenate(parts)
            # always keep a word's first pseudo-trial (usable_words already required enough patient
            # coverage), so every word can be held out; extra repeats must pass the missing-data cutoff
            if k == 0 or np.isnan(row).mean() <= MAX_MISSING:
                rows.append(row)
                row_words.append(w)
    return np.stack(rows), np.array(row_words)


# ---------------------------------------------------------------- decoding
def pair_operator(X, word_idx, wi, wj, n_words, alpha):
    """M (2, n_words) with  ridge prediction averaged over held-out word i / j  =  M @ E
    for ANY target matrix E (n_words, dim) mapped onto training trials by word.
    Matches impute(mean) -> StandardScaler -> Ridge(alpha, fit_intercept=True) fitted on training trials."""
    test = (word_idx == wi) | (word_idx == wj)
    Xtr, Xte = X[~test], X[test]
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)       # all-NaN features -> filled with 0 below
        mu = np.nanmean(Xtr, axis=0)
    mu = np.where(np.isfinite(mu), mu, 0.0)
    Xtr = np.where(np.isnan(Xtr), mu, Xtr)
    Xte = np.where(np.isnan(Xte), mu, Xte)
    sd = Xtr.std(axis=0)
    sd = np.where(sd > 0, sd, 1.0)
    Ztr, Zte = (Xtr - mu) / sd, (Xte - mu) / sd
    A = np.linalg.solve(Ztr @ Ztr.T + alpha * np.eye(len(Ztr)), np.eye(len(Ztr)))
    H = Zte @ Ztr.T @ A                                                   # (n_test_trials, n_train)
    te_words = word_idx[test]
    H2 = np.stack([H[te_words == wi].mean(0), H[te_words == wj].mean(0)])  # (2, n_train)
    onehot = np.zeros((len(Ztr), n_words))
    onehot[np.arange(len(Ztr)), word_idx[~test]] = 1
    Hw = H2 @ onehot                                                     # (2, n_words)
    c = onehot.mean(0)                                                   # training-trial share per word
    return Hw + (1 - Hw.sum(1, keepdims=True)) * c[None, :]


def two_vs_two_all(X, word_idx, n_words, targets, perms, alpha):
    """2v2 over all word pairs, for the observed mapping (perms[0] = identity) and every shuffle.
    targets: {name: (E, C)}; if C is not None, the C-predictable part of the (shuffled) targets is
    removed within each fold (fit on training words), before training and scoring.
    Returns {target: (n_perm + 1,) mean 2v2}."""
    K = len(perms)
    flat = {}
    for name, (E, C) in targets.items():
        Ep = E[perms]                                                     # (K, W, D)
        flat[name] = (Ep, np.ascontiguousarray(Ep.transpose(1, 0, 2).reshape(n_words, -1)), C)
    scores = {name: np.zeros(K) for name in targets}
    n_pairs = 0
    for wi in range(n_words):
        for wj in range(wi + 1, n_words):
            M = pair_operator(X, word_idx, wi, wj, n_words, alpha)
            for name, (Ep, Ef, C) in flat.items():
                if C is None:
                    P = (M @ Ef).reshape(2, K, -1)                        # predictions per shuffle
                    ti, tj = Ep[:, wi], Ep[:, wj]
                else:
                    train_w = np.setdiff1d(np.arange(n_words), [wi, wj])
                    R = fold_residualizer(C, train_w)                    # residualise every shuffle the same way
                    P = ((M @ R) @ Ef).reshape(2, K, -1)
                    T = (R[[wi, wj]] @ Ef).reshape(2, K, -1)
                    ti, tj = T[0], T[1]
                pi, pj = P[0], P[1]
                npi, npj = np.linalg.norm(pi, axis=1), np.linalg.norm(pj, axis=1)
                nti, ntj = np.linalg.norm(ti, axis=1), np.linalg.norm(tj, axis=1)
                with np.errstate(invalid="ignore", divide="ignore"):
                    match = (pi * ti).sum(1) / (npi * nti) + (pj * tj).sum(1) / (npj * ntj)
                    swap = (pi * tj).sum(1) / (npi * ntj) + (pj * ti).sum(1) / (npj * nti)
                s = np.where(np.isclose(match, swap) | ~np.isfinite(match - swap), 0.5, (match > swap).astype(float))
                scores[name] += s
            n_pairs += 1
    return {name: v / n_pairs for name, v in scores.items()}


def fdr_bh(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    ranked = p[order] * len(p) / (np.arange(len(p)) + 1)
    q = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty_like(q)
    out[order] = np.minimum(q, 1)
    return out


# ---------------------------------------------------------------- plot
def plot_results(df, path):
    fig, axes = plt.subplots(1, len(TARGETS), figsize=(4.5 * len(TARGETS), 4), sharey=True)
    for ax, tgt in zip(np.atleast_1d(axes), TARGETS):
        g = df[df["target"] == tgt]
        x = np.arange(len(g))
        ax.bar(x, g["score_2v2"], color="C0", alpha=0.8, label="observed")
        ax.scatter(x, g["null_95"], color="k", marker="_", s=300, label="null 95th pct", zorder=3)
        for xi, (s, q) in enumerate(zip(g["score_2v2"], g["p_fdr"])):
            if q < 0.05:
                ax.text(xi, s + 0.005, "*", ha="center", fontsize=14)
        ax.axhline(0.5, color="gray", ls="--", lw=1)
        ax.set_xticks(x, [f"{r}\n(n_e={n})" for r, n in zip(g["roi"], g["n_electrodes"])], rotation=45, ha="right", fontsize=8)
        ax.set_title(tgt)
    np.atleast_1d(axes)[0].set_ylabel("2v2 accuracy (Lexical, held-out word pairs)")
    np.atleast_1d(axes)[0].legend(fontsize=8)
    lo = min(0.45, df["score_2v2"].min() - 0.02)
    np.atleast_1d(axes)[0].set_ylim(lo, max(df["score_2v2"].max(), df["null_95"].max()) + 0.04)
    fig.suptitle("Lexical decoding from PN-defined electrode groups (* FDR < 0.05)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- main
def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    rng = np.random.default_rng(SEED)
    chans = {roi: roi_channels(roi) for roi in ROIS}
    subs = sorted(set().union(*[set(c) for c in chans.values()]))
    patients = load_patients(subs)
    print(f"\n{len(patients)} patients with PN group electrodes and Lexical data: {sorted(patients)}")

    vocab = sorted(set().union(*[set(w) for _, w, _ in patients.values()]))
    vocab = [w for w in vocab if w in w2v and w.lower() in pronouncing_dict]

    rows, saved = [], {}
    for roi in ROIS:
        print(f"\n=== {roi} ===")
        blocks = roi_blocks(patients, chans[roi])
        if not blocks:
            print("  no electrodes in Lexical patients, skipping")
            continue
        n_elec = sum(b.shape[1] for _, b, _ in blocks) // N_BINS
        words = usable_words(blocks, vocab)
        print(f"  {len(blocks)} patients, {n_elec} electrodes, {len(words)} words with enough coverage")
        if len(words) < 10:
            print("  too few words, skipping")
            continue
        targets = build_targets(words)
        targets = {t: targets[t] for t in TARGETS}
        perms = np.vstack([np.arange(len(words))] + [rng.permutation(len(words)) for _ in range(N_PERM)])

        acc = {t: np.zeros(N_PERM + 1) for t in TARGETS}
        n_trials = []
        for k in range(N_PAIRINGS):
            X, row_words = pseudo_trials(blocks, words, rng)
            word_idx = np.searchsorted(words, row_words)
            n_trials.append(len(X))
            res = two_vs_two_all(X.astype(float), word_idx, len(words), targets, perms, RIDGE_ALPHA)
            for t in TARGETS:
                acc[t] += res[t] / N_PAIRINGS
            print(f"  pairing {k + 1}/{N_PAIRINGS}: {len(X)} pseudo-trials, "
                  + ", ".join(f"{t} {res[t][0]:.3f}" for t in TARGETS))

        for t in TARGETS:
            obs, null = acc[t][0], acc[t][1:]
            p = (1 + np.sum(null >= obs)) / (1 + N_PERM)
            rows.append(dict(roi=roi, target=t, n_patients=len(blocks), n_electrodes=n_elec,
                             n_words=len(words), n_pseudotrials=int(np.mean(n_trials)),
                             score_2v2=obs, null_mean=null.mean(), null_95=np.percentile(null, 95), p_perm=p))
            saved[f"{roi}|{t}"] = acc[t]
            print(f"  {t:15s} 2v2 = {obs:.3f}  (null mean {null.mean():.3f}, 95th {np.percentile(null, 95):.3f})  p = {p:.4f}")

    if not rows:
        print("Nothing analysed.")
        return
    df = pd.DataFrame(rows)
    df["p_fdr"] = fdr_bh(df["p_perm"])
    df.to_csv(os.path.join(OUT_DIR, "lexsem_pn_rois.csv"), index=False)
    np.savez(os.path.join(OUT_DIR, "lexsem_pn_rois_nulls.npz"), **saved)
    plot_results(df, os.path.join(OUT_DIR, "lexsem_pn_rois.png"))

    pd.set_option("display.width", 200)
    print("\n================ RESULTS ================")
    print(df.round(4).to_string(index=False))
    print(f"\nSaved to {OUT_DIR}")


if __name__ == "__main__":
    main()
