
import os
from sys import platform
import sys
if platform == 'linux':
    directory ='/hpc/home/akm87/scripts/coganlab_PictureNaming'
elif platform == 'darwin':
    directory = '/Users/areti/Documents/Duke/CoganLab/coganlab_PictureNaming'
else:
    directory ='C:\\Users\\akm87\\Documents\\github\\coganlab_PictureNaming'

utils = os.path.join(directory, 'Preprocessing', 'utils')
analysis = os.path.join(directory, 'Analysis')
sys.path.append(utils)
sys.path.append(analysis)
import matplotlib.pyplot as plt
import numpy as np
import h5py
from cca_decode import get_times
from group import get_color
import pandas as pd
import glob
import seaborn as sns
from einops import rearrange
from ieeg.calc import stats
plt.rcParams.update({'font.size': 14})


fs = 100
root = 'C:\\Users\\akm87\\Box\\CoganLab\\BIDS-1.3_PictureNaming\\BIDS'

def time_perm_cluster_decoding(scores, perm_scores, p_thresh, perms, tails):
    '''
    '''
    import numpy as np
    from scipy.stats import permutation_test
    from ieeg.calc.stats import time_cluster, proportion, tail_compare
    pvals = np.zeros(scores.shape)
    n_perm = perm_scores.shape[0]

    if n_perm < perms:
        n_repeat = int(np.ceil(perms / n_perm))
        noise_level = 0.05     # small noise relative to your scores

        # Repeat the original perms
        perm_scores_bumped = np.tile(perm_scores, (n_repeat, 1))

        # # Add tiny Gaussian noise
        perm_scores_bumped = perm_scores_bumped + np.random.normal(
            loc=0.0, scale=noise_level, size=perm_scores_bumped.shape
        )

        # Trim to exactly n_perm_needed
        perm_scores_bumped = perm_scores_bumped[:perms, :]

    diff = perm_scores_bumped - scores[None, :]  # shape (n_perm, n_time)

    p_act = (np.sum(diff >= 0, axis=0) + 1) / (diff.shape[0] + 1)
    # Calculate the p value of the permutation distribution
    p_perm = proportion(diff, tail=tails, axis=0)

    # Create binary clusters using the p value threshold
    b_act = tail_compare(1. - p_act, 1. - p_thresh, tails)
    b_perm = tail_compare(p_perm, 1. - p_thresh, tails)
    mask = time_cluster(b_act, b_perm, 1 - p_thresh, tails)
    # print(f"Significant clusters: {np.where(mask)[0]}")
    return mask, p_act
    

# time_cluster(b_act, b_perm, 1 - p_cluster, tails)

def run_time_perm_sliding(fname):
    P_THRESH = 0.05
    N_PERM = 1000
    N_JOBS = -1
    with h5py.File(fname, "r+") as f:
        scores = np.squeeze(f["scores"][()]) # folds x windows
        scores = scores.mean(axis=0)
        perm_scores = np.squeeze(f["baseline"][()]) # folds x permutations x windows
        perm_scores = perm_scores.mean(axis=0) # average across permutations: folds x windows
        # perm_scores = rearrange(perm_scores, 'f p w -> (f p) w') # folds x perms x windows -> (folds * perms) windows WRONG
        # Run time permutation cluster test
        mask, p_vals = time_perm_cluster_decoding(scores, perm_scores, P_THRESH, N_PERM, 1, N_JOBS)
        # mask, p_vals = stats.time_perm_cluster(
        #     scores, perm_scores,
        #     p_thresh=P_THRESH, n_perm=N_PERM, n_jobs=N_JOBS
        # )
        if "p_values" in f:
            del f["p_values"]
        
        f.create_dataset("p_values", data=p_vals)

        if "mask" in f:
            del f["mask"]
        f.create_dataset("mask", data=mask)
        

def load_sliding_results(fname):
    run_time_perm_sliding(fname)

    with h5py.File(fname, "r") as f:
        # scores: (folds, windows)
        scores = np.squeeze(f["scores"][()])  

        # perm_scores: (folds, permutations, windows)
        perm_scores = np.squeeze(f["baseline"][()])  

        # keep fold-level baseline by averaging across permutations only
        perm_scores = perm_scores.mean(axis=1)  # (folds, windows)

        p_values = f["p_values"][()]
        mask = f["mask"][()]

        train_roi = f["train_roi"][()]
        test_rois = f["test_rois"][()]

        step_size = f.attrs.get("step_size", None)
        window_size = f.attrs.get("window_size", None)
        train_on = f.attrs.get("train_on", None)
        test_on = f.attrs.get("test_on", None)
        decode_type = f.attrs.get("decode_type", "sliding_window")

    # Build time array
    t = get_times("sliding_window")

    times = np.linspace(t[0], t[1], scores.shape[-1])
    print(f"get_times: {t}, Scores: {scores.shape}, times: {times.shape}, train: {train_roi}")


    basename = os.path.basename(fname)
    suffix = "JL" if "JL" in basename else "LS" if "LS" in basename else "unknown"
    epoch = basename.split(".")[0].split(")")[-1].split("-")[0]
    chans_use = "clean" if "clean" in basename else "wMusc"


    dfs = []
    for i, test_roi in enumerate(test_rois):
        # reshape into long dataframe with fold column
        n_folds = scores.shape[0]
        df = pd.DataFrame({
            "time": np.tile(times, n_folds),
            "fold": np.repeat(np.arange(n_folds), len(times)),
            "score": scores.reshape(-1),
            "baseline": perm_scores.reshape(-1),
            "p_values": np.tile(p_values, n_folds),
            "mask": np.tile(mask, n_folds),
            "train_roi": train_roi if isinstance(train_roi, str) else train_roi.decode(),
            "test_roi": test_roi if isinstance(test_roi, str) else test_roi.decode(),
            "fname": os.path.basename(fname),
            "epoch": epoch,
            "suffix": suffix,
            "chans_use": chans_use,
            "step_size": step_size,
            "window_size": window_size,
            "decode_type": decode_type,
        })
        dfs.append(df)

    return pd.concat(dfs, ignore_index=True)


# Loading all sliding window results
decoding_root = os.path.join(root, 'derivatives', 'decoding')
fnames = glob.glob(os.path.join(decoding_root, "net-*", "*-sliding_window-*.h5"))

load_sliding_results(os.path.join(decoding_root, 'net-stim_image_LS', '(CCA-SVM)-sliding_window-(stim)image2sound-LS-clean.h5'))
# sliding_df = pd.concat([load_sliding_results(f) for f in fnames], ignore_index=True)
