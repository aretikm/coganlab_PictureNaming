import os
import numpy as np
from joblib import Parallel, delayed
from tqdm import tqdm
import scipy.stats as stats
from decode_utils import load_roi_data

import os
from sys import platform
import sys
if platform == 'linux':
    directory ='/hpc/home/akm87/scripts/coganlab_PictureNaming'
    root = '/hpc/home/akm87/workspace/BIDS-1.3_PictureNaming/BIDS'
elif platform == 'darwin':
    directory = '/Users/areti/Documents/Duke/CoganLab/coganlab_PictureNaming'
else:
    directory ='C:\\Users\\akm87\\Documents\\github\\coganlab_PictureNaming'
    root = 'C:\\Users\\akm87\\Box\\CoganLab\\BIDS-1.3_PictureNaming\\BIDS'

utils = os.path.join(directory, 'Preprocessing', 'utils')
analysis = os.path.join(directory, 'Decoding')

sys.path.append(utils)
sys.path.append(analysis)


TIME_WIN = (-3,3)

# ============================================================
# BOOTSTRAP FUNCTION
# ============================================================
def cnd_avg(data, labels):
    """Averages data trials along first axis by condition type present in
    labels.

    Args:
        data (ndarray): Data matrix with shape (n_trials, ...). The first
            dimension must be the trial dimension. Number and shape of other
            dimensions is arbitrary.
        labels (ndarray): Label array with shape (n_trials,).

    Returns:
        ndarray: Data matrix averaged within conditions with shape
        (n_conditions, ...).
    """
    data_shape = data.shape
    class_shape = (len(np.unique(labels)),) + data_shape[1:]
    data_by_class = np.zeros(class_shape)
    for i, seq in enumerate(np.unique(labels)):
        data_by_class[i] = np.nanmean(data[labels == seq], axis=0)
    return data_by_class


def calc_rdm_corr(data, labels):
    """Calculate representational dissimilarity matrix using 1-corr method.

    Args:
        data (array-like): Data array of shape (n_trials, n_time, n_features)
        labels (array-like): Conddition abels array of shape (n_trials,)

    Returns:
        rdm (array-like): Representational dissimilarity matrix of shape (n_cnds, n_cnds)
        unique_labels (array-like): Unique condition labels of shape (n_cnds,).
            Useful for subselecting shared conditions if conditions are not
            homogeneous across participants.
    """
    n_trials, n_time, n_features = data.shape
    labels = labels.astype(str)

    # reshape data to 2D (n_trials, n_time*n_features)
    data_2d = data.reshape(n_trials, n_time*n_features)
    data_ca = cnd_avg(data_2d, labels)

    unique_labels = np.unique(labels)
    n_cnds = len(unique_labels)

    rdm = np.zeros((n_cnds, n_cnds))
    for i in range(n_cnds):
        for j in range(n_cnds):
            r, _ = stats.pearsonr(data_ca[i,:], data_ca[j,:])
            rdm[i,j] = 1 - r
    return rdm, unique_labels


def bootstrap_rdm(X, y, n_iter=100, sample_frac=0.8, seed=None):

    rng = np.random.default_rng(seed)

    unique_labels = np.unique(y)

    rdms = []
    labels_out = None

    for _ in range(n_iter):

        sampled_idx = []

        # stratified bootstrap
        for lab in unique_labels:

            idx = np.where(y == lab)[0]

            n_sample = max(2, int(len(idx) * sample_frac))

            sampled_idx.append(
                rng.choice(idx, size=n_sample, replace=True)
            )

        sampled_idx = np.concatenate(sampled_idx)

        X_sub = X[sampled_idx]
        y_sub = y[sampled_idx]

        rdm, labels = calc_rdm_corr(X_sub, y_sub)

        rdms.append(rdm)
        labels_out = labels

    return np.stack(rdms), labels_out


def slice_time(X, times, tmin, tmax):
    """
    X: (trials, channels, time)
    times: (time,)
    """

    mask = (times >= tmin) & (times < tmax)
    return X[:, :, mask]


def process_roi_epoch(roi, epoch, title, root, time_windows, n_boot=100):

    # LOAD ONCE -2 to 2 seconds
    X, y = load_roi_data(root, roi, epoch, tmin=TIME_WIN[0], tmax=TIME_WIN[1], use_suff='nowm')
    times = np.linspace(TIME_WIN[0], TIME_WIN[1], X.shape[-1])

    out = {}
    print(f"Processing {roi} in {epoch} with data shape {X.shape}")

    for tmin, tmax in time_windows:
        # print(f"Processing {roi} {epoch} {tmin}-{tmax} seconds")

        # slice time window 
        X_win = slice_time(X, times, tmin, tmax) 

        print(f"\t{tmin}-{tmax}s: {X_win.shape}")
        
        rdm_boot, labels = bootstrap_rdm(
            X_win, y,
            n_iter=n_boot,
            sample_frac=0.8
        )

        rdm_mean = np.mean(rdm_boot, axis=0)
        window_center = round((tmin + tmax) / 2, 2)

        out[(tmin, tmax)] = {
            "rdm": rdm_mean,
            "rdm_boot": rdm_boot,
            "labels": labels,
            "title": title,
            "center": window_center,
        }

    return roi, epoch, out


# ============================================================
# CONDITIONS
# ============================================================

conds = [
    # ('sound_sensory_AIT', 'stim_sound_LS', "Sensory Sound RDM"),
    # ('image_sensory_AIT', 'stim_image_LS', "Sensory Image RDM"),
    # ('text_sensory_AIT', 'stim_text_LS', "Sensory Text RDM"),
    # ('sensory_common_AIT', 'stim_sound_LS', "Sensory Common in Sound RDM"),
    # ('sensory_common_AIT', 'stim_image_LS', "Sensory Common in Image RDM"),
    # ('sensory_common_AIT', 'stim_text_LS', "Sensory Common in Text RDM"),

    # ('sound_sensory_AV', 'stim_sound_LS', "Sensory Sound RDM"),
    # ('visual_sensory_AV', 'stim_visual_LS', "Sensory Visual RDM"),
    # ('sensory_common_AV', 'stim_sound_LS', "Sensory Common in Sound RDM"),
    # ('sensory_common_AV', 'stim_visual_LS', "Sensory Common in Visual RDM"),

    # ('SM_common_AIT', 'stim_sound_LS', "SM Common in Sound RDM"),
    # ('SM_common_AIT', 'stim_image_LS', "SM Common in Image RDM"),
    # ('SM_common_AIT', 'stim_text_LS', "SM Common in Text RDM"),
    # ('sound_SM_AIT', 'stim_sound_LS', "SM Sound in Sound RDM"),
    # ('image_SM_AIT', 'stim_image_LS', "SM Image in Image RDM"),
    # ('text_SM_AIT', 'stim_text_LS', "SM Text in Text RDM"),

    # ('sound_SM_AV', 'stim_sound_LS', "SM Sound in Sound RDM"),
    # ('visual_SM_AV', 'stim_visual_LS', "SM Visual in Visual RDM"),
    # ('SM_common_AV', 'stim_sound_LS', "SM Common Sound RDM"),
    # ('SM_common_AV', 'stim_visual_LS', "SM Common in Visual RDM"),

    # ('motor_common_AIT', 'stim_sound_LS', "Motor Common in Sound RDM"),
    # ('motor_common_AIT', 'stim_image_LS', "Motor Common in Image RDM"),
    # ('motor_common_AIT', 'stim_text_LS', "Motor Common in Text RDM"),
    # ('sound_motor_AIT', 'stim_sound_LS', "Motor Sound in Sound RDM"),
    # ('image_motor_AIT', 'stim_image_LS', "Motor Image in Image RDM"),
    # ('text_motor_AIT', 'stim_text_LS', "Motor Text in Text RDM"),

    # ('sound_motor_AV', 'stim_sound_LS', "Motor Sound in Sound RDM"),
    # ('visual_motor_AV', 'stim_visual_LS', "Motor Visual in Visual RDM"),
    # ('motor_common_AV', 'stim_sound_LS', "Motor Common in Visual RDM"),
    # ('motor_common_AV', 'stim_visual_LS', "Motor Common in Visual RDM"),

    ('sound_sensory_AIT', 'resp_sound_LS', "Sensory Sound RDM"),
    # ('image_sensory_AIT', 'resp_image_LS', "Sensory Image RDM"),
    # ('text_sensory_AIT', 'resp_text_LS', "Sensory Text RDM"),
    # ('sensory_common_AIT', 'resp_sound_LS', "Sensory Common in Sound RDM"),
    # ('sensory_common_AIT', 'resp_image_LS', "Sensory Common in Image RDM"),
    # ('sensory_common_AIT', 'resp_text_LS', "Sensory Common in Text RDM"),

    # ('sound_sensory_AV', 'resp_sound_LS', "Sensory Sound RDM"),
    # ('visual_sensory_AV', 'resp_visual_LS', "Sensory Visual RDM"),
    # ('sensory_common_AV', 'resp_sound_LS', "Sensory Common in RDM"),
    # ('sensory_common_AV', 'resp_visual_LS', "Sensory Common in RDM"),

    # ('SM_common_AIT', 'resp_sound_LS', "SM Common in Sound RDM"),
    # ('SM_common_AIT', 'resp_image_LS', "SM Common in Image RDM"),
    # ('SM_common_AIT', 'resp_text_LS', "SM Common in Text RDM"),
    # ('sound_SM_AIT', 'resp_sound_LS', "SM Sound in Sound RDM"),
    # ('image_SM_AIT', 'resp_image_LS', "SM Image in Image RDM"),
    # ('text_SM_AIT', 'resp_text_LS', "SM Text in Text RDM"),

    # ('sound_SM_AV', 'resp_sound_LS', "SM Sound in Sound RDM"),
    # ('visual_SM_AV', 'resp_visual_LS', "SM Visual in Visual RDM"),
    # ('SM_common_AV', 'resp_sound_LS', "Sensory Sound RDM"),
    # ('SM_common_AV', 'resp_visual_LS', "SM Common in Visual RDM"),

    # ('motor_common_AIT', 'resp_sound_LS', "Motor Common in Sound RDM"),
    # ('motor_common_AIT', 'resp_image_LS', "Motor Common in Image RDM"),
    # ('motor_common_AIT', 'resp_text_LS', "Motor Common in Text RDM"),

    # ('sound_motor_AIT', 'resp_sound_LS', "Motor Sound in Sound RDM"),
    # ('image_motor_AIT', 'resp_image_LS', "Motor Image in Image RDM"),
    # ('text_motor_AIT', 'resp_text_LS', "Motor Text in Text RDM"),

    # ('sound_motor_AV', 'resp_sound_LS', "Motor Sound in Sound RDM"),
    # ('visual_motor_AV', 'resp_visual_LS', "Motor Visual in Visual RDM"),
    # ('motor_common_AV', 'resp_sound_LS', "Motor Common in Visual RDM"),
    # ('motor_common_AV', 'resp_visual_LS', "Motor Common in Visual RDM")
]


# ============================================================
# TIME WINDOWS
# ============================================================
window_size = 0.25
step_size = 0.01

# -2 to 2 seconds with step size of 0.1 seconds
# time_windows = [
#     (round(t, 2), round(t + window_size, 2))
#     for t in np.arange(-2, 2 - window_size + step_size, step_size)
# ]

# print(time_windows)
# print(f"\nTotal windows: {len(time_windows)}")

centers = np.arange(TIME_WIN[0], TIME_WIN[1]+0.01, 0.1)
time_windows = [
    (c - window_size/2, c + window_size/2)
    for c in centers
]
print(f"\nTotal windows: {len(time_windows)}")
print(time_windows)


if __name__ == "__main__":

    # results = Parallel(
    #     n_jobs=-1,
    #     backend="loky",
    #     verbose=0
    # )(
    #     delayed(process_roi_epoch)(
    #         roi,
    #         epoch,
    #         title,
    #         root,
    #         time_windows,
    #         100
    #     )
    #     for roi, epoch, title in tqdm(conds, desc="Combos")
    # )

    results = [process_roi_epoch(roi, epoch, title, root, time_windows, 100) for roi, epoch, title in tqdm(conds, desc="Combos")]

    rdm_dict = {}

    for roi, epoch, out in results:

        if roi not in rdm_dict:
            rdm_dict[roi] = {}

        rdm_dict[roi][epoch] = out

    save_path = os.path.join(root, 'derivatives', 'RSA')
    np.save(os.path.join(save_path, "rdm_dict_250ms.npy"), rdm_dict, allow_pickle=True)