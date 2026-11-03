import numpy as np
import os
import logging
import json
from einops import rearrange
from ieeg.arrays.label import LabeledArray
import logging
import matplotlib.pyplot as plt
logger = logging.getLogger(__name__)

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

sys.path.append(utils)


#####################################################################################
#####################################################################################
##################################### DECODING ######################################
#####################################################################################
#####################################################################################

def load_roi_data(
    root, 
    roi, 
    epoch_name,
    tmin,
    tmax,
    use_dir=None,
    use_suff='v2_nowm',
    return_chans=False
):
    """Load and preprocess neural data from a specific brain region (ROI).
    
    Loads neural time series data from pickle files,
    then crops the temporal window to tmin to tmax seconds relative to epoch type (stimulus/response).
    
    Parameters
    ----------
    root : str or Path
        Root directory of BIDS dataset containing neural data
    roi : str
        Electrodes to use in decoding (e.g., 'stim_sound_LS', 'occipital')
        Must match a dictionar
    epoch_name : str
        Data type (e.g., 'stim_visual_LS', 'stim_sound_LS')
    tmin : float
        Start time of the temporal window in seconds
    tmax : float
        End time of the temporal window in seconds
    use_dir : str, optional
        Subdirectory of 'derivatives/stats' to use (default: 'group')
    use_suff : str
        Suffix for the significant indices file (default: v2_nowm)
        v2_nowm : better exclusivity in electrode groups, no WM electrodes
    return_chans : bool, optional
        If True, also return the list of channel names used in decoding (default: False)
        
    Returns
    -------
    X : ndarray, shape (n_epochs, n_channels, n_times)
        Neural time series data cropped to [tmin tmax] window
    y : ndarray, shape (n_epochs,)
        Class labels for each epoch
    chans : list of str, optional
        
    Raises
    ------
    ValueError
        If data is not epoched from -0.5 to 1s
    """
    import json
    from ieeg.arrays.label import LabeledArray

    if use_dir:
        group_type = use_dir
    else:
        group_type = 'group'
    
    if use_suff:
        fname = 'sig_indices_' + use_suff + '.json'
    else:
        fname = 'sig_indices.json'
    logging.info(f'Using stats directory: {group_type}')
    with open(os.path.join(root, 'derivatives', 'stats', group_type, fname), 'r') as f:
        sig_idx = json.load(f)
    z_path = os.path.join(root, 'derivatives', 'stats', group_type, 'zscore')
    data = LabeledArray.fromfile(z_path)

    logging.info(f"Data shape: {data.shape}")

    if data.shape[-1] == 150:
        t_start = -0.5         
        t_end = 1.5
        fs = 100
    elif data.shape[-1] == 301:
        t_start = -1
        t_end = 2
        fs = 100
    elif data.shape[-1] == 501:
        t_start = -2
        t_end = 3
        fs = 100
    elif data.shape[-1] == 401:
        t_start = -2
        t_end = 2
        fs = 100
    else:
        raise ValueError('Check shape of input data. Currently calculating timing from -0.5s to 1.5s data, -1s to 4s data, -2 to 2s, or -1s to 2s data only.')

    start_idx = int(fs * (tmin - t_start))  # Start at tmin seconds
    end_idx = int(fs * (tmax - t_start))    # End at tmax seconds
    data = data[... , start_idx:end_idx]


    # data = data[... , tmin:tmax]
    logging.info(f"Selecting data for {roi}")
    chans = [c for c in data.labels[2][list(sig_idx[roi])]] # find the electrodes to use
    data_split = {}
    for stim in data.labels[1]: # iterating through stimuli (apple, duck, umbrella, star) and adding sig chans data to a dict with keys that are stim
        stim_data = data[epoch_name,stim,chans,:,:]

        # shuffle the trial structure
        perm = np.random.permutation(stim_data.shape[1])
        shuffled_data = stim_data[:, perm, :]
        data_split[stim] = shuffled_data

    X_list = []
    y_list = []

    for stim, arr in data_split.items():
        data_np = arr.data  # shape: channels × trials × time
        logging.debug(f"{stim}: {data_np.shape}")
        n_trials = data_np.shape[1]
        
        # Add to the big array list
        X_list.append(data_np)  # will stack along trial axis
        y_list.extend([stim] * n_trials)

    # Stack along trial axis: shape becomes (channels, total_trials, time)
    X = np.concatenate(X_list, axis=1)  # shape: channels × total_trials × time
    X = rearrange(X, 'c o t -> o c t') # rearrange to trials x channels x time
    y = np.array(y_list)                # shape: total_trials
    logging.info(f"selected data shape: {X.shape}")

    # Drop bad channels
    X, keep_channels = drop_bad_channels(X, threshold=0.5)

    # Drop bad trials
    X, keep_trials = drop_bad_trials(X, threshold=0.5)
    y = y[keep_trials]

    logging.info(f"shape after cleaning: {X.shape}")

    if return_chans:
        return X, y, chans
    return X, y


def load_condition_data(
    root, 
    roi, 
    epoch_name,
    tmin,
    tmax,
    use_dir=None,
    use_suff=None
):

    if use_dir:
        group_type = use_dir
    else:
        group_type = 'group'

    if use_suff:
        fname = 'sig_indices_' + use_suff + '.json'
    else:
        fname = 'sig_indices.json'

    logging.info(f'Using stats directory: {group_type}')
    with open(os.path.join(root, 'derivatives', 'stats', group_type, fname), 'r') as f:
        sig_idx = json.load(f)
    z_path = os.path.join(root, 'derivatives', 'stats', group_type, 'zscore')
    data = LabeledArray.fromfile(z_path)
    logging.info(f"Data shape: {data.shape}")

    if data.shape[-1] == 150:
        t_start = -0.5         
        t_end = 1.5
        fs = 100
    elif data.shape[-1] == 301:
        t_start = -1
        t_end = 2
        fs = 100
    elif data.shape[-1] == 501:
        t_start = -1
        t_end = 4
        fs = 100
    elif data.shape[-1] == 401:
        t_start = -2
        t_end = 2
        fs = 100
    else:
        raise ValueError('Check shape of input data. Currently calculating timing from -0.5s to 1.5s data, -1s to 4s data, -2 to 2s, or -1s to 2s data only.')

    start_idx = int(fs * (tmin - t_start))  # Start at tmin seconds
    end_idx = int(fs * (tmax - t_start))    # End at tmax seconds
    data = data[... , start_idx:end_idx]

    chans = [c for c in data.labels[2][list(sig_idx[roi])]] # find the electrodes to use
    data_split = {'LS': [], 'JL': []}

    for ep in data.labels[0]:
        # print(ep)
        if 'visual' in ep:
            continue
        if (ep.endswith("LS") or ep.endswith("JL")) and (epoch_name in ep):
            for stim in data.labels[1]:
                stim_data = data[ep,stim,chans,:,:]

                # shuffle the trial structure
                perm = np.random.permutation(stim_data.shape[1])
                shuffled_data = stim_data[:, perm, :]
                old_shape = shuffled_data.shape
                shuffled_data = rearrange(shuffled_data, 'c o t -> o c t')
                # print(f"{old_shape} -> {shuffled_data.shape}")
                label = "LS" if ep.endswith("LS") else "JL"
                data_split[label].append(shuffled_data)
                # print("label = ", label, ",", len(data_split[label]))

    X_LS = np.concatenate(data_split['LS'], axis=0)
    X_JL = np.concatenate(data_split["JL"], axis=0)

    X = np.concatenate([X_LS, X_JL], axis=0)
    y = np.array(["LS"] * len(X_LS) + ["JL"] * len(X_JL))
    logging.info(f"X shape before cleaning: {X.shape}")

    X, keep_channels = drop_bad_channels(X, threshold=0.5)
    X, keep_trials = drop_bad_trials(X, threshold=0.5)
    y = y[keep_trials]
    logging.info(f"X shape after cleaning: {X.shape}")
    return X, y


def drop_bad_channels(X, threshold=0.5):
    '''
        X: np.array of shape (trials, channels, time)
        threshold: float, fraction of trials allowed to contain NaN

        Returns: 
            X_clean: cleaned np.array of shape (trials, channels, time)
            keep_mask: boolean mask of kept channels
    '''
    if X.size==0:
        return X, np.ones(X.shape[1], dtype=bool)
    
    n_trials = X.shape[0]
    bad_trial_mask = np.isnan(X).any(axis=2) # (should output trials x channels)

    frac_bad_trials = bad_trial_mask.sum(axis=0) / n_trials
    keep_mask = frac_bad_trials <= threshold
    n_dropped = np.sum(~keep_mask)
    logging.info(f"Dropped {n_dropped} channels")
    
    X_clean = X[:, keep_mask, :]
    return X_clean, keep_mask


def drop_bad_trials(X, threshold=0.5):
    """
    X: np.array of shape (trials, channels, time)
    threshold: float, fraction of channels allowed to contain NaN
    
    Returns:
        X_clean: cleaned np.array of shape (trials, channels, time)
        keep_mask: boolean mask of kept trials
    """
    if X.size == 0:
        print("Dropped 0 trials")
        return X, np.ones(X.shape[0], dtype=bool)

    n_channels = X.shape[1]

    # True if any NaN in that channel for that trial
    bad_channel_mask = np.isnan(X).any(axis=2)   # (trials, channels)

    # Fraction of bad channels per trial
    frac_bad_channels = bad_channel_mask.sum(axis=1) / n_channels

    keep_mask = frac_bad_channels <= threshold
    n_dropped = np.sum(~keep_mask)
    logging.info(f"Dropped {n_dropped} trials")

    X_clean = X[keep_mask, :, :]
    return X_clean, keep_mask


def balance_datasets(X1, y1, X2, y2):
    """
    Subselect trials from (X1, y1) to match class distribution of (X2, y2)

    Parameters
    ----------
    X1 : np.ndarray (n_trials1, n_chans, n_time)
    y1 : array-like (n_trials1,)
    X2 : np.ndarray (n_trials2, n_chans, n_time)
    y2 : array-like (n_trials2,)
    """

    o1, c1, t1 = X1.shape
    o2, c2, t2 = X2.shape

    if o1 == o2:
        return X1, y1, X2, y2
    
    if o1 > o2:
        X_large, y_large, X_small, y_small = X1, y1, X2, y2
    else:
        X_large, y_large, X_small, y_small = X2, y2, X1, y1

    uniq_classes, counts = np.unique(y_small, return_counts=True)
    targets = dict(zip(uniq_classes, counts))

    X_new = []
    y_new = []

    for cl in uniq_classes:
        idx_large = np.where(y_large == cl)[0]
        selected_idx = np.random.choice(idx_large, size=targets[cl], replace=False)

        X_new.append(X_large[selected_idx])
        y_new.append(y_large[selected_idx])

    X_new = np.concatenate(X_new, axis=0)
    y_new = np.concatenate(y_new, axis=0)

    if o1 > o2:
        return X_new, y_new, X_small, y_small
    else:
        return X_small, y_small, X_new, y_new


def sample_fold(
    X,
    y,
    train_idx,
    test_idx
):
    """Sample a fold of data for cross-validation."""
    from ieeg.calc.fast import mixup
    from ieeg.calc.oversample import mixup2

    X_, y_ = X.copy(), y.copy()
    X_train, X_test = X_[train_idx], X_[test_idx]
    y_train, y_test = y_[train_idx], y_[test_idx]
    
    # unique_classes = np.unique(y_train)
    # for cls in unique_classes:
    #     idx = (y_train == cls)
    #     # observer axis is the epoch axis
    #     x_cls = X_train[idx]
    #     mixup(x_cls, obs_axis=0, rng=42)
    #     X_train[idx] = x_cls
    
    mixup2(X_train, y_train,0)

    # Find NaNs
    # is_nan = np.isnan(X)
    # print(is_nan.any())

    # # Fill NaNs with random numbers (uniform between 0 and 1)
    # X[is_nan] = np.random.rand(np.sum(is_nan))

    is_nan_test = np.isnan(X_test)
    if is_nan_test.any():
        X_test[is_nan_test] = np.random.normal(0, 1, int(np.sum(is_nan_test)))
    
    return X_train, X_test, y_train, y_test


def stratified_half_split(X_train, y_train):
    """
    Splits training data in half for alignment/training, keeping class balance.
    """
    unique_classes = np.unique(y_train)
    align_idx = []
    train_idx = []

    for cls in unique_classes:
        cls_idx = np.where(y_train == cls)[0]
        n = len(cls_idx)
        half = n // 3
        # first half for alignment, second half for training
        align_idx.extend(cls_idx[:half])
        train_idx.extend(cls_idx[half:])

    # convert to np.array for indexing
    align_idx = np.array(align_idx)
    train_idx = np.array(train_idx)

    assert not (set(align_idx) & set(train_idx))
    
    X_align = X_train[align_idx]
    y_align = y_train[align_idx]
    X_train_new = X_train[train_idx]
    y_train_new = y_train[train_idx]

    return X_align, y_align, X_train_new, y_train_new


def get_epochs(option, use_suff):
    """Map decoding option to train/test epochs."""
    mapping = {
        "(stim)sound2sound": ("stim_sound", "stim_sound"),
        "(stim)sound2image": ("stim_sound", "stim_image"),
        "(stim)sound2text": ("stim_sound", "stim_text"),
        "(stim)image2sound": ("stim_image", "stim_sound"),
        "(stim)image2image": ("stim_image", "stim_image"),
        "(stim)image2text": ("stim_image", "stim_text"),
        "(stim)text2sound": ("stim_text", "stim_sound"),
        "(stim)text2image": ("stim_text", "stim_image"),
        "(stim)text2text": ("stim_text", "stim_text"),

        "(resp)sound2sound": ("resp_sound", "resp_sound"),
        "(resp)sound2image": ("resp_sound", "resp_image"),
        "(resp)sound2text": ("resp_sound", "resp_text"),
        "(resp)image2sound": ("resp_image", "resp_sound"),
        "(resp)image2image": ("resp_image", "resp_image"),
        "(resp)image2text": ("resp_image", "resp_text"),
        "(resp)text2sound": ("resp_text", "resp_sound"),
        "(resp)text2image": ("resp_text", "resp_image"),
        "(resp)text2text": ("resp_text", "resp_text"),
    }
    train_epoch, test_epoch = mapping[option]

    if use_suff:
        train_epoch += f"_{use_suff}"
        test_epoch += f"_{use_suff}"
    logger.info(f"Training on: {train_epoch}, Testing on: {test_epoch}")
    return train_epoch, test_epoch, use_suff


def get_times(decode_type, window):
    """Set time window parameters for decoding."""
    note = window
    if decode_type == "ST":
        match note:
            case 'early':
                tmin, tmax = 0, 0.5
            case 'late':
                tmin, tmax = 1, 2
            case 'within':
                tmin, tmax = 0, 1
            case 'cross':
                tmin, tmax = 0, 1
            case 'grid':
                tmin, tmax = 0, 1
            case 'pre_resp':
                tmin, tmax = -1, 0
            case 'resp':
                tmin, tmax = -0.5, 0.5
            case 'condition':
                tmin, tmax = 0, 1

    elif decode_type == "SW":
        match note:
            case 'within':
                tmin, tmax = -1, 2
            case 'pre_resp':
                tmin, tmax = -2, 1
            case 'resp':
                tmin, tmax = -1, 2
            case 'condition':
                tmin, tmax = -1, 2
            case 'cross':
                tmin, tmax = -1, 2

    else:
        raise ValueError(f"Unknown decode_type: {decode_type}")
    logger.info(f"Using time window: {tmin}-{tmax}s ({note})")
    return tmin, tmax, note


#####################################################################################
#####################################################################################
################################### SIG TESTING #####################################
#####################################################################################
#####################################################################################
def time_perm_cluster_sig(scores, perm_scores, p_thresh=0.05, perms=1000, tails=1):
    '''
    scores: (n_time, ) Decoding score at each time point for observed data
    perm_scores: (n_perm, n_time) Decoding scores at each time point for each permutation
    '''
    import numpy as np
    from scipy.stats import permutation_test
    from ieeg.calc.stats import time_cluster, proportion, tail_compare
    pvals = np.zeros(scores.shape)
    n_perm = perm_scores.shape[0]

    if n_perm < perms:
        idx = np.random.choice(n_perm, size=perms, replace=True) # bootstrap permutations
        perm_scores_bumped = perm_scores[idx]
    else:
        perm_scores_bumped = perm_scores[:perms]

    diff = perm_scores_bumped - scores[None, :]  # shape (n_perm, n_time) # differences relative to real scores

    p_act = (np.sum(diff >= 0, axis=0) + 1) / (diff.shape[0] + 1) # compute p-values
    # Calculate the p value of the permutation distribution
    p_perm = proportion(diff, tail=tails, axis=0) # permutation based p-values for clustering

    # Create binary clusters using the p value threshold
    b_act = tail_compare(1. - p_act, 1. - p_thresh, tails)
    b_perm = tail_compare(p_perm, 1. - p_thresh, tails)
    mask = time_cluster(b_act, b_perm, 1 - p_thresh, tails)
    # print(f"Significant clusters: {np.where(mask)[0]}")
    return mask, p_act


def gaussian_null_p(score, perm_scores, p_thresh=0.05):
    '''
    score: float, accuracy of decoder (single value)
    perm_scores: ndarray, (n_perms,) (accuracies of decoding with shuffled labels (length of iterations/permutations))

    Run decoding with permutations but it takes quite some time. With a small number of permutations, the p-value is
    pretty coarse. With fewer permutations, we get bad approximations of p-value; test is underpowered. For example,
    for 20 permutations, you can never get p < 0.05 even if real accuracy is 100%

    With the Gaussian fit method, we assume that the permutation accuracies come from a normal distribution. Then,
    we convert the real score to a z-score and compute the tail probability. 
    '''
    from scipy.stats import norm
    mu = np.mean(perm_scores)
    sigma = np.std(perm_scores, ddof=1) # why ddof=1

    # z-score of real accuracy under the null
    z = (score - mu) / sigma

    # one-sided p-value (real > null)
    p = 1 - norm.cdf(z)

    mask = p < p_thresh # significance mask

    return mask, p


#####################################################################################
#####################################################################################
##################################### PLOTTING ######################################
#####################################################################################
#####################################################################################

def plot_data(X, y, times, plot_by='token'):
    '''
    X: ndarray, shape (trials, channels, time)
    y: ndarray, shape (trials,)
    time: ndarray, shape (time,)
    plot_by: str, 'token' or 'label'
        'token': plot each unique token separately (mean across channels)
        'channel': plot by channels (mean across trials)
    '''
    import matplotlib.pyplot as plt
    plt.ion()
    p_axis = 1 if plot_by == 'token' else 0
    X_avg = np.nanmean(X, axis=p_axis) 
    plt.figure(figsize=(4, 2))

    tokens = np.unique(y)
    for token in tokens:
        idx = np.where(y == token)[0]
        trials_token = X_avg[idx, :]  # shape: (n_trials_token, n_times)
        mean_trace = trials_token.mean(axis=0)
        sem_trace = trials_token.std(axis=0) #/ np.sqrt(trials_token.shape[0])
        
        plt.plot(times, mean_trace, label=f'Token {token}')
        plt.fill_between(times, mean_trace - sem_trace, mean_trace + sem_trace, alpha=0.3)

    plt.xlabel('Time (s)')
    plt.title('HG data')


def plot_sw(preds, y_true, window_slices):
    import matplotlib.pyplot as plt
    plt.ion()
    accuracies = (preds == y_true).mean(axis=1)
    times = np.array([(s + e) / 2 for (s, e) in window_slices]) / 100 # sample centers
    plt.plot(times, accuracies)
    plt.xlabel("Time (samples)")   # or seconds with sfreq
    plt.ylabel("Accuracy")
    plt.title("")
    plt.axhline(.25, color='k', linestyle='--')  # chance level


def plot_cm(preds, y_true):
    from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
    import matplotlib.pyplot as plt
    plt.ion()
    pre = np.array(preds).flatten()
    yt = np.array(y_true).flatten()
    cm = confusion_matrix(yt, pre, labels=np.unique(yt), normalize='true')
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=np.unique(yt))
    disp.plot()


def plot_sw_acc_baseline(acc_iterations, base_iterations, window_slices):
    '''
    acc: accs_real (n_perms, n_time)
    base: decoder.accs_iterations_baseline (n_perms, n_time)
    window_slices: decoder.metadata['window_slices']
    '''
    import matplotlib.pyplot as plt
    plt.ion()
    time = np.array([(s + e) / 2 for (s, e) in window_slices]) / 100  # sample centers in ms

    # Compute mean and SEM
    acc_mean = np.mean(acc_iterations, axis=0)
    acc_sem = np.std(acc_iterations, axis=0, ddof=1) / np.sqrt(acc_iterations.shape[0])
    
    base_mean = np.mean(base_iterations, axis=0)
    base_sem = np.std(base_iterations, axis=0, ddof=1) / np.sqrt(base_iterations.shape[0])
    
    # Compute significant clusters using mean over iterations
    mask, p_val = time_perm_cluster_sig(acc_mean, base_iterations, 0.05, 1000, 1)
    print(mask)
    # Plot real data with SEM
    plt.plot(time, acc_mean, color='blue', label='Real')
    plt.fill_between(time, acc_mean - acc_sem, acc_mean + acc_sem, color='blue', alpha=0.3)
    
    # Plot baseline with SEM
    plt.plot(time, base_mean, color='gray', linestyle='--', linewidth=0.5, label='Baseline')
    plt.fill_between(time, base_mean - base_sem, base_mean + base_sem, color='gray', alpha=0.2)
    
    # Overlay significant clusters
    plt.fill_between(time, 0, 1, where=mask, color='red', alpha=0.3,
                     transform=plt.gca().get_xaxis_transform(), label='Significant cluster')
    
    plt.ylim(0.2, 1)
    plt.xlabel('Time (ms)')
    plt.ylabel('Accuracy')
    # plt.legend()


#####################################################################################
#####################################################################################
################################### CCA PLOTTING ####################################
#####################################################################################
#####################################################################################

def get_channel_names(root, roi):
    """
    Load channel names for a given ROI and datatype.

    Parameters
    ----------
    root : str
        Root directory containing your HDF5 files.
    train_roi : str
        Name of the ROI / training region.
    datatype : str
        Data type, e.g., 'stim_sound_LS', 'stim_image_JL', etc.

    Returns
    -------
    ch_names : list of str
        List of channel names in string format.
    """
    path = os.path.join(root, 'derivatives', 'stats', 'group')

    data = LabeledArray.fromfile(os.path.join(path, 'mask'))
    with open(os.path.join(path, 'sig_indices.json'), 'r') as f:
        sig_idx = json.load(f)
    roi_idx = sig_idx[roi]
    ch_names = data.labels[1][roi_idx]

    return ch_names, data


import mne
import numpy as np
from ieeg import PathLike, Signal
from mne.viz import Brain
from ieeg.viz import parula
from collections.abc import Iterable
import matplotlib 


def get_sub_AM(inst: Signal | mne.Info | str) -> str:
    if inst in {"107", "107B", "D107", "D107B"}:
        return "D107B"
    
    if inst in {"139", "139A", "D139", "D139A"}:
        return "D139A"

    # Remove leading 'D' zeros if present
    if inst.startswith("D"):
        return "D" + str(int(inst[1:]))
    
    return inst


def plot_on_average_AM(sigs: Signal | str | mne.Info | list[Signal | str],
                    subj_dir: PathLike = None, rm_wm: bool = False,
                    picks: list[int | str] = None, surface: str = 'pial',
                    hemi: str = 'split', color: matplotlib.colors = (1, 1, 1),
                    size: float = 0.35, fig: Brain = None,
                    label_every: int = None, background: str = 'white',
                    units: str = 'm', transparency: float = 0.6,
                    average: str = 'fsaverage', show: bool = True) -> Brain:
    """Plots the signal on the average brain

    Takes a signal instance or list of signal instances and plots them on the
    fsaverage brain.

    Parameters
    ----------
    sigs : Union[Signal, list[Signal]]
        The signal(s) to plot. If a list, all electrodes will be the same
        color. If a single signal, each electrode will be a different color.
    subj_dir : PathLike, optional
        The subjects directory, by default LAB_root / 'ECoG_Recon'
    rm_wm : bool, optional
        Whether to remove white matter electrodes, by default True
    picks : list[int | str], optional
        The channels to plot, by default None
    surface : str, optional
        The surface to plot on, by default 'pial'
    hemi : str, optional
        The hemisphere to plot, by default 'split'
    color : matplotlib.colors, optional
        The color to plot, by default (1, 1, 1). If None, each electrode group
        will be a different color.
    size : float, optional
        The size of the markers, by default 0.35
    fig : Brain, optional
        The figure to plot on, by default None
    label_every : int, optional
        How often to label the channels, by default None
    background: str, optional
        Background color
    units: str, optional
        Units of the electrodes
    transparency: float, optional
        Transparency of the brain
    average: str, optional
        The average brain to plot on, by default 'fsaverage'
    show: bool, optional
        Whether to show the figure, by default True

    Returns
    -------
    Brain
        The figure brain object
    """
    from ieeg.viz.mri import get_sub_dir, plot_subj, subject_to_info, pick_no_wm, gen_labels, _group_channels
    
    subj_dir = get_sub_dir(subj_dir)
    if fig is None:
        fig = Brain(average, subjects_dir=subj_dir, cortex='low_contrast',
                    alpha=transparency, background=background, surf=surface,
                    hemi=hemi, units=units, show=show)

    if isinstance(sigs, (Signal, mne.Info)):
        sigs = [sigs]
        color = None
    elif isinstance(sigs, str):
        sigs = {get_sub_AM(sigs): sigs}
    elif isinstance(sigs, Iterable):
        sigs = {get_sub_AM(v): v for v in sigs}
    # print(sigs)
    all_channel_name = []
    for subj, inst in sigs.items():
        if isinstance(inst, mne.Info):
            new = inst.copy()
        elif isinstance(inst, Signal):
            new = inst.info.copy()
        elif isinstance(inst, str):
            new = subject_to_info(subj)
            new['subject_info'] = dict(his_id=f"sub-{inst}")
        else:
            raise TypeError(type(inst))
        sigs[subj] = new
        for ch in new.ch_names:
            all_channel_name.append(f"{subj}-{ch}")

    if picks is None:
        picks = all_channel_name
    elif isinstance(picks[0], int):
        picks = [all_channel_name[p] for p in picks]
    elif isinstance(picks[0], str):
        if len(sigs) == 1 and not picks[0].startswith(list(sigs.keys())[0]):
            picks = [subj + '-' + p for p in picks]
        picks_in = [p in all_channel_name for p in picks]
        assert all(picks_in), (f"Channel not found: "
                               f"{picks[picks_in.index(False)]}")
    else:
        raise TypeError(f"picks must be list of str or int, not "
                        f"{type(picks[0])}")

    default_c = parula.mat_colors.copy()
    for subj, new in sigs.items():

        to_fsaverage = mne.read_talxfm(subj, subj_dir)
        if average == 'fsaverage':
            trans = mne.transforms.Transform(fro='head', to='mri',
                                             trans=to_fsaverage['trans'])
        else:
            from_average = mne.read_talxfm(average, subj_dir)
            to_average = np.dot(np.linalg.inv(from_average['trans']),
                                to_fsaverage['trans'])
            trans = mne.transforms.Transform(fro='head', to='mri',
                                             trans=to_average)

        pick_gen = (p.split('-') for p in picks)
        these_picks = [p[1] for p in pick_gen if p[0] == subj]

        if rm_wm:
            these_picks = pick_no_wm(these_picks, gen_labels(
                new, subj, subj_dir, picks=new.ch_names))

        if len(these_picks) == 0:
            continue

        # select colors
        if color is None and len(sigs) > 1:
            this_color = []
            p_int = [new.ch_names.index(p) for p in these_picks]
            groups = _group_channels(mne.pick_info(new, p_int))
            n_groups = len(set(groups.values()))
            while len(this_color) < n_groups:
                this_color += [default_c.pop(0)]
        elif np.isscalar(color) or color is None:
            this_color = color
        elif len(color) == len(picks):
            this_color = [color[picks.index(subj + '-' + p)]
                          for p in these_picks]
        else:
            this_color = color

        if not np.isscalar(size):
            size = list(size)
            this_size = [size.pop(0) for p in these_picks]
        else:
            this_size = [size] * len(these_picks)

        # plot the data
        plot_subj(new, subj_dir, these_picks, False, fig=fig,
                  trans=trans, color=this_color, size=this_size,
                  labels_every=label_every, hemi=hemi, background=background,
                  show=show)

    return fig


def get_ep(roi):
    from group import get_color
    if 'image' in roi:
        return 'image', get_color('image')
    elif 'sound' in roi:
        return 'sound', get_color('sound')
    elif 'text' in roi:
        return 'text', get_color('text')
    else:
        raise ValueError(f"Cannot determine epoch for ROI: {roi}")
    

def plot_brain_from_weights(weights_df, train_roi=None, test_roi=None,
                                component=1, scale=2.0, hemi='both', surface='pial'):
    """
    Plot CCA weights for Train and Test datasets on an average brain using a DataFrame.

    Adapted to work with weights_df that has columns: 
    'Channel', 'Component' (int), 'Weight', 'data' ('train'/'test'), 'roi'

    Parameters
    ----------
    weights_df : pd.DataFrame
        DataFrame containing electrode weights and metadata.
    train_roi : str
        ROI filter for Train dataset.
    test_roi : str
        ROI filter for Test dataset.
    component : int, default 1
        The CCA component to plot.
    scale : float, default 2.0
        Multiplicative factor to scale marker sizes.
    hemi : str, default 'both'
        Hemisphere to plot ('both', 'lh', or 'rh').
    surface : str, default 'pial'
        Cortical surface to plot ('pial', 'inflated', etc.).

    Returns
    -------
    fig : Brain
        MNE Brain object with Train and Test electrodes overlaid.
    """
    import re
    import seaborn as sns
    palette = sns.color_palette("tab10", 2)  # 2 colors: Train, Test
    _, train_color = get_ep(train_roi) if train_roi else ('', palette[0])
    _, test_color = get_ep(test_roi) if test_roi else ('', palette[1])

    dataset_colors = {"train": train_color, "test": test_color}
    fig = None

    for dataset, color in dataset_colors.items():
        df_subset = weights_df.query(f"data == '{dataset}' & Component == {component}")
        
        # Apply ROI filters
        if dataset == "train" and train_roi is not None:
            df_subset = df_subset.query(f"roi == '{train_roi}'")
        elif dataset == "test" and test_roi is not None:
            df_subset = df_subset.query(f"roi == '{test_roi}'")
        
        if df_subset.empty:
            continue
        
        # Group by subject prefix (everything before '-')
        for subj, df_subj in df_subset.groupby(df_subset['Channel'].str.split('-').str[0]):
            picks = df_subj['Channel'].str.split('-').str[1].tolist()  # drop subject prefix
            sizes = np.abs(df_subj.Weight.values) * scale
            subj = re.sub(r"^D0*", "D", subj)
            
            fig = plot_on_average_AM(
                sigs=subj,
                picks=picks,
                size=sizes,
                color=[color] * len(picks),
                hemi=hemi,
                surface=surface,
                fig=fig,
                show=True,
                transparency=0.35
            )

    return fig


def tile_brain_plots(base_dir, components=10, save_path=None):
    """
    Load brain plot PNGs from multiple components and tile them in a figure.

    Parameters
    ----------
    base_dir : str
        Base directory containing component subfolders (e.g., 'Component 1', 'Component 2', ...).
    components : int, default 10
        Number of components to include.
    save_path : str, optional
        If provided, save the tiled figure to this path.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The tiled figure object.
    """
    import matplotlib.image as mpimg
    fig, axes = plt.subplots(components, 3, figsize=(12, 4*components))  # 3 views: lh, rh, dorsal

    if components == 1:
        axes = axes[np.newaxis, :]
    
    for i in range(components):
        comp_dir = os.path.join(base_dir, f"component_{i+1}")
        # Load images (assuming you saved them as 'lh.png', 'rh.png', 'dorsal.png')
        views = ['lh', 'rh', 'dorsal']
        for j, view in enumerate(views):
            img_path = os.path.join(comp_dir, f"component_{i+1}_{view}.png")
            if os.path.exists(img_path):
                img = mpimg.imread(img_path)
                axes[i, j].imshow(img)
                axes[i, j].axis('off')
                if j == 1:
                    axes[i, j].set_title(f"component_{i+1}", fontsize=14)
            else:
                axes[i, j].text(0.5, 0.5, 'Missing', ha='center', va='center')
                axes[i, j].axis('off')

    plt.tight_layout()
    if save_path is not None:
        plt.savefig(save_path, dpi=200)
    plt.show()
    return fig


def plot_combo(
    df_long,
    base_dir,
    components=5,
    norm=False,
    views=('lh', 'rh', 'dorsal'),
    col_widths=(1, 1, 1.2, 2),
    save=True
):
    """
    Tile pre-rendered brain plots next to CCA component time traces.

    Parameters
    ----------
    df_long : pd.DataFrame
        Columns: ['Time', 'Amplitude', 'Component', 'data', 'train', 'test']
    base_dir : str
        Directory containing Component_* subfolders with brain PNGs
    components : int
        Number of components to plot
    norm : bool
        Whether to normalize y-axis across components
    views : tuple
        Brain views to show
    col_widths : tuple
        Width ratios for brain views + time trace
    """
    import seaborn as sns
    import matplotlib.image as mpimg
    n_views = len(views)

    fig, axes = plt.subplots(
        components,
        n_views + 1,
        figsize=(sum(col_widths) * 2.0, 3.2 * components),
        gridspec_kw={'width_ratios': col_widths}
    )

    if components == 1:
        axes = axes[np.newaxis, :]

    # Global y-limits if requested
    if norm:
        amp_min = df_long['Amplitude'].min()
        amp_max = df_long['Amplitude'].max()
    else:
        amp_min = amp_max = None

    for i in range(components):
        comp = i + 1
        comp_df = df_long[df_long['Component'] == comp]

        # =========================
        # Brain images
        # =========================
        for j, view in enumerate(views):
            ax = axes[i, j]
            ax.axis('off')

            comp_dir = os.path.join(base_dir, f"component_{comp}")
            img_path = os.path.join(
                comp_dir,
                f"component_{comp}_{view}.png"
            )

            if os.path.exists(img_path):
                img = mpimg.imread(img_path)
                # ax.imshow(img)
                # ax.imshow(img, aspect='equal')
                # ax.set_xlim(0, img.shape[1])
                # ax.set_ylim(img.shape[0], 0)
                
                h, w = img.shape[:2]

                ax.imshow(img)
                ax.set_xlim(0, w)
                ax.set_ylim(h, 0)   # invert y-axis to match image coords
                ax.set_aspect('equal')
                ax.set_box_aspect(h / w) 
                ax.set_anchor('W') 
                ax.axis('off')

                if j == len(views) // 2:
                    ax.set_title(f"component {comp}", fontsize=13)
            else:
                ax.text(0.5, 0.5, "Missing", ha='center', va='center')

        # =========================
        # Time traces
        # =========================
        train_ep, train_col = get_ep(df_long['train'].iloc[0])
        test_ep, test_col = get_ep(df_long['test'].iloc[0])
        palette = {
            f"Train: {train_ep}": train_col,
            f"Test: {test_ep}": test_col
        }

        hue_map = {
            'train': f"Train: {train_ep}",
            'test':  f"Test: {test_ep}"
        }

        comp_df = comp_df.copy()
        comp_df['epoch&roi'] = comp_df['data'].map(hue_map)
        ax_t = axes[i, -1]
        sns.lineplot(
            data=comp_df,
            x='Time',
            y='Amplitude',
            hue='epoch&roi',
            palette=palette,
            estimator='mean',
            errorbar='se',
            ax=ax_t
        )


        ax_t.axvline(0, color='gray', linestyle='--', linewidth=0.8)
        ax_t.set_xlabel("Time (s)")
        ax_t.set_ylabel("CCA amplitude")

        if norm:
            ax_t.set_ylim(amp_min, amp_max)

        if i > 0:
            ax_t.get_legend().remove()
        
        if i == 0:  # only do for the first row to keep one legend
            legend = ax_t.get_legend()
            for legline in legend.get_lines():
                legline.set_linewidth(5)  # or whatever thickness you like


    # =========================
    # Title
    # =========================
    train_roi = df_long['train'].iloc[0]
    test_roi  = df_long['test'].iloc[0]
    fig.suptitle(f"{get_ep(train_roi)[0].capitalize()} → {get_ep(test_roi)[0].capitalize()}", fontsize=16, y=1.01, fontweight='bold')

    # plt.tight_layout()
    plt.subplots_adjust(
        left=0.02,
        right=0.99,
        top=0.95,
        bottom=0.02,
        wspace=0.02,
        hspace=0.15
    )

    if save:
        note = 'norm' if norm is True else 'no_norm'
        plt.savefig(os.path.join(base_dir, f'brain_and_trace-{note}'), dpi=200)
    # plt.show()
    return fig


def plot_tokens(data, y, elecs_used, tmin, tmax, title='', ax=None, figsize=(10,5), alignment='Stimulus'):
    """Plot trial-averaged traces by token into a provided Axes or a new figure."""
    time = np.linspace(tmin, tmax, data.shape[-1])
    # If caller doesn't provide an Axes, create a new figure+axes
    created_fig = False
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
        created_fig = True
    else:
        fig = None
    # ensure we know the tokens in this call
    unique_y = np.unique(y)
    # overall mean across epochs and electrodes
    mean_trace = np.nanmean(data, axis=(0,1))
    sem_trace = np.nanstd(data, axis=(0,1)) / np.sqrt(data.shape[0] * data.shape[1])
    ax.plot(time, mean_trace, label=f'All {elecs_used} electrodes', color='k')
    ax.fill_between(time, mean_trace - sem_trace, mean_trace + sem_trace, alpha=0.3)
    ax.set_title(title)
    for token in unique_y:
        idx = (y == token)
        dat_avg = np.nanmean(data[idx], axis=0)  # epochs x timepoints x electrodes?
        # average across electrodes then compute mean/sem across epochs
        mean_trace_t = dat_avg.mean(axis=0)
        if dat_avg.shape[0] > 0:
            sem_trace_t = dat_avg.std(axis=0) / np.sqrt(dat_avg.shape[0])
        else:
            sem_trace_t = np.zeros_like(mean_trace_t)
        ax.plot(time, mean_trace_t, label=f'Token {token}', alpha=0.6)
        ax.fill_between(time, mean_trace_t - sem_trace_t, mean_trace_t + sem_trace_t, alpha=0.1)
    ax.set_xlabel(f'Time (s) Aligned to {alignment} Onset')
    ax.set_ylabel('HG (zscore)')
    ax.axhline(0, color='gray', linestyle='--', linewidth=0.5)
    ax.axvline(0, color='gray', linestyle='--', linewidth=0.5)
    ax.legend(fontsize=8)
    return fig, ax


#####################################################################################
#####################################################################################
################################ DECODING PLOTTING ##################################
#####################################################################################
#####################################################################################
# helpers
def get_group(roi):
    if roi == 'SM_common_AIT':
        return 'SM common'
    elif '_SM' in roi:
        return 'Unique SM'
    elif 'sensory' in roi:
        return 'Sensory'
    elif roi == 'motor_common_AIT':
        return 'Motor'
    elif '_motor' in roi:
        return 'Unique Motor'
    

def get_modality(epoch):
    if 'sound' in epoch:
        return 'sound'
    elif 'image' in epoch:
        return 'image'
    elif 'text' in epoch:
        return 'text'



# Loading 1 dataset in. Loads in ALL data
def load_decoder(filename):
    """
    Load a decoder HDF5 file into a dictionary.
    
    Returns:
        data: dict containing 'metadata' and all other saved attributes.
    """
    import h5py
    data = {}

    with h5py.File(filename, 'r') as f:
        # --- Load metadata ---
        if 'metadata' in f:
            meta_grp = f['metadata']
            metadata = {}
            # Load attrs
            for key, val in meta_grp.attrs.items():
                metadata[key] = val
            # Load datasets in metadata (arrays)
            for key in meta_grp.keys():
                metadata[key] = np.array(meta_grp[key])
            data['metadata'] = metadata

        # --- Load all other datasets ---
        for key in f.keys():
            if key == 'metadata':
                continue
            data[key] = np.array(f[key])

        # --- Load JSON-encoded attributes stored in root attrs ---
        for key, val in f.attrs.items():
            try:
                data[key] = json.loads(val)
            except Exception:
                data[key] = val

    return data


# Load all ST files into a dataframe
def load_hdf5_cross_ST(path):
    """
    Load accuracy, mask, and metadata from a decoder HDF5 file.
    Returns a dictionary suitable for a pandas row.
    """
    import h5py
    out = {
        "accuracy": None,
        "significant": None,
        "epoch": None,
        "train_ep": None,
        "test_ep": None,
        "train_ch": None,
        "test_ch": None
    }
    print()
    out['decode_type'] = os.path.basename(path).split('-')[0]
    out['epoch'] = os.path.basename(path).split('-')[1].split(')')[0][1:] # stim or resp
    temp = os.path.basename(path).split('-')[1].split(')')[1] # something like image2sound
    out['train_ep'] = temp.split('2')[0] # training epoch
    out['test_ep'] = temp.split('2')[1] # testing epoch

    out['train_ch'] = os.path.basename(path).split('-')[2].split(')')[1] # training channels
    out['test_ch'] = os.path.basename(path).split('-')[3] # testing channels
    out['window'] = os.path.basename(path).split('-')[-1].split('.')[0] # window used - whole, early late
    # print(f"Epoch: {epoch} | train_ep: {train_ep} | test_ep: {test_ep} | train_ch: {train_ch} | test_ch: {test_ch} | window: {window}")

    with h5py.File(path, "r") as f:
        # ---- 1. Load accuracy ----
        out["accuracy"] = float(f["accs_real"][()])
        out['accs_iterations'] = f["accs_iterations_real"][()]
        out['accs_iterations_baseline'] = f["accs_iterations_baseline"][()]

        # ---- 2. Load significance mask ----
        out["significant"] = f.attrs["mask"]
        # ---- 3. Load metadata ----
        if "metadata" in f:
            meta = {}
            for key, val in f["metadata"].attrs.items():
                meta[key] = val
            for key in f["metadata"].keys():
                try:
                    meta[key] = f["metadata"][key][()]
                except Exception:
                    pass
            # flatten into row
            for k, v in meta.items():
                if 'filename' in k:
                    continue
                out[f"{k}"] = v

    return out


def load_hdf5_cross_SW(path):
    """
    Load sliding window decoder HDF5 file.
    Returns a dict with arrays for accuracy and significance.
    """
    import h5py
    out = {
        "epoch": None,
        "train_ep": None,
        "test_ep": None,
        "train_ch": None,
        "test_ch": None,
        "accuracy": None,
        "significant": None,
    }
    
    fname = os.path.basename(path)
    out['decode_type'] = fname.split('-')[0]
    out['epoch'] = fname.split('-')[1].split(')')[0][1:]
    temp = fname.split('-')[1].split(')')[1]
    out['train_ep'] = temp.split('2')[0]
    out['test_ep'] = temp.split('2')[1]
    out['train_ch'] = fname.split('-')[2].split(')')[1]
    out['test_ch'] = fname.split('-')[3]
    out['note'] = fname.split('-')[-1].split('.')[0]  # e.g., slidingwindow

    with h5py.File(path, 'r') as f:
        out['accuracy'] = f['accs_real'][()]          # array shape: (time,)
        out['significant'] = f['mask'][()]         # array shape: (time,)
        out['accs_iterations'] = f["accs_iterations_real"][()]
        out['accs_iterations_baseline'] = f["accs_iterations_baseline"][()]
        if "metadata" in f:
            meta = {}
            for key, val in f["metadata"].attrs.items():
                meta[key] = val
            for key in f["metadata"].keys():
                try:
                    meta[key] = f["metadata"][key][()]
                except Exception:
                    pass
            # flatten into row
            for k, v in meta.items():
                if 'filename' in k:
                    continue
                out[f"{k}"] = v

    return out


def load_hdf5_within_SW(path):
    """
    Load sliding window decoder HDF5 file.
    Returns a dict with arrays for accuracy and significance.
    """
    import h5py
    out = {
        "epoch": None,
        "train_ep": None,
        "test_ep": None,
        "train_ch": None,
        "test_ch": None,
        "accuracy": None,
        "significant": None,
    }
    
    out['decode_type'] = os.path.basename(path).split('-')[0]
    out['epoch'] = os.path.basename(path).split('-')[1]
    out['ch'] = os.path.basename(path).split('-')[2].split(')')[1]
    out['note'] = os.path.basename(path).split('-')[-1].split('.')[0]

    with h5py.File(path, 'r') as f:
        out['accuracy'] = f['accs_real'][()]          # array shape: (time,)
        out['significant'] = f['mask'][()]         # array shape: (time,)
        out['accs_iterations'] = f["accs_iterations_real"][()]
        out['accs_iterations_baseline'] = f["accs_iterations_baseline"][()]
        if "metadata" in f:
            meta = {}
            for key, val in f["metadata"].attrs.items():
                meta[key] = val
            for key in f["metadata"].keys():
                try:
                    meta[key] = f["metadata"][key][()]
                except Exception:
                    pass
            # flatten into row
            for k, v in meta.items():
                if 'filename' in k:
                    continue
                out[f"{k}"] = v

    return out


def load_hdf5_within_ST(path):
    """
    Load accuracy, mask, and metadata from a decoder HDF5 file.
    Returns a dictionary suitable for a pandas row.
    """
    import h5py
    out = {
        "accuracy": None,
        "significant": None,
        "epoch": None,
        "train_ep": None,
        "test_ep": None,
        "train_ch": None,
        "test_ch": None
    }
    print()
    out['decode_type'] = os.path.basename(path).split('-')[0]
    out['epoch'] = os.path.basename(path).split('-')[1]
    out['ch'] = os.path.basename(path).split('-')[2].split(')')[1]
    out['window'] = os.path.basename(path).split('-')[-1].split('.')[0] # window used - whole, early late
    # print(f"Epoch: {epoch} | train_ep: {train_ep} | test_ep: {test_ep} | train_ch: {train_ch} | test_ch: {test_ch} | window: {window}")

    with h5py.File(path, "r") as f:
        # ---- 1. Load accuracy ----
        out["accuracy"] = float(f["accs_real"][()])
        out['accs_iterations'] = f["accs_iterations_real"][()]
        out['accs_iterations_baseline'] = f["accs_iterations_baseline"][()]

        # ---- 2. Load significance mask ----
        out["significant"] = f.attrs["mask"]
        # ---- 3. Load metadata ----
        if "metadata" in f:
            meta = {}
            for key, val in f["metadata"].attrs.items():
                meta[key] = val
            for key in f["metadata"].keys():
                try:
                    meta[key] = f["metadata"][key][()]
                except Exception:
                    pass
            # flatten into row
            for k, v in meta.items():
                if 'filename' in k:
                    continue
                out[f"{k}"] = v

    return out


def load_decoding_results(root, sub_d, decode_type, case):
    """
    Walk the ST folder and return a pandas DataFrame.
    """

    if case == 'within':
        if decode_type == 'ST':
            func = load_hdf5_within_ST
        elif decode_type == 'SW':
            func = load_hdf5_within_SW
    if case == 'cross':
        if decode_type == 'ST':
            func = load_hdf5_cross_ST
        elif decode_type == 'SW':
            func = load_hdf5_cross_SW
    # elif case == 'between':
    #     func = load_hdf5_decoder
    import pandas as pd
    target = os.path.join(root, "derivatives", "decoding", sub_d, decode_type)
    rows = []
    count = 0
    for dirpath, _, filenames in os.walk(target):
        for fname in filenames:
            if fname.endswith(".h5"):
                full = os.path.join(dirpath, fname)
                count += 1
                try:
                    row = func(full)
                    rows.append(row)
                except Exception as e:
                    print(f"Failed to load {fname}: {e}")

    df = pd.DataFrame(rows)

    if case == 'within':
        df['group'] = df['ch'].apply(get_group)
        df['modality'] = df['epoch'].apply(get_modality)
        df['accs_mean'] = df['accs_iterations'].apply(np.mean)
        df['accs_baseline_mean'] = df['accs_iterations_baseline'].apply(np.mean)
        df['accs_sem'] = df['accs_iterations'].apply(lambda x: np.std(x))
    
    return df


# def load_all_SW(root, sub_d):
#     """
#     Walk the ST folder and return a pandas DataFrame.
#     """
#     import pandas as pd
#     target = os.path.join(root, "derivatives", "decoding", sub_d, "SW")
#     rows = []
#     count = 0
#     for dirpath, _, filenames in os.walk(target):
#         for fname in filenames:
#             if fname.endswith(".h5"):
#                 full = os.path.join(dirpath, fname)
#                 count += 1
#                 try:
#                     row = load_hdf5_sliding_window(full)
#                     rows.append(row)
#                 except Exception as e:
#                     print(f"Failed to load {fname}: {e}")
#     return pd.DataFrame(rows)
