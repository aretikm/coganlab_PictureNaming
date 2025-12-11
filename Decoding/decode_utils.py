import numpy as np
import os
import logging
import json
from einops import rearrange
from ieeg.arrays.label import LabeledArray
import logging
logger = logging.getLogger(__name__)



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
    use_musc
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
        
    Returns
    -------
    X : ndarray, shape (n_epochs, n_channels, n_times)
        Neural time series data cropped to [tmin tmax] window
    y : ndarray, shape (n_epochs,)
        Class labels for each epoch
        
    Raises
    ------
    ValueError
        If data is not epoched from -0.5 to 1s
    """
    if use_musc:
        group_type = 'group_WMusc'
    else:
        group_type = 'group'
    logging.info(f'Using stats directory: {group_type}')
    with open(os.path.join(root, 'derivatives', 'stats', group_type, 'sig_indices.json'), 'r') as f:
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
    else:
        raise ValueError('Check shape of input data. Currently calculating timing from -0.5s to 1.5s data or -1s to 2s data only.')
    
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
    return X, y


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
    }
    train_epoch, test_epoch = mapping[option]
    train_epoch += f"_{use_suff}"
    test_epoch += f"_{use_suff}"
    logger.info(f"Training on: {train_epoch}, Testing on: {test_epoch}")
    return train_epoch, test_epoch, use_suff


def get_times(decode_type, window='whole'):
    """Set time window parameters for decoding."""
    if decode_type == "ST":
        note = window
        match note:
            case 'early':
                tmin, tmax = 0, 0.5
            case 'late':
                tmin, tmax = 0.5, 1
            case 'whole':
                tmin, tmax = 0, 1
    elif decode_type == "SW":
        tmin, tmax, note = -0.5, 2, "sw"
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



