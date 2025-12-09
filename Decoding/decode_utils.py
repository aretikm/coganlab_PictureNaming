import numpy as np
import os
import logging
import json
from einops import rearrange
from ieeg.arrays.label import LabeledArray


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
        half = n // 2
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
