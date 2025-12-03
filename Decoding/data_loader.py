import numpy as np
import os
import logging
import json
from einops import rearrange
from ieeg.arrays.label import LabeledArray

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