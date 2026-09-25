import logging
import numpy as np
import os
from einops import rearrange
'''
File contains Helper functions and main data loader function


Available epochs:
  Stimulus Onset (LS):     stim_sound_LS, stim_image_LS, stim_text_LS, stim_visual_LS
  Stimulus Onset (JL):     stim_sound_JL, stim_image_JL, stim_text_JL, stim_visual_JL
  Stimulus Offset (LS): stimoff_sound_LS, stimoff_image_LS, stimoff_text_LS
  Stimulus Offset (JL): stimoff_sound_JL, stimoff_image_JL, stimoff_text_JL
  Go cue:            go_sound_LS, go_image_LS, go_text_LS, go_visual_LS, go
  Response:          resp_sound_LS, resp_image_LS, resp_text_LS, resp_visual_LS, resp

  
Data epoched from -2s to 2s around each available epoch


Available delay categories:
  Basic:       delay_sound, delay_image, delay_text, delay_visual
  - No exclusion criteria, just all electrodes significant in delay after corresponding stimulus

  All delay:   delay_all_AIT, delay_all_AV, delay_all_AI
  - All electrodes significant in delay after any stimulus, regardless of modality

  Unique AIT:  delay_sound_AIT, delay_image_AIT, delay_text_AIT
  Unique AV:   delay_sound_AV, delay_visual_AV
  Unique AI:   delay_sound_AI, delay_image_AI
  - Unique electrodes significant in delay after only one stimulus modality, identified using set differences

  Common:      delay_common_AIT, delay_common_AV, delay_common_AI
  - Common electrodes significant in delay after multiple stimulus modalities, identified using set intersections

  (some overlaps with other functional categories)
  SM overlap:  delay_SM_visual_AV, delay_SM_common_V,
               delay_SM_sound_AI, delay_SM_common_A,
               delay_SM_image_AI, delay_SM_common_I

  Motor:       delay_motor_sound, delay_motor_image, delay_motor_visual
  Sensory:     delay_sensory_sound, delay_sensory_image, delay_sensory_visual
  Delay only:  delay_sound_only, delay_image_only, delay_visual_only
'''


##### helper function for identifying and dropping bad channels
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


##### helper function for identifying and dropping bad trials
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
    """Load and preprocess neural data from a specific brain region as defined by conjunctions above.
    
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


if __name__ == '__main__':
    root = 'C:\\Users\\akm87\\Box\\CoganLab\\BIDS-1.3_PictureNaming\\BIDS'

    # 0 to 1 second relative to stimulus offset should be delay 
    # period, the minimum delay length is 1s
    epoch = 'stimoff_sound_LS' 
    roi = 'delay_sound_AIT'
    tmin = 0
    tmax = 1

    X, y, chans = load_roi_data(root, roi, epoch, tmin, tmax, return_chans=True)
    print(f"Loaded data shape: {X.shape}, labels shape: {y.shape}, channels: {chans}")
