import logging
logger = logging.getLogger(__name__)
# Helper functions for running grouping electrode stuff
import os
import sys
from sys import platform
if platform == 'linux':
    directory ='/hpc/home/akm87/scripts/coganlab_PictureNaming'
elif platform == 'darwin':
    directory = '/Users/areti/Documents/Duke/CoganLab/coganlab_PictureNaming'
else:
    directory ='C:\\Users\\akm87\\Documents\\github\\coganlab_PictureNaming'

utils_path = os.path.join(directory, 'Preprocessing/utils/')
analysis_path = os.path.join(directory, 'Analysis')
sys.path.append(utils_path)
sys.path.append(analysis_path)
import config as config


def get_tuples_to_decode(use_var, percent=False, single_cond=False):
    '''Returns all defaults to run decoding on
    '''
    import itertools
    if single_cond:
        best_vars = [0.5, 0.8, 0.9]
    else:
        best_vars = [0.6, 0.7, 0.9] # ORDER: sound, image, text
    best_vars = [int(v * 100) for v in best_vars] if percent else best_vars

    if use_var:
        bv = best_vars
    else:
        bv=None

    combos = []
    # combos += list(itertools.product(['stim_sound_LS'], ['sensory_sound', 'stim_sound_LS', 'sound_SM', 'sound_SM_AIT', 'SM_common_AIT']))
    # combos += list(itertools.product(['stim_image_LS'], ['sensory_image', 'occipital', 'stim_image_LS', 'image_SM', 'image_SM_AIT', 'SM_common_AIT']))
    # combos += list(itertools.product(['stim_text_LS'], ['sensory_text', 'occipital', 'vwfa', 'stim_text_LS', 'text_SM', 'text_SM_AIT', 'SM_common_AIT']))
    
    # combos += list(itertools.product(['stim_sound_LS'], ['occipital', 'stim_image_LS', 'image_SM_AIT', 'stim_text_LS', 'text_SM_AIT', 'sensory_image', 'sensory_text']))
    # combos += list(itertools.product(['stim_image_LS'], ['sensory_sound', 'stim_sound_LS', 'sound_SM_AIT', 'stim_text_LS', 'text_SM_AIT','sensory_text']))
    # combos += list(itertools.product(['stim_text_LS'], ['sensory_sound', 'stim_sound_LS', 'sound_SM_AIT', 'stim_image_LS', 'image_SM_AIT','sensory_image']))

    # combos += list(itertools.product(['stim_sound_LS'], ['stim_sound_LS']))
    # combos += list(itertools.product(['stim_image_LS'], ['stim_image_LS']))
    # combos += list(itertools.product(['stim_text_LS'], ['stim_text_LS']))

    return combos, bv


def get_tuples_cross():
    from itertools import product
    combos = []

    combos += list(product(['stim_sound_LS'], ['stim_sound_LS', 'stim_image_LS', 'stim_text_LS'], ['stim_sound_LS','stim_image_LS', 'stim_text_LS', 'SM_common_AIT', 'sound_SM_AIT', 'image_SM_AIT', 'text_SM_AIT', 'sensory_sound', 'sensory_image', 'sensory_text']))
    combos += list(product(['stim_image_LS'], ['stim_image_LS', 'stim_sound_LS', 'stim_text_LS'], ['stim_sound_LS','stim_image_LS', 'stim_text_LS', 'SM_common_AIT', 'sound_SM_AIT', 'image_SM_AIT', 'text_SM_AIT', 'sensory_sound', 'sensory_image', 'sensory_text']))
    combos += list(product(['stim_text_LS'], ['stim_text_LS', 'stim_sound_LS', 'stim_image_LS'], ['stim_sound_LS','stim_image_LS', 'stim_text_LS', 'SM_common_AIT', 'sound_SM_AIT', 'image_SM_AIT', 'text_SM_AIT', 'sensory_sound', 'sensory_image', 'sensory_text']))


    # combos += list(product(['stim_sound_LS'], ['stim_sound_LS', 'stim_image_LS', 'stim_text_LS'], ['SM_all_AIT', 'sound_SM_AIT', 'image_SM_AIT', 'text_SM_AIT']))
    # combos += list(product(['stim_image_LS'], ['stim_image_LS','stim_sound_LS', 'stim_text_LS'], ['SM_all_AIT', 'image_SM_AIT', 'sound_SM_AIT', 'text_SM_AIT']))
    # combos += list(product(['stim_text_LS'], ['stim_text_LS', 'stim_sound_LS', 'stim_image_LS'], ['SM_all_AIT', 'text_SM_AIT', 'sound_SM_AIT', 'image_SM_AIT']))

    # combos += list(product(['stim_sound_LS'], ['stim_sound_LS', 'stim_image_LS', 'stim_text_LS'], ['stim_sound_LS','stim_image_LS', 'stim_text_LS']))
    # combos += list(product(['stim_image_LS'], ['stim_image_LS','stim_sound_LS', 'stim_text_LS'], ['stim_sound_LS','stim_image_LS', 'stim_text_LS']))
    # combos += list(product(['stim_text_LS'], ['stim_text_LS', 'stim_sound_LS', 'stim_image_LS'], ['stim_sound_LS','stim_image_LS', 'stim_text_LS']))

    # combos += list(product(['stim_sound_LS'], ['stim_sound_LS', 'stim_image_LS', 'stim_text_LS'], ['SM_common_AIT', 'sound_SM_AIT', 'image_SM_AIT', 'text_SM_AIT', 'sensory_sound', 'sensory_image', 'sensory_text']))
    # combos += list(product(['stim_image_LS'], ['stim_image_LS', 'stim_sound_LS', 'stim_text_LS'], ['SM_common_AIT', 'sound_SM_AIT', 'image_SM_AIT', 'text_SM_AIT', 'sensory_sound', 'sensory_image', 'sensory_text']))
    # combos += list(product(['stim_text_LS'], ['stim_text_LS', 'stim_sound_LS', 'stim_image_LS'], ['SM_common_AIT', 'sound_SM_AIT', 'image_SM_AIT', 'text_SM_AIT', 'sensory_sound', 'sensory_image', 'sensory_text']))
    return combos


def get_times(name, samples=False, mode='spatiotemporal'):
    '''Times to use in decoding
    Time is used as a feature in our decoding
    '''
    if 'stim' in name:
        if samples:
            if mode == 'sliding_window':
                tmin=0
                tmax=150
            elif mode == 'spatiotemporal':
                tmin=50
                tmax=150
            else:
                return False
        else:
            tmin = 0
            tmax = 1
    elif 'resp' in name:
        tmin = -1
        tmax = 1
    else:
        tmin = -0.5
        tmax = 1
    return tmin, tmax


def load_data(root, data_type, name, ep):
    '''Loads in zscores from LabeledArray.tofile() located in derivatives/stats/group
    '''
    from ieeg.arrays.label import LabeledArray
    import pickle


    with open(os.path.join(root, 'derivatives', 'stats', 'group', 'sig_indices.pkl'), 'rb') as f:
        sig_idx = pickle.load(f)


    z_path = os.path.join(root, 'derivatives', 'stats', 'group', data_type)

    out = LabeledArray.fromfile(z_path)
    
    # trim data
    tmin, tmax = get_times(name, samples=True, mode=ep)
    out = out[... , tmin:tmax]

    
    return out, sig_idx


def load_results_cca(root, algo, postfix=None, cm_dir=None):
    ''' Loads dictionaries of results and returns as a dictionary of dictionaries (results)
    '''
    import pickle
    import numpy as np
    if cm_dir is None:
        cm_dir = os.path.join(root, 'derivatives', 'decoding', "cross_modality", 'CCA_' + algo, 'cm')
    # print(cm_dir)
    results={}
    for fname in os.listdir(cm_dir):
        if fname.endswith('.pkl'):
            parts = fname.replace('.pkl', '').split('-')
            # If postfix is specified, require it and len(parts)==5
            if postfix is not None:
                if len(parts) == 5 and parts[-2] == postfix:
                    train_key = parts[0]
                    test_key = parts[1]
                    elec_key = parts[2]
                else:
                    continue
            # If postfix is not specified, require len(parts)==4
            else:
                if len(parts) == 4:
                    train_key = parts[0]
                    test_key = parts[1]
                    elec_key = parts[2]
                else:
                    continue

            with open(os.path.join(cm_dir, fname), 'rb') as f:
                cm = pickle.load(f)

            results.setdefault(elec_key, {}).setdefault(train_key, {})[test_key] = cm
        
        if fname.endswith('.npy'):
            parts = fname.replace('.npy', '').split('-')
            # If postfix is specified, require it and len(parts)==5
            if postfix is not None:
                if len(parts) == 5 and parts[-2] == postfix and parts[-1] == 'mask':
                    train_key = parts[0]
                    test_key = parts[1]
                    elec_key = parts[2]
                else:
                    continue
            mask = np.load(os.path.join(cm_dir, fname))
            results.setdefault(elec_key, {}).setdefault(train_key, {})[test_key] = mask

    return results


def subselect_elecs(data, sig_idx, cond, elecs):
    '''Given the full data array (all subs), select certain chans

    Args:
        data (LabeledArray): zscored data of shape 
            [epochs (eg. stim_image_LS), condition (eg. star.png), channels ('sub-chan' format), trials, times]
        sig_idx (dictionary): dictionary of signficant indices given a certain condition
        cond (string): condition to find signficiant idx in
    Returns:
        out (LabeledArray): of shape
            [channels ('sub-chan' format), condition (eg. star.png), trials, times]
    '''
    import numpy as np
    chans = [c for c in data.labels[2][list(sig_idx[elecs])]] # find the electrodes to use

    data_split = {}

    for stim in data.labels[1]: # iterating through stimuli (apple, duck, umbrella, star) and adding sig chans data to a dict with keys that are stim
        data_split[stim] = data[cond,stim,chans,:,:]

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
    y = np.array(y_list)                # shape: total_trials
    logging.debug(f"selected data shape: {X.shape}")
    return X, y


def preprocess_conds(data, sig_idx, decode_opts):
    from ieeg.calc.fast import mixup
    from ieeg.decoding.decode import classes_from_labels

    import numpy as np
    cond1 = decode_opts['cond1']
    cond2 = decode_opts['cond2']
    elecs = decode_opts['elecs']

    cond1_x, cond1_y = subselect_elecs(data, sig_idx, cond1, elecs)
    cond2_x, cond2_y = subselect_elecs(data, sig_idx, cond2, elecs)
    cond1_x = cond1_x.swapaxes(0,1)
    cond2_x = cond2_x.swapaxes(0,1)

    cats, labels = classes_from_labels(cond1_y)
    # label_cats = np.asarray(list(cats.values()))

    # # running mixup on entire datasets TRAINING SET
    # for i in cats:
    #     inds = np.where(cond1_y == i)[0]
    #     # print(inds)
    #     if inds.size == 0:
    #         continue
    #     out = cond1_x[inds]
    #     mixup(out, 0)
    #     cond1_x[inds] = out
    # # print(np.isnan(cond1_x).any())

    # # running mixup on entire datasets TESTING SET
    # for i in cats:
    #     inds = np.where(cond2_y == i)[0]
    #     # print(inds)
    #     if inds.size == 0:
    #         continue
    #     out = cond2_x[inds]
    #     mixup(out, 0)
    #     cond2_x[inds] = out
    # print(np.isnan(cond2_x).any())
    return cond1_x, cond1_y, cond2_x, cond2_y, cats


def fill_nans(X, y, cats, vers):
    '''Use mixup on data AFTER it has been split into training and
    testing so that it doesn't pollute the testing set
    '''
    from ieeg.calc.fast import mixup
    import numpy as np

    if vers == 'train':
        for i in cats:
            inds = np.where(y == i)[0]
            if inds.size == 0:
                continue

            out = X[inds]
            mixup(out, 0)
            X[inds] = out
    elif vers == 'test':
        is_nan = np.isnan(X)
        if is_nan.any():
            X[is_nan] = np.random.normal(0, 1, int(np.sum(is_nan)))
        
    return X