import logging  # FIGURE OUT LOGGING
import os
import argparse
from itertools import product
from ieeg.io import get_data
import traceback

def parse_args():
    parser = argparse.ArgumentParser(description="Decoding pipeline for PictureNaming")
    parser.add_argument('--subjects', nargs='+', help='List of subjects to run (e.g., D0080 D0081)', default=None)
    parser.add_argument('--task', type=str, help='decoding condition as str (options: single_cond)')
    parser.add_argument('--debug', type=int, choices=[0, 1], default=0)
    parser.add_argument('--epochs', type=int, default=0)
    parser.add_argument('--idx', type=str, help='list of space-separated strings of names of sig index dictionary keys to use to extract significant electrodes in various conditions. Check sig_indices.pkl for list of options.')

    return parser.parse_args()


def setup_logging(debug):
    logs_dir = os.path.join(os.path.dirname(__file__), "logs")
    os.makedirs(logs_dir, exist_ok=True)
    log_path = os.path.join(logs_dir, "pca_lda_decoding.log")
    lev = logging.DEBUG if debug else logging.INFO
    # Remove all handlers associated with the root logger object
    for handler in logging.root.handlers[:]:
        logging.root.removeHandler(handler)

    file_handler = logging.FileHandler(log_path)
    file_handler.setLevel(lev)
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    file_handler.setFormatter(formatter)
    logging.getLogger().addHandler(file_handler)
    logging.getLogger().setLevel(lev)

from sys import platform
import sys
if platform == 'linux':
    directory ='/hpc/home/akm87/scripts/coganlab_PictureNaming/Preprocessing/utils/'
elif platform == 'darwin':
    directory = '/Users/areti/Documents/Duke/CoganLab/coganlab_PictureNaming/Preprocessing/utils/'
else:
    directory ='C:\\Users\\akm87.DHE\\Documents\\github\\coganlab_PictureNaming\\Preprocessing\\utils\\'
sys.path.append(directory)

import group as group
import config as config
import preproc_helpers as ph
import pickle
from ieeg.calc.mat import LabeledArray

import mne
mne.viz.set_3d_backend('pyvistaqt')
debug = False

from itertools import product
from ieeg.decoding.decoders import PcaLdaClassification
from ieeg.calc.mat import LabeledArray
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix
from ieeg.calc.oversample import MinimumNaNSplit
from ieeg.calc.fast import mixup
from ieeg.navigate import channel_outlier_marker, trial_ieeg, outliers_to_nan
from ieeg.calc.scaling import rescale
from ieeg.timefreq.utils import crop_pad
from ieeg.timefreq import gamma
from ieeg.mt_filter import line_filter
import mne
import numpy as np
import matplotlib.pyplot as plt


def get_subject_list(layout, allowed_subjects=None):
    all_subjects = layout.get(return_type="id", target="subject")
    subjects = [s for s in all_subjects if s not in config.BAD_PATIENTS]
    if allowed_subjects:
        subjects = [s for s in subjects if s in allowed_subjects]
    return subjects


def get_epoch_config(epoch_mode):
    if epoch_mode == 0:
        return ('StartCue', 'Stimulus/image', 'Stimulus/text', 'Stimulus/sound', 'GoCue/ListenSpeak', 'Response')
    if epoch_mode == 1:
        return ('StartCue', 'Stimulus/image', 'Stimulus/text', 'Stimulus/sound')
    if epoch_mode == 3:
        return tuple(e for e in ["StartCue"] + list(map("/".join, product(["Stimulus", "GoCue/ListenSpeak", "Response"], ["image", "sound", "text"]))))


def reformat_indices(idx_list):
    for i, val in enumerate(idx_list):
        if val == 'None':
            idx_list[i] = None
    return idx_list


def get_times(name):
    '''Times to use in decoding
    Time is used as a feature in our decoding
    '''
    if 'stim' in name:
        tmin = -0.5
        tmax = 1
    elif 'resp' in name:
        tmin = -1
        tmax = 1
    else:
        tmin = -0.5
        tmax = 1
    return tmin, tmax


def load_idx(layout):
    import pickle
    with open(os.path.join(layout.root, 'derivatives', 'stats', 'group', 'sig_indices.pkl'), 'rb') as f:
        sig_idx = pickle.load(f)

    with open(os.path.join(layout.root, 'derivatives', 'stats', 'group', 'data_orig.pkl'), 'rb') as f:
        data_dict = pickle.load(f)

    data = LabeledArray.from_dict(data_dict)

    return data, sig_idx


def load_and_reformat_data_old(layout, sub, ep, base_epoch: str = 'start'):
    from ieeg.calc.scaling import rescale
    from ieeg.calc.mat import LabeledArray
    good = ph.load_data_wrapper(layout, sub, deriv="clean", car=True, mark_chans=False)
    epochs = ph.zip_epochs(ep)
    gam = ph.extract_gamma(good, epochs, sub)
    out=[]
    for key, item in gam.items():
        rescale(item, gam[base_epoch], mode='zscore', copy=False)
        out.append(LabeledArray.from_signal(item))

    return out


def load_and_reformat_data(layout, sub, ep, base_epoch: str = 'start'):
    '''Loads in extracted gamma stored as .fif files in gamma folder of derivatives
    And formats them to work with current pipeline where out is a dictionary with keys
    as event names (ex. stim_sound_LS) and item is the extracted gamma data of MNE object
    type EpochsFIF
    '''
    from ieeg.calc.scaling import rescale
    from ieeg.calc.mat import LabeledArray
    gam_path = os.path.join(layout.root, 'derivatives', 'gamma', sub)

    epochs = ph.zip_epochs(ep)
    out=[]
    for ep, t, name in epochs:
        tmin, tmax = get_times(name)
        fname = os.path.join(gam_path, f"{name}_gamma.fif")
        current = mne.read_epochs(fname, False, preload=True)
        if 'start' in name:
            base = current
            continue
        current.crop(tmin=tmin, tmax=tmax) # in place crop
        rescale(current, base, mode='zscore', copy=False)
        out.append(LabeledArray.from_signal(current))
    return out


def flatten_features(arr: np.ndarray, obs_axs: int = -2) -> np.ndarray:
    '''Reshapes multidimensional array into 2D array where each row represents an observation(trial)
    and each column represents a feature (collapsing of remaining dimensions)
    Default is -2 which is used for data structured as (trials, channels, time) 

    Output:
        With n trials, m timepoints and k channels, output is of n rows and m*k columns (trials, channel*time)
    '''
    obs_axs = arr.ndim + obs_axs if obs_axs < 0 else obs_axs
    if obs_axs != 0:
        out = arr.swapaxes(0, obs_axs)
    else:
        out = arr.copy()
    return out.reshape(out.shape[0], -1)


def classes_from_labels(labels: np.ndarray, delim: str = '-', which: int = 0,
                        crop: slice = slice(None)) -> tuple[dict, np.ndarray]:
    label_classes = []
    for lab in labels:
        if 'apple' in lab:
            label_classes.append('apple')
        elif 'umbrella' in lab:
            label_classes.append('umbrella')
        elif 'star' in lab:
            label_classes.append('star')
        elif 'duck' in lab:
            label_classes.append('duck')

    class_ids = np.array([k.split(delim)[which][crop] for k in label_classes])
    classes = {k: i for i, k in enumerate(np.unique(class_ids))}
    return classes, np.array([classes[k] for k in class_ids])


def subselect_elecs(data, sig_idx, cond, sub, arr):
    """
    Subselect significant electrodes for the current subject and condition.

    Args:
        data: loaded from data_orig.pkl (should have .labels[0] for global channel labels)
        sig_idx: set of significant indices corresponding to cond
            - loaded from sig_indices.pkl (dict of {cond: set of global indices})
        cond: current condition string (e.g., 'stim_image_LS')
        arr: LabeledArray for this subject/condition (with arr.labels[0] as subject's channel labels)

    Returns:
        LabeledArray with only significant electrodes for this subject and condition.
    """
    # Get global channel labels
    global_chan_labels = data.labels[0]

    # Get set of significant global indices for this condition
    try:
        sig_indices = sig_idx if isinstance(sig_idx, set) else sig_idx[cond]
    except KeyError:
        return None
    sig_chans = [global_chan_labels[i] for i in sig_indices]
    sub_chans = arr.labels[1]

    subj_idx = []
    for i, ch in enumerate(sub_chans):
        full_ch = sub + " " + ch
        if full_ch in sig_chans:
            subj_idx.append(i)

    if len(subj_idx) == 0:
        logging.warning(f"No significant electrodes for {sub} in {cond}")
        return None  # or return None
    
    selected = arr[:,subj_idx, :]
    return selected
    

class Decoder(PcaLdaClassification, MinimumNaNSplit):

    def __init__(self, categories: dict, *args,
                 n_splits: int = 5,
                 n_repeats: int = 10,
                 oversample: bool = True,
                 max_features: int = float("inf"),
                 **kwargs):
        PcaLdaClassification.__init__(self, *args, **kwargs)
        MinimumNaNSplit.__init__(self, n_splits, n_repeats)
        if not oversample:
            self.oversample = lambda x, func, axis: x
        self.categories = categories
        self.max_features = max_features

    def cv_cm(self, x_data: np.ndarray, labels: np.ndarray,
              normalize: str = None, obs_axs: int = -2):
        n_cats = len(set(labels))
        mats = np.zeros((self.n_repeats, self.n_splits, n_cats, n_cats))
        obs_axs = x_data.ndim + obs_axs if obs_axs < 0 else obs_axs
        idx = [slice(None) for _ in range(x_data.ndim)]
        for f, (train_idx, test_idx) in enumerate(self.split(x_data.swapaxes(
                0, obs_axs), labels)):
            x_train = np.take(x_data, train_idx, obs_axs)
            x_test = np.take(x_data, test_idx, obs_axs)
            y_train = labels[train_idx]
            y_test = labels[test_idx]
            for i in set(labels):
                # fill in train data nans with random combinations of
                # existing train data trials (mixup)
                idx[obs_axs] = y_train == i
                x_train[tuple(idx)] = self.oversample(x_train[tuple(idx)],
                                                      axis=obs_axs,
                                                      func=mixup)

            # fill in test data nans with noise from distribution
            is_nan = np.isnan(x_test)
            x_test[is_nan] = np.random.normal(0, 1, np.sum(is_nan))

            # feature selection
            train_in = flatten_features(x_train, obs_axs) # TRAINING SET: rows=trials, columns: each corresponds to a feature (combo of chan x time)
            test_in = flatten_features(x_test, obs_axs) #TESTING SET: rows=trials, columns: each corresponds to a feature (combo of chan x time)
            if train_in.shape[1] > self.max_features:
                tidx = np.random.choice(train_in.shape[1], self.max_features,
                                        replace=False)
                train_in = train_in[:, tidx]
                test_in = test_in[:, tidx]

            # fit model and score results
            self.fit(train_in, y_train)
            pred = self.predict(test_in)
            rep, fold = divmod(f, self.n_splits)
            mats[rep, fold] = confusion_matrix(y_test, pred)

        # average the repetitions, sum the folds
        matk = np.sum(mats, axis=1)
        if normalize == 'true':
            divisor = np.sum(matk, axis=-1, keepdims=True)
        elif normalize == 'pred':
            divisor = np.sum(matk, axis=-2, keepdims=True)
        elif normalize == 'all':
            divisor = self.n_repeats
        else:
            divisor = 1
        return matk / divisor


def decode(selected_data, sub, cond, elecs, out_dir):
    cats, labels = classes_from_labels(selected_data.labels[0])
    decoder = Decoder(cats, 0.80, oversample=True, n_splits=5, n_repeats=100)
    cm = decoder.cv_cm(selected_data.__array__().swapaxes(0, 1), labels, normalize='true')
    cm = np.mean(cm, axis=0)

    # Save cm as a pickle
    result = {
        "subject": sub,
        "condition": cond,
        "elecs": elecs,
        "data_shape": selected_data.shape,
        "categories": list(cats.keys()),
        "cm": cm
    }
    
    with open(os.path.join(out_dir, 'cm', f"{sub}-{cond}-{elecs}-cm.pkl"), "wb") as f:
        pickle.dump(result, f)
    
    return cm, cats


def plot_cm(cm, selected_data, sub, cond, elecs, cats, plot_dir):
    fig, ax = plt.subplots()
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=cats.keys())
    disp.plot(ax=ax)
    ax.set_title(f"{sub}\n Condition: {cond}, Elecs: {elecs}, Number of electrodes: {selected_data.shape[1]}")

    fig.savefig(os.path.join(plot_dir, f"{cond}_{elecs}.png"), bbox_inches='tight')
    plt.close(fig)
    logging.info(f"Finished decoding and plotting for {sub}: {cond}")


def single_cond(layout, sub, ep, use_match_cond, use_sig_elecs=True):
    ''' Does the simplest decoding where we are training and testing on same dataset

    Args:
        layout (BIDSLayout)
        sub (str): subject id
        ep (tuple of str): data to run decoding on
        use_match_cond (None or str):
            - if None, uses significant electrodes in the event
            - if str, str corresponds to keys in sig_indices.pkl to grab electrodes that are significant in certain conditions
        use_sig_elecs (bool): defaults to true. If false, uses ALL electrodes
    '''
    epochs, t, names = zip(*(ph.zip_epochs(ep)))
    out = load_and_reformat_data(layout, sub, ep) # loads in extracted gamma data from .fif files

    logging.info(f'{sub}: Starting decoding')
    out_dir = os.path.join(layout.root, "derivatives", "decoding", "single_cond") # output directory, saves .png and result .pkls

    if use_sig_elecs: # use electrodes that are significant in a certain condition as given by grouping
        data, sig_idx = load_idx(layout)
        out_dir = os.path.join(out_dir, 'sig_elecs')
    else: # use all electrodes
        out_dir = os.path.join(out_dir, 'all_elecs')
    
    cm_dir = os.path.join(out_dir, 'cm') # saving confusion matrices as .pkl in cm dir
    os.makedirs(cm_dir, exist_ok=True)

    plot_dir = os.path.join(out_dir, sub) # saving plotted confusion matrices here
    os.makedirs(plot_dir, exist_ok=True)
    for i, o in enumerate(out):
        cond = names[i + 1] # start is not in out list
        if use_match_cond==None: # if we want to use all the significant electrodes that have matching name to event (ex. use stim_sound_LS electrodes in stim_sound_LS event)
            elecs = cond
        else:
            elecs = use_match_cond # if we want to use the significant electrodes from something else (like sensorimotor electrodes)
        logging.info(f"Running decoding for {sub}: {cond}")
        if 'Start' in o.labels[0][0] or ('resp' in cond and use_sig_elecs): # Don't want to decode start cue
            continue
        if use_sig_elecs: # subselect significant electrodes to use
            selected_data = subselect_elecs(data, sig_idx, elecs, sub, o) # actually subselects electrodes
        else:
            selected_data = o

        if selected_data is None:
            logging.info(f"Skipped decoding and plotting for {sub}: {cond}")
            continue

        cm, cats = decode(selected_data, sub, cond, elecs, out_dir, plot_dir)
        plot_cm(cm, selected_data, sub, cond, elecs, cats, plot_dir)


def sliding_window(layout, sub, ep, use_sig_elecs, use_match_cond):
    ''' Does the sliding window decoding - training and testing on same dataset

    Args:
        layout (BIDSLayout)
        sub (str): subject id
        ep (tuple of str): data to run decoding on
        use_match_cond (None or str):
            - if None, uses significant electrodes in the event
            - if str, str corresponds to keys in sig_indices.pkl to grab electrodes that are significant in certain conditions
        use_sig_elecs (bool): defaults to true. If false, uses ALL electrodes
    '''
    epochs, t, names = zip(*(ph.zip_epochs(ep)))
    out = load_and_reformat_data(layout, sub, ep)

    logging.info(f'{sub}: Starting decoding')
    out_dir = os.path.join(layout.root, "derivatives", "decoding", "sliding_window")



def run_decoding(layout, subjects, task, idx_list, ep, debug):
    for sub in subjects:
        if config.env_var is not None and int(sub[1:]) != int(config.env_var):
            continue
        logging.info(f"RUNNING PATIENT {sub}")

        for idx in idx_list:
            logging.info(f"RUNNING TASK {task} COND {idx}")
            if sub == 'Test':
                ph.test_logger()
                continue

            try:
                if task == 'single_cond':
                    single_cond(layout, sub, ep, use_match_cond=idx)
                elif task == 'sliding_window':
                    sliding_window(layout, sub, ep, use_match_cond=idx)
                else:
                    msg = f"Unknown task specified: {task}"
                    logging.warning(msg)
                    if debug:
                        raise ValueError(msg)

                logging.info(f"SUB {sub} TASK {task} COND {idx} DONE")

            except Exception as e:
                tb = traceback.format_exc()
                logging.error(f"\n\n\nSub: {sub}, Task: {task}, Cond: {idx} \n\tError: {e}\n\tTraceback:\n{tb}")
                if debug:
                    raise e
                else:
                    continue


def main():
    args = parse_args()
    setup_logging(args.debug)

    layout = get_data("PictureNaming", root=config.LAB_root)

    subjects = get_subject_list(layout, args.subjects)
    task = args.task
    idx_list = args.idx.split(' ')
    idx_list = reformat_indices(idx_list)

    opt = {
        "Debug": args.debug,
        "Epochs": args.epochs,
        "Subjects": {sub: idx_list for sub in subjects},
    }
    if config.env_var is None:
        logging.info(f"Running Decoding with options: {opt}")
    
    epochs = get_epoch_config(opt["Epochs"])
    run_decoding(layout, subjects, task, idx_list, epochs, opt['Debug'])


if __name__ == '__main__':
    main()