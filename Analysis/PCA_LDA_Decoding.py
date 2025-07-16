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
    parser.add_argument('--win', type=str, default=None)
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
from itertools import product
from ieeg.decoding.models import PcaLdaClassification
from ieeg.arrays.label import LabeledArray
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix
from ieeg.decoding.decode import Decoder, classes_from_labels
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

import mne
mne.viz.set_3d_backend('pyvistaqt')
debug = False

def zip_epochs_decode(epochs):
    """
    Returns a zip object of (epoch, times, name) tuples.
    'visual' is split into 'Stimulus/image' and 'Stimulus/text' with appropriate names.
    """
    special_cases = {
        'StartCue': {'times': (-1, 1), 'name': 'start'},
        'GoCue':       {'times': (-2, 2), 'name': 'go'},
        'Response':     {'times': (-2, 2), 'name': 'resp'},
    }
    out_epochs, t_s, names = [], [], []
    for epoch in epochs:
        if epoch in special_cases:
            case = special_cases[epoch]
            out_epochs.append(epoch)
            t_s.append(case['times'])
            names.append(case['name'])
        elif "Stimulus" in epoch:
            n = epoch.split('/')[1]
            cond = f"stim_{n}"
            if 'JustListen' in epoch:
                cond += 'JL'
            elif 'ListenSpeak' in epoch:
                cond += 'LS'
            out_epochs.append(epoch)
            t_s.append((-2, 5))
            names.append(cond)
        elif "Response" in epoch:
            n = epoch.split('/')[1]
            cond = f"resp_{n}"
            if 'JustListen' in epoch:
                cond += 'JL'
            elif 'ListenSpeak' in epoch:
                cond += 'LS'
            out_epochs.append(epoch)
            t_s.append((-2, 2))
            names.append(cond)
    print(f"Epochs: {out_epochs}, Times: {t_s}, Conds: {names}")
    return zip(out_epochs, t_s, names)


def get_subject_list(layout, allowed_subjects=None):
    all_subjects = layout.get(return_type="id", target="subject")
    subjects = [s for s in all_subjects if s not in config.BAD_PATIENTS]
    if allowed_subjects:
        subjects = [s for s in subjects if s in allowed_subjects]
    return subjects


def get_epoch_config(epoch_mode):
    if epoch_mode == 0:
        return ('StartCue', 'Stimulus/image', 'Stimulus/text', 'Stimulus/sound', 'GoCue/ListenSpeak', 'Response')
    elif epoch_mode == 1:
        return ('StartCue', 'Stimulus/image', 'Stimulus/text', 'Stimulus/sound')
    elif epoch_mode == 2:
        return tuple(e for e in ["StartCue"] + list(map("/".join, product(["Stimulus", "GoCue/ListenSpeak", "Response"], ["image", "sound", "text"]))))
    elif epoch_mode == 3:
        return ('StartCue', 'Stimulus/text')


def reformat_indices(idx_list):
    for i, val in enumerate(list(idx_list)):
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


def decode(selected_data, sub, cond, elecs, out_dir, crop, window=None):
    cats, labels = classes_from_labels(selected_data.labels[0], delim='/', which=1, crop=slice(crop))
    decoder = Decoder(cats, explained_variance=0.80, n_splits=5, n_repeats=10, da_type='lda')
    cm = decoder.cv_cm(selected_data.__array__().swapaxes(0,1), labels, normalize='true', window=window)
    # cm = np.mean(cm, axis=0)

    # Save cm as a pickle
    result = {
        "subject": sub,
        "condition": cond,
        "elecs": elecs,
        "data_shape": selected_data.shape,
        "categories": list(cats.keys()),
        "cm": cm
    }
    if window is not None:
        result["window"] = window

    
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


def plot_sliding_window(cm, selected_data, sub, cond, elecs, plot_dir, window):
    '''Calculates accuracy and plots accuracy as a time trace
    '''
    acc = [np.trace(t) / np.sum(t) for t in cm]
    window_centers = np.arange(selected_data.shape[-1] - window + 1) + window // 2
    times = np.array([float(t) for t in selected_data.labels[2]])
    plot_times = times[window_centers]

    fig, ax = plt.subplots()
    ax.plot(plot_times, acc, label=cond)
    ax.set_title(f"{sub}\n Condition: {cond}, Elecs: {elecs}, Number of electrodes: {selected_data.shape[1]}, Window Size: {window}")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Decoding Accuracy")
    ax.axvline(0, color='k', linestyle='--')
    ax.axhline(.25, color='pink', linestyle='--')
    ax.set_ylim(0, 1)


    fig.savefig(os.path.join(plot_dir, f"{cond}_{elecs}.png"), bbox_inches='tight')
    plt.close(fig)


def decoding_wrapper(layout, sub, task, ep, use_match_cond, window=None, use_sig_elecs=True):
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
    out_dir = os.path.join(layout.root, "derivatives", "decoding", task) # output directory, saves .png and result .pkls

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
        if 'text' in cond:
            crop = None
        else:
            crop = -4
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

        if window is not None:
            cm, cats = decode(selected_data, sub, cond, elecs, out_dir, crop=crop, window=int(window))
            plot_sliding_window(cm, selected_data, sub, cond, elecs, plot_dir, int(window))
        else:
            cm, cats = decode(selected_data, sub, cond, elecs, out_dir, crop=crop)
            plot_cm(cm, selected_data, sub, cond, elecs, cats, plot_dir)
        logging.info(f"Finished decoding and plotting for {sub}: {cond}")



def run_decoding(layout, subjects, task, idx_list, ep, debug, window=None):
    for sub in subjects:
        if config.env_var is not None and int(sub[1:]) != int(config.env_var):
            continue
        logging.info(f"RUNNING PATIENT {sub}")

        if idx_list =='None':
            decoding_wrapper(layout, sub, task, ep, use_match_cond=None, window=window)
            logging.info(f"SUB {sub} TASK {task} COND {idx} DONE")
            return

        for idx in idx_list:
            logging.info(f"RUNNING TASK {task} COND {idx}")
            if sub == 'Test':
                ph.test_logger()
                continue

            try:
                decoding_wrapper(layout, sub, task, ep, use_match_cond=idx, window=window)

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
    try:
        idx_list = args.idx.split(' ')
    except AttributeError:
        idx_list = str(args.idx)
    idx_list = reformat_indices(idx_list)

    opt = {
        "Debug": args.debug,
        "Epochs": args.epochs,
        "Subjects": {sub: idx_list for sub in subjects},
        "Window": args.win
    }

    if opt['Window'] == '':
        opt['Window'] = None

    if config.env_var is None:
        logging.info(f"Running Decoding with options: {opt}")
    
    epochs = get_epoch_config(opt["Epochs"])
    run_decoding(layout, subjects, task, idx_list, epochs, opt['Debug'], window=opt['Window'])


if __name__ == '__main__':
    main()