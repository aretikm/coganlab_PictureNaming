import logging
logger = logging.getLogger(__name__)
# Helper functions for running grouping electrode stuff
import os
# try:
#     import utils.config as config
# except ModuleNotFoundError:
import sys
from sys import platform
if platform == 'linux':
    directory ='/hpc/home/akm87/scripts/coganlab_PictureNaming'
elif platform == 'darwin':
    directory = '/Users/areti/Documents/Duke/CoganLab/coganlab_PictureNaming'
else:
    directory ='C:\\Users\\akm87.DHE\\Documents\\github\\coganlab_PictureNaming'

utils_path = os.path.join(directory, 'Preprocessing/utils/')
analysis_path = os.path.join(directory, 'Analysis')
sys.path.append(utils_path)
sys.path.append(analysis_path)
try:
    import config as config
except:
    import utils.config as config
    

def replace_value(id, x, skip=True):
    ''' Replaces channel names
    
    At times, the channels aren't labeled the same way in the
    BIDS database and in the electrode localization folders. This
    replaces the name with the one used in electrode localization
    folders so that they can be plotted.
    '''
    # if x[0:4] == 'LPUL':
    #     logging.info(f"reformatting {x} to LPULV")
    #     num = x[4:]
    #     return ('LPULV' + str(num))
    if skip and x[0:3] == 'RAI' and '85' in id:
        logging.info(f"removing {x}")
        return None
    if skip and x[0:3] == 'RHT' and '130' in id:
        logging.info(f"removing {x}")
        return None
    # if skip and x == 'LLeSL11':
    #     logging.info(f"removing {x}")
    #     return None
    if skip and x == 'LHT11' and '137' in id:
        logging.info(f"removing {x}")
        return None
    # if skip and x == 'LTPI10':
    #     logging.info(f"removing {x}")
    #     return None
    if skip and x == 'LTO9' and '139' in id:
        logging.info(f"removing {x}")
        return None
    if skip and x == 'LTO10' and '139' in id:
        logging.info(f"removing {x}")
        return None
    # if skip and x[0:3] == 'LIA':
    #     logging.info(f"removing {x}")
    #     return None
    return x


def get_color(cond, value=None):
    ''' Return the color corresponding to cond with value determining the gradient shade
    
    gradient from 0 to 1, 0 being lightest (white), 1 being darkest (pure shade)

    Args:
        cond (str): 'sound', 'image', 'text', etc
        value (float): float between 0 and 1, determines gradient shade

    Returns:
        tuple: RGB color as a tuple of floats from 0 to 1
    '''
    if 'all' in cond:
        return (0,0,0)
    
    base_colors = {
        ### for modality
        'sound': (0, 0, 1), # blue
        'image': (0.13, 0.55, 0.13), # green
        'text': (1, 0, 0), # red
        'visual': (0, 0.82, 0), # green

        ### for grouping
        'both': (1, 0, 0.518), # hotpink
        'all': (0,0,0), # black

        ### when modality is same - use these
        'SM': (1, 0, 0), # red
        'motor': (0, 0.48, 1), # blue
        'stim': (0, 0.7, 0), # green
        'resp': (0.9, 0.6, 1), # purple
        'go': (0.8, 1, 0.1), # yellow
        'delay': (0, 1, 0.796), # tealish
        'sensorimotor': (1, 0.75, 0), #orange

        ### modality & cond is the same, epoch is different
        'JL': (1, 0.35, 0.32), # redish
        'LS': (0.141, 0.729, 0.063) # green
        }
    if cond not in base_colors:
        if '_v_' in cond:
            cond='both'
        elif 'sound' in cond:
            cond='sound'
        elif 'image' in cond:
            cond='image'
        elif 'text' in cond:
            cond='text'
        elif 'visual' in cond:
            cond='visual'
        elif 'motor' in cond:
            cond='motor'
        elif 'resp' in cond:
            cond='resp'
        elif 'go' in cond:
            cond='go'
        elif 'sensorimotor' in cond or 'SM' in cond:
            cond='SM'
        else:
            raise ValueError(f"Unknown Condition: {cond}")
    
    base = base_colors[cond]
    white = (1, 1, 1)

    # interpolate between white and base color
    if value is not None:
        mix = tuple((1-value) * w + value * b for w, b in zip(white, base))
        return mix
    else:
        return base


def get_color_old(cond):
    if 'all' in cond:
        return (0,0,0)
    if 'sensorimotor' in cond:
        return (1, 0.75, 0) # orange
    if 'sensory' in cond or 'SM' in cond or 'motor' in cond:
        if 'sound' in cond:
            return (0, 0, 1)
        if 'image' in cond:
            return (0, 1, 0)
        if 'text' in cond:
            return (1, 0, 0)
        if 'visual':
            return (1, 1, 0)
    if 'SM' in cond:
        if 'sound' in cond:
            return (0,0,1) # blue?
        if 'image' in cond:
            return (0,1,0)
        if 'text' in cond:
            return (1,0,0)
        if 'visual':
            return (1, 1, 0)
    if "sound" in cond or 'aud' in cond:
        if 'JL' in cond:
            return (0, 0.6, 1) # light blue
        elif 'LS' in cond:
            return (0, 0.235, 0.969) # dark blue
        else:
            return (1, 0, 1) #magenta
    if "image" in cond:
        if 'JL' in cond:
            return (0, 1, 0) # light green
        elif 'LS' in cond:
            return (0, 0.639, 0.471) # dark green/teal
        else:
            return (1, 0, 1) #magenta
    if 'text' in cond:
        if 'JL' in cond:
            return (1, 0.663, 0.663) # light pink
        if 'LS' in cond:
            return (1, 0.216, 0.216) # reddish
        else:
            return (1, 0, 1) #magenta
    if 'visual' in cond:
        return (0.761, 1, 0) # lime
    if 'resp' in cond:
        return (0.9, 0.6, 1) # purple
    if 'go' in cond:
        return (0.8, 1, 0.1) # yellow
    if 'motor' in cond:
        return(0.569, 0.561, 1)


def stat_loader_wrapper_old(layout, conds, directory, append=False):
    '''Loads mask data for all specified conditions, determines significant electrodes,
    and saves these significant index sets to a file.
    Args:
        layout (BIDSLayout): BIDSLayout object
        conds (list): list of conditions to load
        directory (str): path to save the loaded data
    '''
    import pickle 
    import os
    all_sig = {} # To store {cond_name: set_of_indices}
    for cond in conds:
        if 'resp' in cond and 'JL' in cond:
            continue
        logging.info(f"Loading stats for {cond}")
        # data_sig is len significant,
        # sorted_idx is indices in data,
        # chans_idx is indices in LARGE dataset
        if cond == "pre_resp": # 0.5s before resp onset
            data_orig = load_stats_old(layout, 'mask', "resp")
            _, _, chans_idx = sort_onsets(data_orig, time_range=(-0.5, 0))
        elif cond == 'post_resp': # 0 to 1.5 seconds after resp onset - CHANGING TO 0.5
            data_orig = load_stats_old(layout, 'mask', 'resp')
            _, _, chans_idx = sort_onsets(data_orig, time_range=(-0.5, 0.5)) # LEYAO'S PAPER USED 0-0.5s
        elif cond == "post_go": # 0.5s before resp onset
            data_orig = load_stats_old(layout, 'mask', "go")
            _, _, chans_idx = sort_onsets(data_orig, time_range=(0, 0.5))
        elif cond == "post_aud": # 1 s - 1.5s 
            data_orig = load_stats_old(layout, 'mask', 'stim_sound_LS')
            _, _, chans_idx = sort_onsets(data_orig, time_range=(1, 1.5))
        elif cond == "post_image": # 1 s - 1.5s
            data_orig = load_stats_old(layout, 'mask', 'stim_image_LS')
            _, _, chans_idx = sort_onsets(data_orig, time_range=(1, 1.5)) 
        elif cond == "post_text": # 1 s - 1.5 s
            data_orig = load_stats_old(layout, 'mask', 'stim_text_LS') 
            _, _, chans_idx = sort_onsets(data_orig, time_range=(1,1.5)) 
        elif cond == 'post_visual': # 1s - 1.5s
            data_orig = load_stats_old(layout, 'mask', 'stim_visual_LS')
            _, _, chans_idx = sort_onsets(data_orig, time_range=(1,1.5))
        elif cond == "pre_go": # -1 - 0
            data_orig = load_stats_old(layout, 'mask', 'go')
            _, _, chans_idx = sort_onsets(data_orig, time_range=(-1, 0))
        else:
            if 'resp' in cond:
                time_range = (-0.5, 0.5)
            else:
                time_range = False
            data_orig = load_stats_old(layout, 'mask', cond)
            _, _, chans_idx = sort_onsets(data_orig, time_range=time_range)
        
        all_sig[cond] = chans_idx
        logging.debug(f"Cond: {cond}, Data_orig Length:{len(data_orig)}, Chans_idx Length: {len(chans_idx)}")
    os.makedirs(directory, exist_ok=True)
    #Save sig indices
    save_path = os.path.join(directory, 'sig_indices.pkl')
    if not append:
        with open(save_path, 'wb') as f:
            pickle.dump(all_sig, f)
    else:
        with open(save_path, 'rb') as f:
            existing_dict = pickle.load(f)
        existing_dict.update(all_sig)
        with open(save_path, 'wb') as f:
            pickle.dump(existing_dict, f)
    
    # save data_orig
    data_path = os.path.join(directory, 'data_orig.pkl')
    data_dict = data_orig.to_dict()
    with open(data_path, 'wb') as f:
        pickle.dump(data_dict, f)


def load_stats_old(layout, stat_type, cond, contrast: str = 'start', avg = True, exclude: list=[], include=None):
    '''Loads ALL patient stats files into a Labeled Array to be used for data analysis
    
    Args:
        - exclude is a list of subjects to exclude from the analysis. Defaults to an empty list
            - by default excludes BAD_PATIENTS from config from the analysis. excludes is to just
                exclude even more

        - cond is condition to load. If combining data from multiple conditions, can be passed as a list
        - contrast is for when I run time_perm stats comparing across conditions 
            instead of just comparing to baseline
    Returns:
        - data (LabeledArray): (chans x time x mask)
            - should be same size REGARDLESS OF CONDITION
            - indices should be same too
    '''
    import os
    import numpy as np
    import mne
    from ieeg.arrays.label import LabeledArray
    if 'resp' in cond and 'JL' in cond:
        return
    logging.info(f"Loading {stat_type} for {cond} || contrast: {contrast}, exclude: {exclude}")
    
    # get naming convention
    suffix = stat_type
    if stat_type == "power" or stat_type == "zscore" or stat_type == "percent":
        suffix += "-epo.fif"
    else:
        suffix += "-ave.fif"
    
    # pull correct function to read data
    match stat_type:
        case "zscore":
            fif_read = lambda f: mne.read_epochs(f, False, preload=True)
        case "power":
            fif_read = lambda f: mne.read_epochs(f, False, preload=True)
        case 'percent':
            fif_read = lambda f: mne.read_epochs(f, False, preload=True)
        case "significance":
            fif_read = mne.read_evokeds
        case "pval":
            fif_read = mne.read_evokeds
        case "mask":
            fif_read = mne.read_evokeds

    # get list of subjects to pull data from excluding bad patients (in config file)
    if include is not None:
        subjects = include
    else:
        subjects = layout.get(return_type='id', target="subject")
        subjects = [s for s in subjects if s not in config.BAD_PATIENTS and s not in exclude]
    
    chans = []
    data_lst = []
    valid_subs = []

    stats_dir = os.path.join(layout.root, "derivatives", "stats")
    for i, sub in enumerate(subjects):
        # read in .fif stats file
        sub_stats_dir = os.path.join(stats_dir, sub, f'{cond}_v_{contrast}_{suffix}')
        valid_subs.append(sub)
        try:
            sub_dataset = fif_read(sub_stats_dir)
        except FileNotFoundError:
            sub_stats_dir = os.path.join(stats_dir, sub, f'{cond}_{suffix}')
            sub_dataset = fif_read(sub_stats_dir)
        

        # format correctly depending on stat type
        match stat_type:
            case "zscore":
                sub_data_epo = sub_dataset._data
                if avg:
                    sub_data = np.mean(sub_data_epo, axis=0)
                else:
                    sub_data = sub_data_epo
                sub_chans = sub_dataset.ch_names
                if i == 0:
                    times = sub_dataset.times
                
                #logging.info(f"sub: {sub}, sub_chans{len(sub_chans)},sub_dat:{sub_data.shape}")
            case "power":
                pass
            case "pval":
                pass
            case 'percent':
                sub_data_epo = sub_dataset._data
                sub_data = np.mean(sub_data_epo, axis=0)
                for dat in sub_data:
                    if np.isnan(dat).any():
                        pass #logging.info(f"NaN in data for {sub} {cond}")
                sub_chans = sub_dataset.ch_names
                if i == 0:
                    times = sub_dataset.times
            case "mask":
                # data should already have bad channels removed
                sub_data = sub_dataset[0].data # mask data (0s and 1s depending on if cluster is significant)

                sub_chans = sub_dataset[0].ch_names # channel names corresponding to mask data

                # # replace channel names that are wrong - do this later. Don't seem to need it rn
                # sub_chans = [replace_value(ch) for ch in sub_chans]
                # sub_chans = [ch for ch in sub_chans if ch is not None]
                if i == 0:
                    # grab time info just once
                    times = sub_dataset[0].times

        del sub_dataset # for extra mem

        # logging.info("{}: sub_data shape: {}, time dim: {}, num_chans: {}".format(sub, sub_data.shape, times.shape, len(sub_chans)))

        good_chans = [f"{sub} {ch}" for ch in sub_chans] # format as string: "sub chan"

        data_lst.append(sub_data)
        chans.extend(good_chans)

        #logging.info("Data_list: {}, data shape: {}, chans: {}".format(len(data_lst), data_lst[i].shape, len(chans)))

    # create outer data structures
    data_raw = np.concatenate(data_lst, axis=0) # remove nesting
    labels = [chans, times] # create labels. data is data_raw
    data = LabeledArray(data_raw, labels)
    return data


def get_reader_suffix(stat_type):
    suffix = stat_type
    if stat_type == "power" or stat_type == "zscore" or stat_type == "percent":
        suffix += "-epo.fif"
    else:
        suffix += "-ave.fif"
    match stat_type:
        case "zscore":
            fif_read = lambda f: mne.read_epochs(f, False, preload=True)
        case "power":
            fif_read = lambda f: mne.read_epochs(f, False, preload=True)
        case 'percent':
            fif_read = lambda f: mne.read_epochs(f, False, preload=True)
        case "significance":
            fif_read = mne.read_evokeds
        case "pval":
            fif_read = mne.read_evokeds
        case "mask":
            fif_read = mne.read_evokeds
    return fif_read, suffix


def load_sub_cond_h5(root, sub, cond, stat_type, t, avg=True, **kwargs):
    """
    Load data for one subject and one condition from HDF5 into dict form.
    """
    import numpy as np
    from collections import OrderedDict
    import h5py

    out_cond = OrderedDict()
    stats_dir = os.path.join(root, "derivatives", "stats", sub)
    h5_file = os.path.join(stats_dir, f"{sub}_gamma_perm.h5")

    with h5py.File(h5_file, "r") as f:
        times = np.array(f[cond]["times"][:])
        data = np.array(f[cond][stat_type][:])
        ch_names = np.array([ch.decode('utf-8') for ch in f[cond]['ch_names'][:] if ch.decode('utf-8') != 'Trigger'])

        events = np.array(f[cond]['events'][:])
        event_ids = np.array(f[cond]['event_ids'][:])
        event_labels = np.array([el.decode('utf-8') for el in f[cond]['event_labels'][:]])

    t_idx_start = np.searchsorted(times, t[0], side='left')
    t_idx_end = np.searchsorted(times, t[1], side='right')
    times_crop = times[t_idx_start:t_idx_end]
    if data.ndim == 3:
        data_crop = data[:, :, t_idx_start:t_idx_end]
    elif data.ndim == 2:
        data_crop = data[:, t_idx_start:t_idx_end]
    else:
        raise ValueError(f"Unexpected data shape: {data.shape}")

    if data.ndim == 3:
        if avg:
            data_crop = np.nanmean(data_crop, axis=0)  # Average over trials
    
            for i, ch in enumerate(ch_names):
                out_cond[ch] = data_crop[i]
        else:
            for ev_id, ev_label in zip(event_ids, event_labels):
                ev = ev_label.split('/')[1]
                ev = ev.split('.')[0]
                out_cond.setdefault(ev, OrderedDict())
                for i, ch in enumerate(ch_names):
                    try:
                        # Find the indices corresponding to this event ID
                        trial_idx = np.where(events == ev_id)[0]
                        out_cond[ev].setdefault(ch, {})
                        out_cond[ev][ch] = data_crop[trial_idx, i, :]
                    except IndexError:
                        raise IndexError(f"Mismatch in sub={sub}, cond={cond}, ev={ev_label}, "
                                        f"data_crop.shape={data_crop.shape}"
                                        f"data_crop = {data_crop}, ev_mask = {ev_mask}")

    elif data.ndim == 2:
        for i, ch in enumerate(ch_names):
            out_cond[ch] = data_crop[i]

    return sub, cond, out_cond, times_crop


def load_sub_cond(root, sub, cond, stat_type, t, avg=True, contrast: str = 'start'): 
    from collections import OrderedDict
    

    fif_read, suffix = get_reader_suffix(stat_type)

    out_cond = OrderedDict()
    stats_dir = os.path.join(root, "derivatives", "stats")
    sub_stats_dir = os.path.join(stats_dir, sub, f'{cond}_v_{contrast}_{suffix}')
    try:
        epoch = fif_read(sub_stats_dir)
    except FileNotFoundError:
        sub_stats_dir = os.path.join(stats_dir, sub, f'{cond}_{suffix}')
        epoch = fif_read(sub_stats_dir)
    tmin, tmax = t[0], t[1]
    # print(f"TMIN AND TMAX = {tmin},{tmax}")
    # print(f"STAT TYPE: {stat_type}")
    match stat_type:
        case 'zscore':
            # from Decode import get_times
            ep_times = epoch.times
            t_idx_start = np.searchsorted(ep_times, tmin, side='left')
            t_idx_end = np.searchsorted(ep_times, tmax)
            times = ep_times[t_idx_start:t_idx_end]
            print(f"From {times[0]} to {times[-1]} seconds")
            data = epoch._data[..., t_idx_start:t_idx_end]
            if avg:
                data = np.mean(data, axis=0)
        case 'mask':
            epoch = epoch[0]  # grab first Evoked object
            times = epoch.times
            t_idx_start = np.searchsorted(times, tmin, side='left')
            t_idx_end = np.searchsorted(times, tmax)
            times = times[t_idx_start:t_idx_end]
            print(f"From {times[0]} to {times[-1]} seconds")
            data = epoch.data[:, t_idx_start:t_idx_end]

    time_labels = [float(f"{v:.2f}") for v in times]

    for i, ch in enumerate(epoch.ch_names):
        if stat_type == 'zscore':
            if avg:
                out_cond[ch] = data[i]
            else: # trial by trial
                for ev, id in epoch.event_id.items():
                    ev = ev.split('/')[1]
                    ev = ev.split('.')[0]
                    out_cond.setdefault(ev, {}).setdefault(ch, {}) # Making a dictionary where event (apple/duck/etc) is outer -> channels -> trials
                    out_cond[ev][ch] = data[epoch.events[:, 2] == id, i]

        elif stat_type == 'mask':
            out_cond[ch] = data[i]

    out_cond['__times__'] = time_labels
    return sub, cond, out_cond


def load_dict_h5(root, subjects, conds, to_load, timing, **kwargs):
    from itertools import product
    from joblib import Parallel, delayed
    from collections import OrderedDict
    from tqdm import tqdm
    out = OrderedDict()
    times_dict = OrderedDict()  # <- store one times axis per condition
    combos = product(subjects, conds)
    kwargs.setdefault("n_jobs", 1)
    kwargs.setdefault("backend", "loky")

    proc = Parallel(**kwargs)(
        delayed(load_sub_cond_h5)(root, subject, cond, to_load, timing, **kwargs)
        for subject, cond in combos
    )
    for subject, cond, result, times in tqdm(
        proc,
        total=len(subjects) * len(conds),
        desc=f"(n_jobs={kwargs['n_jobs']}) Loading {to_load}",
        unit="files"
    ):
        if result is not None:
            out.setdefault(subject, OrderedDict())[cond] = result
            times_dict[cond] = times  # one per condition (will overwrite if same cond across subjects)

    return out, times_dict


def load_dict(root, subjects, conds, to_load, timing, **kwargs):
    '''
    Usage:
        ep = ('Stimulus/image/ListenSpeak', 'Stimulus/text/ListenSpeak', 'Stimulus/sound/ListenSpeak')
        epochs, t, names = zip(*(ph.zip_epochs(ep)))

        zscore = load_dict(subjects, names, 'zscore')
        mask = load_dict(subjects, names, 'mask')
    
    Args:
        subjects (list): list of subjects from subjects = layout.get(return_type='id', target="subject")
        conds (list): names of conditions, if using epochs, t, names = zip(*(ph.zip_epochs(ep))), pass in names
    
    Returns:
        out (dictionary): structure depends on input but it'll output something split by subjects/channels/trials(if applicable)/condition(if applicable)
            check the structure before playing around.

    '''
    from itertools import product
    from joblib import Parallel, delayed
    from tqdm import tqdm
    from collections import OrderedDict

    out = OrderedDict()
    combos = product([root], subjects, conds, [to_load], [timing])

    # joblib settings with some defaults
    kwargs.setdefault("n_jobs", 1) # cpu_count())
    kwargs.setdefault("return_as", "generator")
    kwargs.setdefault("backend", "loky")
    kwargs.setdefault("verbose", 0)

    proc = Parallel(**kwargs)(delayed(load_sub_cond)(
        root, subject, cond, data_type,times) for root, subject, cond, data_type, times in combos)
    for subject, cond, result in tqdm(
            proc,
            total=len(subjects) * len(conds),
            desc=f"(n_jobs={kwargs['n_jobs']}) Loading {to_load}",
            unit="files"):
        if result is not None:
            out.setdefault(subject, OrderedDict())[cond] = result

    return out


def load_arr(root, subjects, conds, to_load, timing, **kwargs):
    ''' Handles Loading in the dictionary and returns a labeledarray of the data requested
    '''
    from ieeg.arrays.label import LabeledArray, combine
    dat = load_dict(root, subjects, conds, to_load, timing, **kwargs)
    any_sub = next(iter(dat.values()))
    any_cond = next(iter(any_sub.values()))
    time_axis = any_cond['__times__']
    print(f"Times: ({np.min(time_axis):.2f} - {np.max(time_axis):.2f})")

    # remove time axis
    for subj in dat:
        for cond in dat[subj]:
            dat[subj][cond].pop('__times__', None)
    dat = combine(dat, [0, 2])
    
    data = LabeledArray.from_dict(dat)

    data.labels = (data.labels[0], data.labels[1], np.round(time_axis, 2))
    return data


def load_arr_h5(root, subjects, conds, to_load, timing, **kwargs):
    ''' Handles Loading in the dictionary and returns a labeledarray of the data requested
    '''
    from ieeg.arrays.label import LabeledArray, combine
    dat, times = load_dict_h5(root, subjects, conds, to_load, timing, **kwargs)
    avg = kwargs.get('avg', True)
    time_axis = next(iter(times.values()))
    if not avg:
        dat = combine(dat, [0, 3])
    else:
        dat = combine(dat, [0, 2])

    if to_load == 'mask':
        data = LabeledArray.from_dict({c: {s: a.astype(float) for s, a in subs.items()} for c, subs in dat.items()})
    else:
        data = LabeledArray.from_dict(dat)
    data.labels = data.labels[:-1] + [time_axis]
    return data


def sort_onsets(data_inp, time_range: bool = False, wide_win: bool = False):
    '''Select channels with significant mask within a time range (time_range)

    Args:
        data_inp (LabeledArray) chans x time x mask
        time_range (bool or tuple):
            - by default False: use whole window
            - if tuple is passed, tuple should be the times to use
    Returns:
        # (MAYBE REMOVE) data_out: LabeledArray (chans x time x mask)
            - where for each subject at each time point the value is the mask value
            - sorted according to sorted_idx
        sorted_idx: indices of data_out sorted
        chans_all_idx: set of indices significant in this condition given a time_range

    '''
    import numpy as np
    from ieeg.calc.mat import LabeledArray

    times = data_inp.labels[1]
    times = np.array([float(i) for i in times])

    chans = data_inp.labels[0] # all channels (haven't checked for significance yet)
    data = data_inp.__array__() # data mask, array is in chans x time format


    data_s = []
    chans_s = []
    chans_idx = []
    chans_all_idx = set()
    onsets_s = []

    if not time_range:
        # if time_range not specified, use everything after timepoint 0
        if wide_win:
            idx = np.where(times >= 0)[0]
        else:
            idx = np.where((times >= 0) & (times <= 0.5))[0]
    else:
        # use timepoints in the range specified by time_range
        idx = np.where((times >= time_range[0]) & (times <= time_range[1]))[0]
        times_check = times[idx]
        logging.info("Using times: {}".format(time_range))

    for ch_idx, ch_name in enumerate(chans):
        # ch_idx is index in chans (from 0 to 1650 for stim_sound)
        # ch_name is string of "sub chan" format
        ch_data = data[ch_idx]
        # if ANY timepoint the time range is signficant (cluster corrected) add it to sig chans
        if np.any(ch_data[idx] == 1):
            # get onset, onset is index in time array where first significant cluster is located
            onset = np.where(ch_data[idx] == 1)[0][0]
            data_s.append(ch_data)
            chans_s.append(ch_name)
            chans_idx.append(ch_idx)
            chans_all_idx.add(ch_idx)
            onsets_s.append(onset)
            #onsets[ch_name] = onset
        
    data_s = np.array(data_s)
    sorted_idx = np.argsort(np.array(onsets_s))
    # sort all data based on onsets
    data_s_sorted = data_s[sorted_idx]
    chans_s_sorted = [chans_s[i] for i in sorted_idx]
    # onsets_s_sorted = [onsets_s[i] for i in sorted_idx]

    labels = [chans_s_sorted, times]
    data_out = LabeledArray(data_s_sorted, labels) # chans x time x mask
    # so, data_out is a structure where for each subject at each time point the value is the mask value
    return data_out, sorted_idx, chans_all_idx


# def make_venns_SM(root, sig, name):
#     import matplotlib.pyplot as plt
#     # from matplotlib_venn import venn2
#     #### Venns
#     venn_path = os.path.join(root, 'derivatives', 'grouped', 'venns')
#     os.makedirs(venn_path, exist_ok=True)
#     sound_counts = len(sig['sound_SM_AV'])
#     vis_counts = len(sig['visual_SM_AV'])
#     common_counts = len(sig['SM_common_AV'])
#     fig, ax = plt.subplots(figsize=(10,10))

#     venn = venn2(
#         subsets={'10': sound_counts, '01': vis_counts, '11': common_counts},
#         set_labels=('Auditory SM', 'Visual SM', 'Common')
#     )
#     # Set colors
#     val = 1
#     venn.get_patch_by_id('10').set_color(get_color('sound'))
#     venn.get_patch_by_id('11').set_color(get_color('sensorimotor'))
#     venn.get_patch_by_id('01').set_color(get_color('visual'))

#     # Adjust alpha
#     for patch in venn.patches:
#         if patch:
#             patch.set_alpha(0.8)

#     # Make set labels larger, bold, and matching colors
#     venn.set_labels[0].set_fontsize(30)
#     venn.set_labels[0].set_fontweight("bold")
#     venn.set_labels[0].set_color(get_color('sound'))

#     venn.set_labels[1].set_fontsize(30)
#     venn.set_labels[1].set_fontweight("bold")
#     venn.set_labels[1].set_color(get_color('visual'))
#     for i, label in enumerate(venn.subset_labels):
#         if label:
#             if i == 0:
#                 label.set_color('white')
#             else:
#                 label.set_color('black')
#             label.set_fontsize(30)
#             label.set_fontweight("bold")
#     fig.savefig(os.path.join(venn_path, f'SM_venn_{name}.png'), bbox_inches='tight')




def get_sig(data_inp, time_range=None):
    '''

    data_inp: from LabeledArray, chans x time x mask
        for example, if mask is a LabeledArray of 6 (conditions) x 4587 (chans) x 301 (time), pass in mask[condition] for a LabeledArray of chans x time
    '''
    import numpy as np
    from ieeg.arrays.label import LabeledArray

    times = np.array([float(t) for t in data_inp.labels[1]])
    chans = data_inp.labels[0]

    if time_range is None:
        t_idx = np.arange(len(times))
    else:
        t_idx = np.where((times >= time_range[0]) & (times <= time_range[1]))[0]
    
    arr = data_inp.__array__()  # channels x times
    sig_chans = set()

    for ch_idx, ch_name in enumerate(chans):
        if np.any(arr[ch_idx, t_idx] == 1):
            sig_chans.add(ch_idx)
    return sig_chans


def get_sig_dict(data, combos):
    all_sig = {}
    for cond, time_range, sig_name, in combos:
        arr = data[cond]
        sig_ch = get_sig(arr, time_range=time_range)
        all_sig[sig_name] = sig_ch
        print(f"Cond: {cond}, Time_range: {time_range}, Num_sig_chans: {len(sig_ch)}")

    return all_sig


def save_sig(all_sig, save_path):
    import json
    import os
    '''Saves dictionary of significant electrodes to a json file'''
    serializable = {k: list(v) for k, v in all_sig.items()}

    with open(save_path, 'w') as f:
        json.dump(serializable, f, indent=2)
    print(f"Saved {len(serializable.keys())} significant indices to {save_path}")


def get_unique_subs(chans):
    '''Returns number of unique subjects in the dataset

    Args:
        data (LabeledArray) chans x time x mask
    Returns:
        number of unique subjects in dataset
    '''
    import numpy as np
    from ieeg.calc.mat import LabeledArray
    subjs = [sub[0] for sub in chans.split()]
    unique = set(subjs)
    return unique


def plot_onsets(layout, data_inp, cond):
    import os
    import numpy as np
    import matplotlib.pyplot as plt

    times = data_inp.labels[1]
    times = np.array([float(i) for i in times])

    chans = data_inp.labels[0] # all channels
    data = data_inp.__array__() # data mask, array is in chans x time format

    num_chans = len(chans)
    num_times = len(times)
    ch_gap = max(1, num_chans//20)
    time_gap = max(1, num_times//10)

    plt.figure(figsize=(15, 15))
    fig, ax = plt.subplots()
    ax.imshow(data, cmap="Reds")
    uniq = len(get_unique_subs(chans))
    ax.set_title(f"{cond}: {len(chans)} Sig channels from {uniq} subjects")

    chan_names = chans[::ch_gap]
    ax.set_yticks(range(0,len(chan_names)*ch_gap,ch_gap))
    ax.set_yticklabels(chan_names)

    time_stamps = [round(t, 3) for t in times[::time_gap]]
    ax.set_xticks(range(0,len(time_stamps)*time_gap,time_gap))
    ax.set_xticklabels(time_stamps)

    try:
        zero_time_index = np.where(times == 0)[0][0]
        ax.axvline(x=zero_time_index, color='black', linestyle='--', linewidth=1)
    except Exception as e:
        print('no zero time found')


    save_path = os.path.join(layout.root, "derivatives", "grouped", "onsets")
    if not os.path.exists(save_path):
        os.makedirs(save_path)

    file_dir = os.path.join(save_path, f'{cond}_onsets.png')
    fig.savefig(file_dir)


def format_chans(labels, skip1=False, skip2=True, split_on=''):
    '''Format for plot_on_average is a list of subs
    and a list of lists of channel names. This function:
     - takes a list of strings (labels) of the significant electrodes 
     - trims the '00' from the sub id ('D0077' -> 'D77')
     - checks if the channel name is valid (sometimes they don't exist in patient's electrode localization)
     - creates a list of the subjects to be returned    
        - to be used as first argument in plot_on_average
     - creates a list of lists of channel names
        - to be used as the picks= argument in plot_on_average
        - first element in list is list of electrodes for first sub, etc
    '''
    from collections import defaultdict
    sub_channels = defaultdict(list)

    for lab in labels:
        id, ch = lab.split(split_on)
        if skip1 and '107' in id:
            continue
        sub = 'D' + id[1:].lstrip('0') # fixing formatting in subid
        chan = replace_value(id, ch, skip=skip2) # Sometimes channels not named correctly
        if not skip1 and '107' in sub:
            sub = sub + 'B'
        if not skip1 and '139' in sub:
            sub = sub + 'A'
        if chan is not None:
            formatted = sub + '-' + chan
            sub_channels[sub].append(formatted)
    
    subs = list(sub_channels.keys())
    chan_names = [sub_channels[sub] for sub in subs]
    chan_names = [ch for sublist in chan_names for ch in sublist]
    return subs, chan_names


def plot_brain(data, idx_set, cond_col, fig=None, label_each=None, axis=0, size=0.25, alpha=0.3, split_on='-'):
    '''Plots electrodes on brains
    Args:
        data (LabeledArray): ALL channels, not just significant ones. This is what idx_set indexes into
        idx_set (set): Set of significant electrodes. Indices correspond to large
                dataset (LabeledArray) that holds ALL electrodes
        cond_col (tuple): rgb color for electrodes eg. (0,0,0) = black, (1,1,1)=white
        fig (Brain): figure to plot on - this is how to plot electrodes from dif
                conditions on top of one another

    Returns:
        fig (Brain): brain plot with electrodes. Can be passed into plot_brain
                again to plot electrodes from a different condition on top
    '''
    from ieeg.viz.mri import plot_on_average
    idx_list = list(idx_set)
    labels = data.labels[axis][idx_list]
    subs, chans = format_chans(labels, skip2=True, split_on=split_on)

    logging.info(f"Subs: {subs}\n\nChans: {chans}")
    
    if fig is not None: # can pass in a figure to plot electrodes on top of
        plot_on_average_AM(subs, picks=chans, fig=fig, hemi='both', color=cond_col, size=size, transparency=alpha, label_every=label_each, rm_wm=True)
    else:
        try:
            fig = plot_on_average_AM(subs, picks=chans, hemi='both', color=cond_col, size=size, transparency=alpha, label_every=label_each, rm_wm=True)
        except TypeError:
            fig = plot_on_average_AM(subs, picks=chans, hemi='rh', color=cond_col, size=size, transparency=alpha, label_every=label_each, rm_wm=True)
    return fig


def prep_brains(sigs, picks, rm_wm=False, subj_dir=None, title=None):
    from ieeg.viz.mri import get_sub_dir, plot_subj, subject_to_info, pick_no_wm, gen_labels, _group_channels
    from ieeg.viz.mri import force2frame
    import pandas as pd
    
    subj_dir = get_sub_dir(subj_dir)

    if isinstance(sigs, Iterable):
        sigs = {get_sub_AM(v): v for v in sigs}
    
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

    all_coords = []
    for subj, new in sigs.items():

        to_fsaverage = mne.read_talxfm(subj, subj_dir)
        trans = mne.transforms.Transform(fro='head', to='mri',
                                            trans=to_fsaverage['trans'])
        
        pick_gen = (p.split('-') for p in picks)
        these_picks = [p[1] for p in pick_gen if p[0] == subj]

        if rm_wm:
            these_picks = pick_no_wm(these_picks, gen_labels(
                new, subj, subj_dir, picks=new.ch_names))

        if len(these_picks) == 0:
            continue

        info = new

        if title is not None:
            mne.viz.set_3d_title(fig, title, size=40)
        if these_picks is None:
            these_picks = info.ch_names
        if isinstance(these_picks[0], str):
            these_picks = mne.pick_channels(info.ch_names, these_picks)

        info: mne.Info = mne.pick_info(info, these_picks)

        montage = info.get_montage()
        force2frame(montage, trans.from_str)
        montage.apply_trans(trans)
        pos_m = montage.get_positions()['ch_pos']
        cord_df = pd.DataFrame(pos_m).T
        cord_df.columns = ['x', 'y', 'z']
        cord_df[['x','y','z']] *= 1000
        # add subject column
        cord_df['subject'] = subj

        all_coords.append(cord_df)

    return pd.concat(all_coords, ignore_index=True)


def plot_brain_nanlin(all_coords, cond_col, fig=None, label_each=None, axis=0, size=0.25, alpha=0.3, split_on='-', cm=1):# Pial version - speak_hga
    from IPython.display import display
    from PIL import Image
    import numpy as np
    import pyvista as pv
    import matplotlib.pyplot as plt
    from mne.viz import Brain
    from scipy.spatial import cKDTree
    import matplotlib.colors as mcolors

    from ieeg.viz.mri import get_sub_dir
    recon_dir = get_sub_dir(None)

    # 创建Brain对象 - pial surface
    lh_brain = Brain(
        "fsaverage", subjects_dir=recon_dir, surf="pial",
        hemi="lh", background="white", show=False,
        cortex=(0.9, 0.9, 0.9), alpha=0.4, size=(600*cm, 600*cm)
    )
    rh_brain = Brain(
        "fsaverage", subjects_dir=recon_dir, surf="pial",
        hemi="rh", background="white", show=False,
        cortex=(0.9, 0.9, 0.9), alpha=0.4, size=(600*cm, 600*cm)
    )

    cord = all_coords[['x', 'y', 'z']].values
    # hga_values = speak_hga['peak_HGA'].values

    mask_lh = cord[:, 0] < 0
    mask_rh = cord[:, 0] > 0

    # # 设置 colormap 和归一化
    cmap = cond_col
    # vmin, vmax = 0, np.percentile(hga_values, 95)
    # norm = mcolors.Normalize(vmin=vmin, vmax=vmax)

    # 点大小映射参数
    # size_min, size_max = 10, 30
    size=1

    # def hga_to_size(hga, vmin, vmax, size_min, size_max):
    #     normalized = np.clip((hga - vmin) / (vmax - vmin), 0, 1)
    #     return size_min + normalized * (size_max - size_min)

    # 加载 pial 表面数据
    lh_pial_path = f"{recon_dir}/fsaverage/surf/lh.pial"
    lh_coords_pial, _ = mne.read_surface(lh_pial_path)
    lh_tree = cKDTree(lh_coords_pial)

    rh_pial_path = f"{recon_dir}/fsaverage/surf/rh.pial"
    rh_coords_pial, _ = mne.read_surface(rh_pial_path)
    rh_tree = cKDTree(rh_coords_pial)

    # def add_electrodes_with_size(brain, coords, hga_vals, cmap, norm, size_min, size_max):
    #     for i in range(len(coords)):
    #         pt = coords[i:i+1]
    #         hga = hga_vals[i]
    #         color = cmap(norm(hga))[:3]
    #         size = hga_to_size(hga, vmin, vmax, size_min, size_max)
            
    #         cloud = pv.PolyData(pt)
    #         brain._renderer.plotter.add_mesh(
    #             cloud,
    #             render_points_as_spheres=True,
    #             point_size=size,
    #             color=color,
    #             lighting=False,
    #             smooth_shading=False,
    #             opacity=1,
    #         )

    def add_electrodes_without_size(brain, coords, size):
        for i in range(len(coords)):
            pt = coords[i:i+1]
            # hga = hga_vals[i]
            # color = cmap(norm(hga))[:3]
            # size = hga_to_size(hga, vmin, vmax, size_min, size_max)
            
            cloud = pv.PolyData(pt)
            brain._renderer.plotter.add_mesh(
                cloud,
                render_points_as_spheres=True,
                point_size=size,
                color=cond_col,
                lighting=False,
                smooth_shading=False,
                opacity=1,
            )

    # 处理左半球电极 - 投影到 pial 表面
    if mask_lh.any():
        lh_cord = cord[mask_lh]
        # lh_hga = hga_values[mask_lh]
        _, lh_indices = lh_tree.query(lh_cord)
        lh_cord_on_pial = lh_coords_pial[lh_indices]
        
        print(f"左半球: {len(lh_cord)} 电极 (pial)")
        add_electrodes_without_size(lh_brain, lh_cord_on_pial, size)

    # 处理右半球电极 - 投影到 pial 表面
    if mask_rh.any():
        rh_cord = cord[mask_rh]
        # rh_hga = hga_values[mask_rh]
        _, rh_indices = rh_tree.query(rh_cord)
        rh_cord_on_pial = rh_coords_pial[rh_indices]
        
        print(f"右半球: {len(rh_cord)} 电极 (pial)")
        add_electrodes_without_size(rh_brain, rh_cord_on_pial, size)

    for brain in (lh_brain, rh_brain):
        brain.show_view(view="lateral", distance=400)
        brain._renderer.plotter.window_size = [1400, 1400]

    # 绘图
    fig, axes = plt.subplots(1, 2, figsize=(16*cm, 8*cm))
    axes[0].imshow(lh_brain.screenshot(mode="rgb"))
    axes[0].axis("off")

    axes[1].imshow(rh_brain.screenshot(mode="rgb"))
    axes[1].axis("off")

    lh_brain.close()
    rh_brain.close()

    # plt.savefig('../figs/papers/fig1/fig1_HGA_productiononly_production.png', dpi=300, bbox_inches='tight')
    plt.tight_layout()
    plt.show()


def save_brain_plots(layout, fig, cond, directory=None):
    ''' Save 3 views of brain plot
    '''
    import os

    if type(layout) is str:
        root = layout
    else:
        root = layout.root
    save_dir = os.path.join(root, 'derivatives', 'grouped')
    if directory is not None:
        save_dir = os.path.join(save_dir, directory, cond)
    else:
        save_dir = os.path.join(save_dir, 'brain', cond)
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    fig.show_view("lateral", hemi='lh')
    fig.save_image(os.path.join(save_dir, f'{cond}_lh.png'))

    fig.show_view("lateral", hemi='rh')
    fig.save_image(os.path.join(save_dir, f'{cond}_rh.png'))

    fig.show_view("dorsal")
    fig.save_image(os.path.join(save_dir, f'{cond}_dorsal.png'))

    fig.close()


def plot_wave(data_epo, sig_idx, cond, color, line_style=None, 
             fig=None, title=None, ylim=None, xlim=None, plot_individual=False, 
             font_s=10, location='upper right'):
    ''' Function plots the mean waveform (plus SEM shading) for a specific condition using only the significant electrodes
    If plot_individual=True, also plots each channel's trace.
    data_epo is already z-scored (already baseline corrected - subtracting mean of baseline period then dividing by standard deviation of baseline)
             - so, not baseline correcting again in plotting
             - data is z-scored relative to the -0.5 to 0 second baseline before start cue
    
    line_style (str): to plot line as dotted or dashed, optional

    fig (figure): optionally plot on the same figure
    '''
        
    import numpy as np
    import matplotlib.pyplot as plt
    import os

    if fig is None:
        fig, ax = plt.subplots(figsize=(10,4))
    else:
        ax = plt.gca()

    times = data_epo.labels[1]
    times = [float(i) for i in times]

    chans = data_epo.labels[0]
    data = data_epo.__array__()

    # select significant channels
    data_selected = np.full(np.shape(data), np.nan)
    for i in sig_idx:
        data_selected[i] = data[i]
    outliers = []
    # Plot individual traces if requested
    if plot_individual:
        sig_idx = list(sig_idx)
        cmap = plt.get_cmap('tab20', len(sig_idx))
        for idx, i in enumerate(sig_idx):
            trace = data[i]
            # Only label if above threshold (if threshold is set)
            label_threshold=2.5
            if label_threshold is not None and np.nanmax(trace) > label_threshold:
                outliers.append(i)
                label = f"{chans[i]}"
            else:
                label = None
            ax.plot(
                times, trace,
                color=cmap(idx),
                alpha=0.7,
                linewidth=1,
                label=label
            )

    # compute mean and SEM
    mean_wave = np.nanmean(data_selected, axis=0)
    sem_wave = np.nanstd(data_selected, axis=0) / np.sqrt(np.sum(~np.isnan(data_selected), axis=0))

    tick_labels = [t for t in times if t % 0.25 == 0]

    # Plot mean and SEM
    ax.plot(times, mean_wave, label=cond + " - " + str(len(sig_idx)) + " electrodes", color=color, linestyle=line_style, linewidth=2)
    if not plot_individual:
        ax.fill_between(times, mean_wave - sem_wave, mean_wave + sem_wave, color=color, alpha=0.1)

    ax.set_xlabel('Time (s)')
    ax.set_xticks(tick_labels)
    ax.axvline(x=0, color='k', linestyle='--', linewidth=1)
    ax.set_ylabel('Z-scored High Gamma Power')
    ax.legend(fontsize=font_s, loc=location)

    # Remove top and right spines
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['bottom'].set_linewidth(1)
    ax.spines['left'].set_linewidth(1)

    if title:
        ax.set_title(title)

    if ylim:
        ax.set_ylim(ylim)
        #ax.set_ylim((-0.1, 1.75))
    
    if xlim:
        ax.set_xlim(xlim)

    if len(outliers) != 0:
        return fig, outliers
    return fig


def get_ylim(epo_list, sig):
    ''' Get y-limits for plotting waveforms based on the data in epo1 and epo_2
    '''
    import numpy as np
    min_val = None
    max_val = None
    for i, epo in enumerate(epo_list):
        dat = epo.__array__()
        curr_sig = sig[i]
        selected = np.full(np.shape(dat), np.nan)
        for k in curr_sig:
            selected[k] = dat[k]
        mean = np.nanmean(selected, axis=0)
        curr_min = np.nanmin(mean)
        curr_max = np.nanmax(mean)
        if i == 0:
            min_val = curr_min
            max_val = curr_max
            continue
        if curr_min < min_val:
            min_val = curr_min
        if curr_max > max_val:
            max_val = curr_max
        
    # Set y-limits to be 10% above and below the min and max
    ylim = (min_val - 0.1 * abs(min_val), max_val + 0.1 * abs(max_val))
    return ylim


def save_wave(layout, fig, cond, directory=None):
    ''' save wave plot '''
    import os
    if type(layout) is str:
        root = layout
    else:
        root = layout.root
    save_dir = os.path.join(root, 'derivatives', 'grouped')
    if directory is not None:
        save_dir = os.path.join(save_dir, directory)
    else:
        save_dir = os.path.join(save_dir, 'traces')
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    cond_path = os.path.join(save_dir, f"{cond}_trace.png")
    fig.savefig(cond_path, bbox_inches='tight')


def chs2atlas(chans_all, atlas='.BN_atlas', path_dir=None, spl='-'):
    ''' Convert channel names to atlas names (Adapted from Baishen)
    Args:
        chans_all (list?): list of channel names
    '''
    import pandas as pd
    from ieeg.viz.mri import subject_to_info, gen_labels
    import os

    subjs_s, chans = format_chans(chans_all, skip2=False, split_on=spl)
    print(subjs_s, chans)
    ch_labels = dict()
    for sub in subjs_s:
        if '107' in sub:
            sub = 'D107B'
        info_i = subject_to_info(sub, subjects_dir=path_dir)
        try:
            ch_labels_k = gen_labels(info_i, sub, atlas=atlas, subj_dir=path_dir) # not all my patients have this
            for key, value in ch_labels_k.items():
                ch_labels[f'{sub}-{key}'] = value
        except FileNotFoundError as e:
            print(f"File not found for subject {sub}: {e}")
            continue
    
    ch_labels_roi = dict()
    ch_labels_clean = dict()


    if 'BN' in atlas: 
        df = pd.read_csv('C:\\Users\\akm87\\Documents\\github\\coganlab_PictureNaming\\Preprocessing\\utils\\atlas.csv')
        # df = pd.read_csv('/Users/areti/Documents/Duke/CoganLab/coganlab_PictureNaming/Preprocessing/utils/atlas.csv')
        mapping_dict = {}
        for index, row in df.iterrows():
            key = str(row['Anatomical and modified Cyto-architectonic descriptions']).split(',')[0]
            value = str(row['Left and Right Hemisphere']).split('_')[0]
            mapping_dict[key] = value
        mapping_dict['TE1.0/TE1.2'] = 'STG'
        # My Logic
        for ch in chans:
            try:
                label = ch_labels[ch]
                ch_labels_clean[ch] = label
            except KeyError as e:
                print(ch)
                ch_labels_clean[ch] = 'N/A'
            
            try:
                label = ch_labels[ch]
                ch_labels_roi[ch] = mapping_dict[label.split("_")[0]]
            except KeyError as e:
                print(ch)
                ch_labels_roi[ch] = 'unkown'
    if 'a2009s' in atlas:
        for i, ch in enumerate(chans): # looping through significant channels instead
            try:
                ch_labels_clean[ch] = ch_labels[ch]
                # for now, just make roi = clean
                ch_labels_roi[i] = (ch, ch_labels[ch])
            except KeyError as e:
                ch_labels_clean[ch] = 'unknown'
                ch_labels_roi[i]  = (ch, 'unknown')

    return ch_labels_roi,ch_labels_clean


def count_rois(ch_labels_roi, picks):
    ''' Create a histogram of channel counts per ROI
    Args:
        ch_labels_roi (dict): dictionary of channel names to ROIs
        picks (list): list of channel names to plot
        color (tuple): RGB color for the histogram bars
    '''
    import numpy as np

    keys = list(ch_labels_roi)

    selected_labels=[]
    for i in picks:
        selected_labels.append(ch_labels_roi[keys[i]])

    roi_counts = {}
    for i, value in enumerate(selected_labels):
        curr_roi = value
        if curr_roi in roi_counts:
            roi_counts[curr_roi] += 1
        else:
            roi_counts[curr_roi] = 1
    
    return roi_counts


def plot_hist(layout, roi_counts, color, cond, directory=None):
    import matplotlib.pyplot as plt
    import os
    save_dir = os.path.join(layout.root, 'derivatives', 'grouped', 'histograms')

    if directory is not None:
        save_dir = os.path.join(save_dir, directory)
    os.makedirs(save_dir, exist_ok=True)

    save_path = os.path.join(save_dir, f'{cond}_histogram.png')
    plt.figure(figsize=(15, 6))
    # Sort the values by their count in descending order
    sorted_values = sorted(roi_counts.items(), key=lambda x: x[1], reverse=True)
    x_labels = [item[0] for item in sorted_values]
    y_counts = [item[1] for item in sorted_values]
    # Create the bar plot
    bars = plt.bar([item[0] for item in sorted_values], [item[1] for item in sorted_values],color=color)
    plt.xlabel('BN Atlas labels', fontsize=10)
    plt.ylabel('Number of Electrodes', fontsize=10)
    plt.xticks(fontsize=15, rotation=45, ha='right')
    plt.yticks(fontsize=10)

    # Annotate counts on top of bars
    for bar, count in zip(bars, y_counts):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            str(count),
            ha='center',
            va='bottom',
            fontsize=8
        )
    plt.title(f'Electrode Counts per ROI for {cond}', fontsize=20)
    plt.tight_layout()

    plt.savefig(save_path, dpi=300)
    plt.close()


def spatial_dynamics(layout, sig, epo, sig_conds, epo_conds, pre_artic_window, stat_type):
    '''Get spatial dynamics for conditions in conds, then plot on brains

    Args:
        layout (BIDSLayout): BIDSLayout object
        sig (LabeledArray): significant channels
        epo (LabeledArray): z-scored data
        conds (list): list of conditions to plot
        pre_artic_window (tuple): time window to use for plotting
    '''
    import numpy as np
    from ieeg.viz.mri import plot_on_average
    for i in range(0, len(sig_conds)):
        zscore_epo = epo[epo_conds[i]]
        sig_idx = sig[sig_conds[i]]
        times = np.array([float(t) for t in zscore_epo.labels[1]])
        wind = np.where((times >= pre_artic_window[0]) & (times <= pre_artic_window[1]))[0]


        all_z_scores = []
        zscore_mapping = {}
        electrode_colors = []
        # extract z-scores for significant channels
        for idx in sig_idx:
            z_val = np.mean(zscore_epo.__array__()[idx, wind])
            if not np.isnan(z_val):
                all_z_scores.append(z_val)
            else:
                #logging.append("NaN zscore for channel {}, idx: {}".format(zscore_epo.labels[0][idx], idx))
                print("NaN zscore for channel {}, idx: {}".format(zscore_epo.labels[0][idx], idx))
        
        min_z = np.min(all_z_scores)
        max_z = np.max(all_z_scores)
        logging.info(f"stat_type: {stat_type} cond: {sig_conds[i]} min z: {min_z}, max z: {max_z}")

        import matplotlib.pyplot as plt # Import for colormaps
        import matplotlib.colors as mcolors # Import for normalization
        colors = [(0.7, 0.7, 0.7), (0.5, 0.2, 0.7), (0.2, 0.1, 0.3)] # Light Grey -> Medium Purple -> Dark Purple
        cmap_name = 'CustomPurpleGradient'
        custom_cmap = mcolors.LinearSegmentedColormap.from_list(cmap_name, colors)
        
        norm = mcolors.Normalize(vmin=min_z, vmax=max_z)
        #scalar_map = plt.cm.ScalarMappable(norm=norm, cmap=custom_cmap)
        scalar_map = plt.cm.ScalarMappable(norm=norm, cmap=plt.cm.Blues)

        for idx in sig_idx:
            lab = zscore_epo.labels[0][idx]
            z_val = np.mean(zscore_epo.__array__()[idx, wind])
            if not np.isnan(z_val):
                zscore_mapping[lab] = z_val
                electrode_colors.append(scalar_map.to_rgba(z_val)[0:3])
            else:
                #logging.append("NaN zscore for channel {}, idx: {}".format(zscore_epo.labels[0][idx], idx))
                print("NaN zscore for channel {}, idx: {}".format(zscore_epo.labels[0][idx], idx))

        # Get the list of all electrode IDs from the significant set (original labels)
        og_labels = [zscore_epo.labels[0][idx] for idx in sig_idx]
        
        # Format these labels for plot_on_average using your `format_chans`
        #    This also reorders and filters based on your `replace_value` and 'D00107' exclusion
        subs, chans = format_chans(og_labels)

        brain_fig = plot_on_average(subs, picks=chans, hemi='both', color=electrode_colors,
                                          size=0.25, transparency=0.3)
        if stat_type == 'zscore':
            name = sig_conds[i] + "_avg_HG_zscore"
        elif stat_type == 'percent':
            name = sig_conds[i] + "_avg_HG_percent"
        save_brain_plots(layout, brain_fig, name, directory='spatial_dynamics')
        

def manual_muscle_chan_removal(data_orig, sig, mode=None):
    remove = set()
    if mode is None:
        return
    
    if mode == 'all':
        for i, chan in enumerate(data_orig.labels[0]):
            ch = chan.split()[1]
            if ('ltmm' in ch.lower() or 
                'ltp' in ch.lower() or 
                'ltam' in ch.lower() or
                'ltpi' in ch.lower() or
                'rtmm' in ch.lower() or
                'rtp' in ch.lower() or
                'rtam' in ch.lower() or
                'rtpi' in ch.lower() or
                'roam' in ch.lower() and '86' in chan.split()[0] or
                'ropm' in ch.lower() and '86' in chan.split()[0] or
                'ltas' in ch.lower() and '123' in chan.split()[0] or
                'ltms' in ch.lower() and '123' in chan.split()[0] or
                'lai1' in ch.lower() or
                'lai2' in ch.lower() or
                'lai3' in ch.lower() or 
                'rip' in ch.lower() or
                'rpi' in ch.lower() or       
                'rai1' in ch.lower() or
                'rai2' in ch.lower() or
                'rai3' in ch.lower() or
                'lai4' in ch.lower() or
                'lai5' in ch.lower() or
                'lai6' in ch.lower() or 
                'rai4' in ch.lower() or
                'rai5' in ch.lower() or
                'rai6' in ch.lower() 
                ):
                print(f"removing {chan}")
                remove.add(i)
    elif mode=='some':
        for i, chan in enumerate(data_orig.labels[0]):
                ch = chan.split()[1]
                sub = chan.split()[0]
                if ('ltmm' in ch.lower() and ('93' in sub or '96' in sub)  or
                    'ltam' in ch.lower() and ('93' in sub or '96' in sub)
                    ):
                    print(f"removing {chan}")
                    remove.add(i)        
    print(remove)
    for cond in sig.keys():
        sig[cond] = sig[cond] - remove
    
    return sig


import mne
import numpy as np
from ieeg import PathLike, Signal
from mne.viz import Brain
from ieeg.viz import parula
from collections.abc import Iterable
import matplotlib 


def get_sub_AM(inst: Signal | mne.Info | str) -> str:
    # If it's a Signal object, get its info
    if isinstance(inst, Signal):
        inst = inst.info

    # If it's already a string
    if isinstance(inst, str):
        # Special case for 107
        if inst == "107" or inst == "107B" or inst == "D107B":
            return "D107B"
        if inst == "139" or inst == "139A" or inst == "D139A":
            return "D139A"
        # Otherwise keep old behavior
        return f"{inst[0]}{int(inst[1:])}"
    

    # Otherwise assume it's an info dict
    out_str = inst['subject_info']['his_id'][4:]  # extract patient part
    # Special case for 107
    if out_str == "107" or out_str == "107B" or out_str == "D107":
        return "D107B"
    out_str = inst['subject_info']['his_id'][4:]  # extract patient part
    # Special case for 107
    if out_str == "139" or out_str == "139A" or out_str == "D139":
        return "D139A"

    # Old functionality: keep letters + digits
    return out_str[0] + str(int("".join(s for s in out_str if s.isdigit())))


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
    if isinstance(sigs, Iterable):
        sigs = {get_sub_AM(v): v for v in sigs}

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
        # elif len(color) == len(picks):
        #     this_color = [color[picks.index(subj + '-' + p)]
        #                   for p in these_picks]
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


def remove_A1(data_inp, ch_labels_roi, sig):
    # get the indices of stg electrodes
    subjs_s, chans = format_chans(data_inp.labels[0], skip2=False)
    a1 = []
    # get all STG electrodes
    for i, ch in enumerate(chans):
        try:
            label = ch_labels_roi[ch]
            if 'STG' in label:
                a1.append(i)
        except KeyError as e:
            print(ch)
    
    # remove from sig
    sig_no_a1 = {}
    for key in sig.keys():
        sig_no_a1[key] = sig[key] - set(a1)

    return sig_no_a1        



if __name__ == '__main__':
    import preproc_helpers as ph
    # root = 'C:\\Users\\akm87\\Box\\CoganLab\\BIDS-1.3_PictureNaming\\BIDS'
    root = '/hpc/home/akm87/workspace/BIDS-1.3_PictureNaming/BIDS'
    subjects = ['D0077', 'D0079', 'D0081', 'D0084', 'D0085', 'D0086', 'D0088', 'D0090', 'D0093', 'D0094', 'D0096', 'D0100', 'D0101', 'D0102', 'D0105', 'D0106', 'D0107', 'D0108', 'D0119', 'D0121', 'D0122', 'D0123', 'D0125']
    ep = ('Stimulus/sound/ListenSpeak', 'Stimulus/visual/ListenSpeak')

    epochs, t, names = zip(*(ph.zip_epochs(ep)))

    # zscore = load_dict(root, subjects, names, 'zscore', timing=(-0.5, 1), n_jobs=-1)

    # sub, cond, out_cond = load_sub_cond(root, 'D0077', 'stim_sound_LS', 'zscore', t=(-0.5, 1))
    # sub, cond, out_cond = load_sub_cond(root, 'D0077', 'stim_sound_LS', 'mask')
    # sub, cond, out_cond, times_crop = load_sub_cond_h5(root, 'D0077', 'stim_sound_LS', 'zscore', t=(-0.5, 1), avg=False)
    # sub, cond, out_cond, times_crop = load_sub_cond_h5(root, 'D0077', 'stim_sound_LS', 'zscore', t=(-0.5, 1), avg=True)
    # sub, cond, out_cond, times_crop = load_sub_cond_h5(root, 'D0077', 'stim_sound_LS', 'mask', t=(-0.5, 1))
    # data = load_arr_h5(root, subjects, ['stim_sound_LS'], 'zscore', (-0.5, 1.5), avg=False, n_jobs=-1)
    data = load_arr_h5(root, subjects, ['stim_sound_LS'], 'mask', (-0.5, 1.5), n_jobs=-1)
    print(data.labels)
    print(data.shape)
    print('pause')