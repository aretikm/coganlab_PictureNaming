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
    

def get_color(cond, value=None):
    ''' Return the color corresponding to cond with value determining the gradient shade
    
    gradient from 0 to 1, 0 being lightest (white), 1 being darkest (pure shade)

    Args:
        cond (str): 'sound', 'image', 'text', etc
        value (float): float between 0 and 1, determines gradient shade

    Returns:
        tuple: RGB color as a tuple of floats from 0 to 1
    '''
    from matplotlib.colors import to_rgba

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
        'motor': to_rgba('sienna'), #(0, 0.48, 1), # blue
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


def get_rois(data, ch_labels_roi, save_path):
    import json
    import os
    # save_path = os.path.join(root, 'derivatives', 'stats', 'group', 'sig_indices_rois.json')
    roi_dict = {roi: [] for roi in np.unique(list(ch_labels_roi.values()))}

    
    chans = data.labels[0]

    for i, ch in enumerate(chans):
        roi = ch_labels_roi.get(ch, 'unknown')
        roi_dict[roi].append(i)

    # for i, (ch, roi) in enumerate(ch_labels_roi.items()):
    #     roi_dict[roi].append(i)
    with open(save_path, 'w') as f:
        json.dump(roi_dict, f, indent=2)
    print(f"Saved {len(roi_dict.keys())} significant indices to {save_path}")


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
    if skip and x == 'LLeSL11' and '134' in id:
        logging.info(f"removing {x}")
        return None
    if skip and x == 'LTPI10' and '138' in id:
        logging.info(f"removing {x}")
        return None
    # if skip and x[0:3] == 'LIA':
    #     logging.info(f"removing {x}")
    #     return None
    return x


def get_unique_subs(chans):
    '''Returns number of unique subjects in the dataset

    Args:
        data (LabeledArray) chans x time x mask
    Returns:
        number of unique subjects in dataset
    '''
    import numpy as np
    subjs = [sub[0] for sub in chans.split()]
    unique = set(subjs)
    return unique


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


def chs2atlas(root, data, recon_dir=None, radius_mm=3, thresh=0.3,
              atlas='.a2009s'):
    import pandas as pd
    chans = data.labels[0]
    subs = get_unique_subs(chans)

    if 'BN' in atlas: 
        df = pd.read_csv('C:\\Users\\akm87\\Documents\\github\\coganlab_PictureNaming\\Preprocessing\\utils\\atlas.csv')
        mapping_dict = {}
        for index, row in df.iterrows():
            key = str(row['Anatomical and modified Cyto-architectonic descriptions']).split(',')[0]
            value = str(row['Left and Right Hemisphere']).split('_')[0]
            mapping_dict[key] = value
        mapping_dict['TE1.0/TE1.2'] = 'STG'
    elif 'a2009s' in atlas:
        df = pd.read_csv('C:\\Users\\akm87\\Documents\\github\\coganlab_PictureNaming\\Preprocessing\\utils\\a2009s.csv')
        mapping_dict = dict(zip(df['atlas_label'], df['gross_label']))

    ch_labels = {}
    unknowns=[]
    ch_labels_roi = {}
    for sub in subs:
        print(f'Processing {sub}...')
        labels, _ = process_sub(root,
                                sub,
                                radius_mm=radius_mm, 
                                thresh=thresh, 
                                sub_dir=recon_dir)
        
        for i, ch in enumerate(chans):
            if not sub in ch:
                continue
            
            chan = ch.split('-')[-1]
            label = labels.get(chan, 'Unknown')

            ch_labels[ch] = label

            try:
                if 'BN' in atlas:
                    ch_labels_roi[ch] = mapping_dict[label.split('_')[0]]
                else:
                    ch_labels_roi[ch] = mapping_dict[label]
            except KeyError as e:
                unknowns.append((ch, label))
                ch_labels_roi[ch] = 'unknown'
    
    
    return ch_labels, ch_labels_roi, unknowns


def chs2atlas_old(chans_all, atlas='.BN_atlas', path_dir=None, spl='-'):
    ''' 
    Old version, doesn't take into account the fact that the first label could be 
    white matter but there is a 30% or greater overlap with another actual ROI.

    Convert channel names to atlas names (Adapted from Baishen)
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
        mapping_dict = {}
        for index, row in df.iterrows():
            key = str(row['Anatomical and modified Cyto-architectonic descriptions']).split(',')[0]
            value = str(row['Left and Right Hemisphere']).split('_')[0]
            mapping_dict[key] = value
        mapping_dict['TE1.0/TE1.2'] = 'STG'
    elif 'a2009s' in atlas:
        df = pd.read_csv('C:\\Users\\akm87\\Documents\\github\\coganlab_PictureNaming\\Preprocessing\\utils\\a2009s.csv')
        mapping_dict = dict(zip(df['atlas_label'], df['gross_label']))


    # My Logic
    count = 0
    unknowns=[]
    for ch in chans:
        try:
            label = ch_labels[ch]
            ch_labels_clean[ch] = label
            if 'BN' in atlas:
                ch_labels_roi[ch] = mapping_dict[label.split('_')[0]]
            else:
                ch_labels_roi[ch] = mapping_dict[label]
        except KeyError as e:
            unknowns.append((ch, label))
            ch_labels_clean[ch] = 'N/A'
            ch_labels_roi[ch] = 'unknown'
        

    return ch_labels_roi,ch_labels_clean, unknowns


def count_rois(data,ch_labels_roi, picks):
    ''' Create a histogram of channel counts per ROI
    Args:
        ch_labels_roi (dict): dictionary of channel names to ROIs
        picks (list): list of channel names to plot
        color (tuple): RGB color for the histogram bars
    '''
    import numpy as np
    all_chans = data.labels[0]
    keys = list(ch_labels_roi)

    selected_labels=[]
    for i in picks:
        chan_select = all_chans[i] 
        selected_labels.append(ch_labels_roi[chan_select])

    roi_counts = {}
    for i, value in enumerate(selected_labels):
        curr_roi = value
        if curr_roi in roi_counts:
            roi_counts[curr_roi] += 1
        else:
            roi_counts[curr_roi] = 1
    
    return roi_counts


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
        if '107' in inst:
            return "D107B"
        if '139' in inst:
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


def remove_wm_old(data, sigs):
    from ieeg.viz.mri import subject_to_info, gen_labels

    bad_words = ('Unknown', 'unknown', 'hypointensities', 'White-Matter')

    # get indices of wm electrodes
    chans = data.labels[0]
    subjs_s, chans = format_chans(chans, skip2=False, split_on=('-'))
    print(subjs_s, chans)
    ch_labels = dict()
    for sub in subjs_s:
        if '107' in sub:
            sub = 'D107B'
        if '139' in sub:
            sub = 'D139A'
        info_i = subject_to_info(sub, subjects_dir=None)
        try:
            ch_labels_k = gen_labels(info_i, sub, atlas='.a2009s', subj_dir=None) # not all my patients have this
            for key, value in ch_labels_k.items():
                ch_labels[f'{sub}-{key}'] = value
        except FileNotFoundError as e:
            print(f"File not found for subject {sub}: {e}")
            continue
    
    wm = []
    for i, ch in enumerate(chans):
        try:
            label = ch_labels[ch]
            if any(w in label for w in bad_words):
                # print(i, ch)
                wm.append(i)
        except KeyError as e:
            print('Channel not found in labels')

    # remove them from all sigs
    new_sigs = {}
    for key, s in sigs.items():
        print(f"{key}: {len(s) - len(s-set(wm))} removed")
        new_sigs[key] = s - set(wm)
    
    return new_sigs


def load_coords(root, sub):
    from mne_bids import BIDSPath
    import pandas as pd

    elec_path = BIDSPath(
        root=os.path.join(root, 'derivatives', 'clean'),
        subject=sub,
        suffix='electrodes',
        extension='.tsv',
        datatype='ieeg'
    ).match()[0]

    df = pd.read_csv(elec_path, sep='\t')
    df = df.dropna(subset=['x','y','z'])

    return df[['name', 'x', 'y', 'z']]


def parcellate_coords_sphere(df_coords, atlas_data, id_to_name, thresh=0.3, radius_mm=10):
    results = {}
    fractions = {}

    r_vox = int(np.ceil(radius_mm))
    bad_words = ('Unknown', 'unknown', 'hypointensities', 'White-Matter')

    for _, row in df_coords.iterrows():
        name = row['name']
        ras = np.array([row['x'], row['y'], row['z']], float)

        # --- unit fix ---
        if np.max(np.abs(ras)) < 10:
            ras *= 1000

        # --- RAS → voxel ---
        i = int(np.round(128 - ras[0]))
        j = int(np.round(128 - ras[2]))
        k = int(126 + np.round(ras[1]))

        i = np.clip(i, 0, atlas_data.shape[0]-1)
        j = np.clip(j, 0, atlas_data.shape[1]-1)
        k = np.clip(k, 0, atlas_data.shape[2]-1)

        center_id = int(atlas_data[i, j, k])
        center_name = id_to_name.get(center_id, str(center_id))

        # --- define sphere bounds ---
        i0, i1 = max(i-r_vox, 0), min(i+r_vox, atlas_data.shape[0]-1)
        j0, j1 = max(j-r_vox, 0), min(j+r_vox, atlas_data.shape[1]-1)
        k0, k1 = max(k-r_vox, 0), min(k+r_vox, atlas_data.shape[2]-1)

        ii, jj, kk = np.mgrid[i0:i1+1, j0:j1+1, k0:k1+1]
        dist = np.sqrt((ii-i)**2 + (jj-j)**2 + (kk-k)**2)
        mask = dist <= radius_mm

        sphere_vals = atlas_data[i0:i1+1, j0:j1+1, k0:k1+1][mask].astype(int)

        # --- edge case ---
        if sphere_vals.size == 0:
            results[name] = center_name
            fractions[name] = 1.0
            continue

        vals, counts = np.unique(sphere_vals, return_counts=True)
        order = np.argsort(-counts)

        # --- pick_label logic ---
        percent_thresh = thresh
        center_is_bad = any(b in center_name for b in bad_words)

        if not center_is_bad:
            final = center_name
            frac = np.sum(sphere_vals == center_id) / len(sphere_vals)
        else:
            final = None
            frac = 0.0

            for idx in order:
                lid = int(vals[idx])
                lname = id_to_name.get(lid, str(lid))
                lfrac = counts[idx] / len(sphere_vals)

                if not any(b in lname for b in bad_words) and lfrac > percent_thresh:
                    final = lname
                    frac = lfrac
                    break

            if final is None:
                final = center_name
                frac = np.sum(sphere_vals == center_id) / len(sphere_vals)

        results[name] = final
        fractions[name] = frac

    return results, fractions


def process_sub(root, sub, radius_mm=3, thresh=0.3, sub_dir=None):
    from ieeg.viz.mri import get_sub_dir
    import nibabel as nib
    
    directory ='C:\\Users\\akm87\\Documents\\github\\coganlab_PictureNaming'
    utils = os.path.join(directory, 'Preprocessing', 'utils')

    subj_dir = get_sub_dir(sub_dir)

    sub_form = get_sub_AM(sub)
    coords = load_coords(root, sub)
    atlas_path = os.path.join(subj_dir, sub_form, 'mri', 'aparc.a2009s+aseg.mgz')
    atlas = nib.load(atlas_path)
    atlas_data = atlas.get_fdata().astype(int)

    lutpath = os.path.join(utils, 'FreesurferColorLUT.txt')
    id_to_name = {}
    with open(lutpath) as f:
        for line in f:
            if line.strip() and not line.startswith('#'):
                parts = line.split()
                if parts[0].isdigit():
                    id_to_name[int(parts[0])] = parts[1]

    labels, fractions = parcellate_coords_sphere(
        coords,
        atlas_data,
        id_to_name,
        thresh=thresh,
        radius_mm=radius_mm
    )
    return labels, fractions


def remove_wm(root, data, sigs, recon_dir=None, radius_mm=3, thresh=0.3):
    bad_words = ('Unknown', 'unknown', 'hypointensities', 'White-Matter')

    chans = data.labels[0]
    subs = get_unique_subs(chans)
    wm = []
    print(chans)
   
    for sub in subs:
        print(f'Processing {sub}...')
        labels, _ = process_sub(root,
                                sub,
                                radius_mm=radius_mm, 
                                thresh=thresh, 
                                sub_dir=recon_dir)

        for i, ch in enumerate(chans):
            if not sub in ch:
                continue
            
            chan = ch.split('-')[-1]
            label = labels.get(chan, 'Unknown')
            
            if any(w in label for w in bad_words):
                wm.append(i)

    wm = set(wm)

    new_sigs = {}
    for key, s in sigs.items():
        removed = len(set(s) & wm)
        print(f'{key}: Removing {removed} channels due to white matter labels')
        new_sigs[key] = set(s) - wm

    return new_sigs 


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


def get_conjunctions_oldest(sig):
    '''This function does conjunctions to keep this more organized and returns sig

    '''
    all_elecs = set()
    for key in sig.keys():
        if type(sig[key]) is not set:
            sig[key] = set(sig[key])
        all_elecs |= sig[key]
    sig['all_elecs'] = all_elecs
    ##### STIMS #####
    sig['stim_sound'] = sig['stim_sound_LS']
    sig['stim_image'] = sig['stim_image_LS']
    sig['stim_text'] = sig['stim_text_LS']
    sig['stim_visual'] = sig['stim_visual_LS']

    ##### SENSORIMOTOR #####
    sig['pre_artic'] = sig['post_go'] & sig['pre_resp'] # pre articulation. period after go cue and before response onset
    sig['sound_SM'] = sig['stim_sound_LS'] & sig['pre_artic'] # sound sensorimotor
    sig['image_SM'] = sig['stim_image_LS'] & sig['pre_artic'] # image sensorimotor
    sig['text_SM'] = sig['stim_text_LS'] & sig['pre_artic'] # text sensorimotor
    sig['visual_SM'] = sig['stim_visual_LS'] & sig['pre_artic'] # visual sensorimotor, where visual is text and image

    ##### SENSORY #####
    sig['sensory_sound'] = (sig['stim_sound_LS'] & sig['stim_sound_JL']) - sig['sound_SM']
    sig['sensory_image'] = (sig['stim_image_LS'] & sig['stim_image_JL']) - sig['image_SM']
    sig['sensory_text'] = (sig['stim_text_LS'] & sig['stim_text_JL']) - sig['text_SM']
    sig['sensory_visual'] = (sig['stim_visual_LS'] & sig['stim_visual_JL']) - sig['visual_SM']

    #### MOTOR ####
    sig['motor_sound'] = sig['resp_sound_LS'] - sig['stim_sound'] - sig['stim_text']
    sig['motor_image'] = sig['resp_image_LS'] - sig['stim_image'] - sig['stim_sound'] - sig['stim_text']
    sig['motor_text'] = sig['resp_text_LS'] - sig['stim_text'] - sig['stim_sound']
    sig['motor_visual'] = sig['resp_visual_LS'] - sig['stim_visual'] - sig['stim_sound'] - sig['stim_text']

    #### TRIAL ####
    sig['sound_trial'] = sig['stim_sound_LS'] & sig['resp_sound_LS']
    sig['image_trial'] = sig['stim_image_LS'] & sig['resp_image_LS']
    sig['text_trial'] = sig['stim_text_LS'] & sig['resp_text_LS']
    sig['visual_trial'] = sig['stim_visual_LS'] & sig['resp_visual_LS']

    #### DELAY ####
    sig['sound_delay'] = sig['post_aud'] & sig['pre_go']
    sig['image_delay'] = sig['post_image'] & sig['pre_go']
    sig['text_delay'] = sig['post_text'] & sig['pre_go']
    sig['visual_delay'] = sig['post_visual'] & sig['pre_go']


    #### UNIQUES #### (SET -)
    # STIM #
    sig['stim_sound_AIT'] = sig['stim_sound_LS'].difference(sig['stim_image_LS'], sig['stim_text_LS'])
    sig['stim_image_AIT'] = sig['stim_image_LS'].difference(sig['stim_sound_LS'], sig['stim_text_LS'])
    sig['stim_text_AIT'] = sig['stim_text_LS'].difference(sig['stim_sound_LS'], sig['stim_image_LS'])
    
    # SENSORIMOTOR #
    sig['sound_SM_AIT'] = sig['sound_SM'].difference(sig['image_SM'], sig['text_SM'])
    sig['image_SM_AIT'] = sig['image_SM'].difference(sig['sound_SM'], sig['text_SM'])
    sig['text_SM_AIT'] = sig['text_SM'].difference(sig['sound_SM'], sig['image_SM'])

    sig['visual_SM_AV'] = sig['visual_SM'].difference(sig['sound_SM'])
    sig['sound_SM_AV'] = sig['sound_SM'].difference(sig['visual_SM'])

    # MOTOR # 
    sig['sound_motor_AIT'] = sig['motor_sound'].difference(sig['motor_image'], sig['motor_text'])
    sig['image_motor_AIT'] = sig['motor_image'].difference(sig['motor_sound'], sig['motor_text'])
    sig['text_motor_AIT'] = sig['motor_text'].difference(sig['motor_sound'], sig['motor_image'])

    sig['sound_motor_AV'] = sig['motor_sound'].difference(sig['motor_visual'])
    sig['visual_motor_AV'] = sig['motor_visual'].difference(sig['motor_sound'])

    # TRIAL #
    sig['sound_trial_AIT'] = sig['sound_trial'].difference(sig['image_trial'], sig['text_trial'])
    sig['image_trial_AIT'] = sig['image_trial'].difference(sig['sound_trial'], sig['text_trial'])
    sig['text_trial_AIT'] = sig['text_trial'].difference(sig['sound_trial'], sig['image_trial'])

    sig['sound_trial_AV'] = sig['sound_trial'].difference(sig['visual_trial'])
    sig['visual_trial_AV'] = sig['visual_trial'].difference(sig['sound_trial'])

    # DELAY #
    sig['sound_delay_AIT'] = sig['sound_delay'].difference(sig['image_delay'], sig['text_delay'])
    sig['image_delay_AIT'] = sig['image_delay'].difference(sig['sound_delay'], sig['text_delay'])
    sig['text_delay_AIT'] = sig['text_delay'].difference(sig['sound_delay'], sig['image_delay'])

    sig['sound_delay_AV'] = sig['sound_delay'].difference(sig['visual_delay'])
    sig['visual_delay_AV'] = sig['visual_delay'].difference(sig['sound_delay'])

    #### COMMONS #### (SET &)
    sig['SM_common_AV'] = sig['sound_SM'] & sig['visual_SM']
    sig['SM_common_AIT'] = sig['sound_SM'] & sig['text_SM'] & sig['image_SM']

    sig['motor_common_AV'] = sig['motor_sound'] & sig['motor_visual']
    sig['motor_common_AIT'] = sig['motor_sound'] & sig['motor_image'] & sig['motor_text']

    sig['resp_common_AIT'] = sig['resp_sound_LS'] & sig['resp_image_LS'] & sig['resp_text_LS']
    sig['resp_common_AV'] = sig['resp_sound_LS'] & sig['resp_visual_LS']

    sig['delay_common_AIT'] = sig['sound_delay'] & sig['image_delay'] & sig['text_delay']
    sig['delay_common_AV'] = sig['sound_delay'] & sig['visual_delay']

    #### ALLS #### (SET |)
    sig['SM_all_AV'] = sig['sound_SM'] | sig['visual_SM']
    sig['SM_all_AIT'] = sig['sound_SM'] | sig['image_SM'] | sig['text_SM']

    sig['motor_all_AV'] = sig['motor_sound'] | sig['motor_visual']
    sig['motor_all_AIT'] = sig['motor_sound'] | sig['motor_text'] | sig['motor_image']

    sig['delay_all_AIT'] = sig['sound_delay'] | sig['image_delay'] | sig['text_delay']
    sig['delay_all_AV'] = sig['sound_delay'] | sig['visual_delay']


    #### DELAY COMPARISONS ####
    # not split by common and unique
    sig['delay_SM_sound'] = sig['sound_delay'] & sig['sound_SM']
    sig['delay_motor_sound'] = sig['sound_delay'] & sig['motor_sound']
    sig['delay_sensory_sound'] = sig['sound_delay'] & sig['sensory_sound']
    sig['delay_sound_only'] = sig['sound_delay'].difference(sig['delay_SM_sound'], sig['delay_motor_sound'], sig['delay_sensory_sound'])


    sig['delay_SM_image'] = sig['image_delay'] & sig['image_SM']
    sig['delay_motor_image'] = sig['image_delay'] & sig['motor_image']
    sig['delay_sensory_image'] = sig['image_delay'] & sig['sensory_image']
    sig['delay_image_only'] = sig['image_delay'].difference(sig['delay_SM_image'], sig['delay_motor_image'], sig['delay_sensory_image'])

    sig['delay_SM_text'] = sig['text_delay'] & sig['text_SM']
    sig['delay_motor_text'] = sig['text_delay'] & sig['motor_text']
    sig['delay_sensory_text'] = sig['text_delay'] & sig['sensory_text']
    sig['delay_text_only'] = sig['text_delay'].difference(sig['delay_SM_text'], sig['delay_motor_text'], sig['delay_sensory_text'])

    sig['delay_SM_visual'] = sig['visual_delay'] & sig['visual_SM']
    sig['delay_motor_visual'] = sig['visual_delay'] & sig['motor_visual']
    sig['delay_sensory_visual'] = sig['visual_delay'] & sig['sensory_visual']
    sig['delay_visual_only'] = sig['visual_delay'].difference(sig['delay_SM_visual'], sig['delay_motor_visual'], sig['delay_sensory_visual'])

    #split by common and unique
    sig['delay_SM_sound_A'] = sig['sound_delay'] & sig['sound_SM_AV']
    sig['delay_SM_common_A'] = sig['sound_delay'] & sig['SM_common_AV'] 
    sig['delay_sound_only_A'] = sig['sound_delay'].difference(sig['delay_SM_sound_A'], sig['delay_SM_common_A'], sig['delay_motor_sound'], sig['delay_sensory_sound'])

    sig['delay_SM_visual_V'] = sig['visual_delay'] & sig['visual_SM_AV']
    sig['delay_SM_common_V'] = sig['visual_delay'] & sig['SM_common_AV'] 
    sig['delay_visual_only_v'] = sig['visual_delay'].difference(sig['delay_SM_visual_V'], sig['delay_SM_common_V'], sig['delay_motor_visual'], sig['delay_sensory_visual'])
    
    sig['pre_motor_sound'] = sig['resp_sound_pre'] - sig['sensory_sound'] - sig['sensory_text']
    sig['pre_motor_image'] = sig['resp_image_pre'] - sig['sensory_image'] - sig['stim_text_LS'] - sig['sensory_sound']
    sig['pre_motor_text'] = sig['resp_text_pre'] - sig['sensory_text'] - sig['sensory_sound']

    sig['pre_motor_all'] = sig['pre_motor_sound'] | sig['pre_motor_image'] | sig['pre_motor_text']
    sig['pre_motor_common'] = sig['pre_motor_sound'] & sig['pre_motor_image'] & sig['pre_motor_text']

    return sig


def get_conjunctions_old(sig):
    '''This function does conjunctions to keep this more organized and returns sig

    '''
    all_elecs = set()
    for key in sig.keys():
        if type(sig[key]) is not set:
            sig[key] = set(sig[key])
        all_elecs |= sig[key]
    sig['all_elecs'] = all_elecs
    ##### STIMS #####
    sig['stim_sound'] = sig['stim_sound_LS']
    sig['stim_image'] = sig['stim_image_LS']
    sig['stim_text'] = sig['stim_text_LS']
    sig['stim_visual'] = sig['stim_visual_LS']

    ##### SENSORIMOTOR #####
    sig['pre_artic'] = sig['post_go'] & sig['pre_resp'] # pre articulation. (0,0.5) after go cue and (-0.5,0) before response onset
    sig['sound_SM'] = sig['stim_sound_LS'] & sig['pre_artic'] # sound sensorimotor, active during aud stimulus and pre_artic
    sig['image_SM'] = sig['stim_image_LS'] & sig['pre_artic'] # image sensorimotor, active during image stimulus and pre_artic
    sig['text_SM'] = sig['stim_text_LS'] & sig['pre_artic'] # text sensorimotor, active during text stimulus and pre_artic
    sig['visual_SM'] = sig['stim_visual_LS'] & sig['pre_artic'] # visual sensorimotor, where visual is text and image

    ##### SENSORY #####
    sig['sensory_sound'] = sig['stim_sound_LS'] - sig['sound_SM'] - sig['resp_sound_pre'] # active during sound stimulus but not before response in auditory trials
    sig['sensory_image'] = sig['stim_image_LS'] - sig['image_SM'] - sig['resp_image_pre'] # active during image stimulus but not before response in image trials
    sig['sensory_text'] = sig['stim_text_LS']  - sig['text_SM'] - sig['resp_text_pre'] # active during text stimulus but not before response in text trials
    sig['sensory_visual'] = sig['stim_visual_LS'] - sig['visual_SM'] #- sig['resp_visual_pre']

    #### MOTOR ####
    sig['motor_sound'] = sig['resp_sound_pre'] - sig['stim_sound'] - sig['stim_text'] - sig['stim_image'] - sig['stim_visual']# active before response in auditory trials but not during image, sound, or text stimulus
    sig['motor_image'] = sig['resp_image_pre'] - sig['stim_image'] - sig['stim_sound'] - sig['stim_text'] - sig['stim_visual']# active before response in image trials but not during image, sound, or text stimulus
    sig['motor_text'] = sig['resp_text_pre'] - sig['stim_text'] - sig['stim_sound'] - sig['stim_image'] - sig['stim_visual']# active before response in text trials but not during image, sound, or text stimulus
    sig['motor_visual'] = sig['resp_visual_pre'] - sig['stim_visual'] - sig['stim_sound'] - sig['stim_text'] - sig['stim_image']# active before response in visual trials but not during image, sound, or text stimulus

    #### TRIAL ####
    sig['sound_trial'] = sig['stim_sound_LS'] & sig['resp_sound_LS']
    sig['image_trial'] = sig['stim_image_LS'] & sig['resp_image_LS']
    sig['text_trial'] = sig['stim_text_LS'] & sig['resp_text_LS']
    sig['visual_trial'] = sig['stim_visual_LS'] & sig['resp_visual_LS']

    #### DELAY ####
    sig['sound_delay'] = sig['post_aud'] & sig['pre_go']
    sig['image_delay'] = sig['post_image'] & sig['pre_go']
    sig['text_delay'] = sig['post_text'] & sig['pre_go']
    sig['visual_delay'] = sig['post_visual'] & sig['pre_go']


    #### UNIQUES #### (SET -)
    # STIM #
    sig['stim_sound_AIT'] = sig['stim_sound_LS'].difference(sig['stim_image_LS'], sig['stim_text_LS'])
    sig['stim_image_AIT'] = sig['stim_image_LS'].difference(sig['stim_sound_LS'], sig['stim_text_LS'])
    sig['stim_text_AIT'] = sig['stim_text_LS'].difference(sig['stim_sound_LS'], sig['stim_image_LS'])

    # SENSORIMOTOR #
    sig['sound_SM_AIT'] = sig['sound_SM'].difference(sig['image_SM'], sig['text_SM'])
    sig['image_SM_AIT'] = sig['image_SM'].difference(sig['sound_SM'], sig['text_SM'])
    sig['text_SM_AIT'] = sig['text_SM'].difference(sig['sound_SM'], sig['image_SM'])

    sig['visual_SM_AV'] = sig['visual_SM'].difference(sig['sound_SM'])
    sig['sound_SM_AV'] = sig['sound_SM'].difference(sig['visual_SM'])

    # MOTOR # 
    sig['sound_motor_AIT'] = sig['motor_sound'].difference(sig['motor_image'], sig['motor_text'])
    sig['image_motor_AIT'] = sig['motor_image'].difference(sig['motor_sound'], sig['motor_text'])
    sig['text_motor_AIT'] = sig['motor_text'].difference(sig['motor_sound'], sig['motor_image'])

    sig['sound_motor_AV'] = sig['motor_sound'].difference(sig['motor_visual'])
    sig['visual_motor_AV'] = sig['motor_visual'].difference(sig['motor_sound'])

    # SENSORY #
    sig['sound_sensory_AIT'] = sig['sensory_sound'].difference(sig['sensory_image'], sig['sensory_text'])
    sig['image_sensory_AIT'] = sig['sensory_image'].difference(sig['sensory_sound'], sig['sensory_text'])
    sig['text_sensory_AIT'] = sig['sensory_text'].difference(sig['sensory_sound'], sig['sensory_image'])

    sig['visual_sensory_AV'] = sig['sensory_visual'].difference(sig['sensory_sound'])
    sig['sound_sensory_AV'] = sig['sensory_sound'].difference(sig['sensory_visual'])

    # TRIAL #
    sig['sound_trial_AIT'] = sig['sound_trial'].difference(sig['image_trial'], sig['text_trial'])
    sig['image_trial_AIT'] = sig['image_trial'].difference(sig['sound_trial'], sig['text_trial'])
    sig['text_trial_AIT'] = sig['text_trial'].difference(sig['sound_trial'], sig['image_trial'])

    sig['sound_trial_AV'] = sig['sound_trial'].difference(sig['visual_trial'])
    sig['visual_trial_AV'] = sig['visual_trial'].difference(sig['sound_trial'])

    # DELAY #
    sig['sound_delay_AIT'] = sig['sound_delay'].difference(sig['image_delay'], sig['text_delay'])
    sig['image_delay_AIT'] = sig['image_delay'].difference(sig['sound_delay'], sig['text_delay'])
    sig['text_delay_AIT'] = sig['text_delay'].difference(sig['sound_delay'], sig['image_delay'])

    sig['sound_delay_AV'] = sig['sound_delay'].difference(sig['visual_delay'])
    sig['visual_delay_AV'] = sig['visual_delay'].difference(sig['sound_delay'])

    #### COMMONS #### (SET &)
    sig['SM_common_AV'] = sig['sound_SM'] & sig['visual_SM']
    sig['SM_common_AIT'] = sig['sound_SM'] & sig['text_SM'] & sig['image_SM']

    sig['motor_common_AV'] = sig['motor_sound'] & sig['motor_visual']
    sig['motor_common_AIT'] = sig['motor_sound'] & sig['motor_image'] & sig['motor_text']

    sig['sensory_common_AV'] = sig['sensory_visual'] & sig['sensory_sound']
    sig['sensory_common_AIT'] = sig['sensory_sound'] & sig['sensory_image'] & sig['sensory_text']

    sig['resp_common_AIT'] = sig['resp_sound_LS'] & sig['resp_image_LS'] & sig['resp_text_LS']
    sig['resp_common_AV'] = sig['resp_sound_LS'] & sig['resp_visual_LS']

    sig['delay_common_AIT'] = sig['sound_delay'] & sig['image_delay'] & sig['text_delay']
    sig['delay_common_AV'] = sig['sound_delay'] & sig['visual_delay']

    #### ALLS #### (SET |)
    sig['SM_all_AV'] = sig['sound_SM'] | sig['visual_SM']
    sig['SM_all_AIT'] = sig['sound_SM'] | sig['image_SM'] | sig['text_SM']

    sig['motor_all_AV'] = sig['motor_sound'] | sig['motor_visual']
    sig['motor_all_AIT'] = sig['motor_sound'] | sig['motor_text'] | sig['motor_image']

    sig['sensory_all_AV'] = sig['sensory_visual'] | sig['sensory_sound']
    sig['sensory_all_AIT'] = sig['sensory_sound'] | sig['sensory_image'] | sig['sensory_text']

    sig['delay_all_AIT'] = sig['sound_delay'] | sig['image_delay'] | sig['text_delay']
    sig['delay_all_AV'] = sig['sound_delay'] | sig['visual_delay']


    #### DELAY COMPARISONS ####
    # not split by common and unique
    sig['delay_SM_sound'] = sig['sound_delay'] & sig['sound_SM']
    sig['delay_motor_sound'] = sig['sound_delay'] & sig['motor_sound']
    sig['delay_sensory_sound'] = sig['sound_delay'] & sig['sensory_sound']
    sig['delay_sound_only'] = sig['sound_delay'].difference(sig['delay_SM_sound'], sig['delay_motor_sound'], sig['delay_sensory_sound'])


    sig['delay_SM_image'] = sig['image_delay'] & sig['image_SM']
    sig['delay_motor_image'] = sig['image_delay'] & sig['motor_image']
    sig['delay_sensory_image'] = sig['image_delay'] & sig['sensory_image']
    sig['delay_image_only'] = sig['image_delay'].difference(sig['delay_SM_image'], sig['delay_motor_image'], sig['delay_sensory_image'])

    sig['delay_SM_text'] = sig['text_delay'] & sig['text_SM']
    sig['delay_motor_text'] = sig['text_delay'] & sig['motor_text']
    sig['delay_sensory_text'] = sig['text_delay'] & sig['sensory_text']
    sig['delay_text_only'] = sig['text_delay'].difference(sig['delay_SM_text'], sig['delay_motor_text'], sig['delay_sensory_text'])

    sig['delay_SM_visual'] = sig['visual_delay'] & sig['visual_SM']
    sig['delay_motor_visual'] = sig['visual_delay'] & sig['motor_visual']
    sig['delay_sensory_visual'] = sig['visual_delay'] & sig['sensory_visual']
    sig['delay_visual_only'] = sig['visual_delay'].difference(sig['delay_SM_visual'], sig['delay_motor_visual'], sig['delay_sensory_visual'])

    #split by common and unique
    sig['delay_SM_sound_A'] = sig['sound_delay'] & sig['sound_SM_AV']
    sig['delay_SM_common_A'] = sig['sound_delay'] & sig['SM_common_AV'] 
    sig['delay_sound_only_A'] = sig['sound_delay'].difference(sig['delay_SM_sound_A'], sig['delay_SM_common_A'], sig['delay_motor_sound'], sig['delay_sensory_sound'])

    sig['delay_SM_visual_V'] = sig['visual_delay'] & sig['visual_SM_AV']
    sig['delay_SM_common_V'] = sig['visual_delay'] & sig['SM_common_AV'] 
    sig['delay_visual_only_v'] = sig['visual_delay'].difference(sig['delay_SM_visual_V'], sig['delay_SM_common_V'], sig['delay_motor_visual'], sig['delay_sensory_visual'])

    sig['pre_motor_sound'] = sig['resp_sound_pre'] - sig['sensory_sound'] - sig['sensory_text']
    sig['pre_motor_image'] = sig['resp_image_pre'] - sig['sensory_image'] - sig['stim_text_LS'] - sig['sensory_sound']
    sig['pre_motor_text'] = sig['resp_text_pre'] - sig['sensory_text'] - sig['sensory_sound']

    sig['pre_motor_all'] = sig['pre_motor_sound'] | sig['pre_motor_image'] | sig['pre_motor_text']
    sig['pre_motor_common'] = sig['pre_motor_sound'] & sig['pre_motor_image'] & sig['pre_motor_text']

    return sig


def get_conjunctions_v2(sig_idx):

    all_elecs = set()
    for key in sig_idx.keys():
        if type(sig_idx[key]) is not set:
            sig_idx[key] = set(sig_idx[key])
        all_elecs |= sig_idx[key]
    sig_idx['all_elecs'] = all_elecs

    # make for each modality
    # Post go is 0.3-0.5 to remove early visual responses
    # pre_artic = sig_idx['post_go'] & sig_idx['pre_resp_all']
    sig_idx['pre_artic_sound'] = sig_idx['pre_resp_sound'] # & sig_idx['post_go_sound'] 
    sig_idx['pre_artic_image'] = sig_idx['pre_resp_image'] # & sig_idx['post_go_image'] &
    sig_idx['pre_artic_text'] = sig_idx['pre_resp_text'] # & sig_idx['post_go_text'] 
    sig_idx['pre_artic_visual'] = sig_idx['pre_resp_visual'] # & sig_idx['post_go_visual'] 

    # general ones
    encoding = sig_idx['stim_sound_LS'] | sig_idx['stim_image_LS'] | sig_idx['stim_text_LS'] | sig_idx['stim_visual_LS']
    pre_artic = sig_idx['pre_artic_sound'] | sig_idx['pre_artic_image'] | sig_idx['pre_artic_text'] | sig_idx['pre_artic_visual']

    ## Encoding - Motor
    sig_idx['sensory_sound'] = sig_idx['stim_sound_LS'] - pre_artic #sig_idx['pre_artic_sound'] #
    sig_idx['sensory_image'] = sig_idx['stim_image_LS'] - pre_artic #sig_idx['pre_artic_image']# - pre_artic #
    sig_idx['sensory_text'] = sig_idx['stim_text_LS'] - pre_artic # sig_idx['pre_artic_text']# pre_artic #
    sig_idx['sensory_visual'] = sig_idx['stim_visual_LS'] - pre_artic # sig_idx['pre_artic_visual']# pre_artic #

    ## Motor - Encoding
    sig_idx['motor_sound'] = sig_idx['pre_artic_sound'] - encoding #sig_idx['stim_sound_LS'] #encoding 
    sig_idx['motor_image'] = sig_idx['pre_artic_image'] - encoding # sig_idx['stim_image_LS']
    sig_idx['motor_text'] = sig_idx['pre_artic_text'] - encoding # sig_idx['stim_text_LS']
    sig_idx['motor_visual'] = sig_idx['pre_artic_visual'] - encoding # sig_idx['stim_visual_LS']

    ## Encoding && Motor
    sig_idx['SM_sound'] = sig_idx['stim_sound_LS'] & sig_idx['pre_artic_sound']
    sig_idx['SM_image'] = sig_idx['stim_image_LS'] & sig_idx['pre_artic_image']
    sig_idx['SM_text'] = sig_idx['stim_text_LS'] & sig_idx['pre_artic_text']
    sig_idx['SM_visual'] = sig_idx['stim_visual_LS'] & sig_idx['pre_artic_visual']

    ## Commons
    sig_idx['sensory_common_AIT'] = sig_idx['sensory_sound'] & sig_idx['sensory_image'] & sig_idx['sensory_text']
    sig_idx['motor_common_AIT'] = sig_idx['motor_sound'] & sig_idx['motor_image'] & sig_idx['motor_text']
    sig_idx['SM_common_AIT'] = sig_idx['SM_sound'] & sig_idx['SM_image'] & sig_idx['SM_text']

    sig_idx['sensory_common_AV'] = sig_idx['sensory_sound'] & sig_idx['sensory_visual']
    sig_idx['motor_common_AV'] = sig_idx['motor_sound'] & sig_idx['motor_visual']
    sig_idx['SM_common_AV'] = sig_idx['SM_sound'] & sig_idx['SM_visual']

    sig_idx['sensory_common_AI'] = sig_idx['sensory_sound'] & sig_idx['sensory_image']
    sig_idx['motor_common_AI'] = sig_idx['motor_sound'] & sig_idx['motor_image']
    sig_idx['SM_common_AI'] = sig_idx['SM_sound'] & sig_idx['SM_image']

    # Uniques
    sig_idx['SM_sound_AIT'] = sig_idx['SM_sound'] - sig_idx['SM_image'] - sig_idx['SM_text']
    sig_idx['SM_image_AIT'] = sig_idx['SM_image'] - sig_idx['SM_sound'] - sig_idx['SM_text']
    sig_idx['SM_text_AIT'] = sig_idx['SM_text'] - sig_idx['SM_sound'] - sig_idx['SM_image']
    sig_idx['SM_sound_AV'] = sig_idx['SM_sound'] - sig_idx['SM_visual']
    sig_idx['SM_visual_AV'] = sig_idx['SM_visual'] - sig_idx['SM_sound']
    sig_idx['SM_sound_AI'] = sig_idx['SM_sound'] - sig_idx['SM_image']
    sig_idx['SM_image_AI'] = sig_idx['SM_image'] - sig_idx['SM_sound']


    sig_idx['motor_sound_AIT'] = sig_idx['motor_sound'] - sig_idx['motor_image'] - sig_idx['motor_text']
    sig_idx['motor_image_AIT'] = sig_idx['motor_image'] - sig_idx['motor_sound'] - sig_idx['motor_text']
    sig_idx['motor_text_AIT'] = sig_idx['motor_text'] - sig_idx['motor_sound'] - sig_idx['motor_image']
    sig_idx['motor_sound_AV'] = sig_idx['motor_sound'] - sig_idx['motor_visual']
    sig_idx['motor_visual_AV'] = sig_idx['motor_visual'] - sig_idx['motor_sound']
    sig_idx['motor_sound_AI'] = sig_idx['motor_sound'] - sig_idx['motor_image']
    sig_idx['motor_image_AI'] = sig_idx['motor_image'] - sig_idx['motor_sound']

    sig_idx['sensory_sound_AIT'] = sig_idx['sensory_sound'] - sig_idx['sensory_image'] - sig_idx['sensory_text']
    sig_idx['sensory_image_AIT'] = sig_idx['sensory_image'] - sig_idx['sensory_sound'] - sig_idx['sensory_text']
    sig_idx['sensory_text_AIT'] = sig_idx['sensory_text'] - sig_idx['sensory_sound'] - sig_idx['sensory_image']
    sig_idx['sensory_sound_AV'] = sig_idx['sensory_sound'] - sig_idx['sensory_visual']
    sig_idx['sensory_visual_AV'] = sig_idx['sensory_visual'] - sig_idx['sensory_sound']
    sig_idx['sensory_sound_AI'] = sig_idx['sensory_sound'] - sig_idx['sensory_image']
    sig_idx['sensory_image_AI'] = sig_idx['sensory_image'] - sig_idx['sensory_sound']

    ## Delays ##
    # All Delay
    sig_idx['delay_sound'] = sig_idx['delay_sound_LS']
    sig_idx['delay_image'] = sig_idx['delay_image_LS']
    sig_idx['delay_text'] = sig_idx['delay_text_LS']
    sig_idx['delay_visual'] = sig_idx['delay_visual_LS']

    sig_idx['delay_all_AIT'] = sig_idx['delay_sound'] | sig_idx['delay_image'] | sig_idx['delay_text']
    sig_idx['delay_all_AV'] = sig_idx['delay_sound'] | sig_idx['delay_visual']
    sig_idx['delay_all_AI'] = sig_idx['delay_sound'] | sig_idx['delay_image']

    # uniq delay
    sig_idx['delay_sound_AIT'] = sig_idx['delay_sound'] - sig_idx['delay_image'] - sig_idx['delay_text']
    sig_idx['delay_image_AIT'] = sig_idx['delay_image'] - sig_idx['delay_sound'] - sig_idx['delay_text']
    sig_idx['delay_text_AIT'] = sig_idx['delay_text'] - sig_idx['delay_sound'] - sig_idx['delay_image']
    sig_idx['delay_sound_AV'] = sig_idx['delay_sound'] - sig_idx['delay_visual']
    sig_idx['delay_visual_AV'] = sig_idx['delay_visual'] - sig_idx['delay_sound']
    sig_idx['delay_sound_AI'] = sig_idx['delay_sound'] - sig_idx['delay_image']
    sig_idx['delay_image_AI'] = sig_idx['delay_image'] - sig_idx['delay_sound']

    # common delay
    sig_idx['delay_common_AIT'] = sig_idx['delay_sound'] & sig_idx['delay_image'] & sig_idx['delay_text']
    sig_idx['delay_common_AV'] = sig_idx['delay_sound'] & sig_idx['delay_visual']
    sig_idx['delay_common_AI'] = sig_idx['delay_sound'] & sig_idx['delay_image']

    # conjunction with other categories
    # sig_idx['delay_SM_sound_AV'] = sig_idx['delay_sound'] & sig_idx['SM_sound_AV']
    # sig_idx['delay_SM_common_A'] = sig_idx['delay_sound'] & sig_idx['SM_common_AV']
    # sig_idx['delay_motor_sound'] = sig_idx['delay_sound'] & sig_idx['motor_sound']
    # sig_idx['delay_sensory_sound'] = sig_idx['delay_sound'] & sig_idx['sensory_sound']
    # sig_idx['delay_sound_only'] = sig_idx['delay_sound'] - sig_idx['delay_SM_sound_AV']  - sig_idx['delay_SM_common_A'] - sig_idx['delay_motor_sound'] - sig_idx['delay_sensory_sound']

    sig_idx['delay_SM_visual_AV'] = sig_idx['delay_visual'] & sig_idx['SM_visual_AV']
    sig_idx['delay_SM_common_V'] = sig_idx['delay_visual'] & sig_idx['SM_common_AV']
    sig_idx['delay_motor_visual'] = sig_idx['delay_visual'] & sig_idx['motor_visual']
    sig_idx['delay_sensory_visual'] = sig_idx['delay_visual'] & sig_idx['sensory_visual']
    sig_idx['delay_visual_only'] = sig_idx['delay_visual'] - sig_idx['delay_SM_visual_AV'] - sig_idx['delay_SM_common_V'] - sig_idx['delay_motor_visual'] - sig_idx['delay_sensory_visual']

    sig_idx['delay_SM_sound_AI'] = sig_idx['delay_sound'] & sig_idx['SM_sound_AI']
    sig_idx['delay_SM_common_A'] = sig_idx['delay_sound'] & sig_idx['SM_common_AI']
    sig_idx['delay_motor_sound'] = sig_idx['delay_sound'] & sig_idx['motor_sound']
    sig_idx['delay_sensory_sound'] = sig_idx['delay_sound'] & sig_idx['sensory_sound']
    sig_idx['delay_sound_only'] = sig_idx['delay_sound'] - sig_idx['delay_SM_sound_AI']  - sig_idx['delay_SM_common_A'] - sig_idx['delay_motor_sound'] - sig_idx['delay_sensory_sound']

    sig_idx['delay_SM_image_AI'] = sig_idx['delay_image'] & sig_idx['SM_image_AI']
    sig_idx['delay_SM_common_I'] = sig_idx['delay_image'] & sig_idx['SM_common_AI']
    sig_idx['delay_motor_image'] = sig_idx['delay_image'] & sig_idx['motor_image']
    sig_idx['delay_sensory_image'] = sig_idx['delay_image'] & sig_idx['sensory_image']
    sig_idx['delay_image_only'] = sig_idx['delay_image'] - sig_idx['delay_SM_image_AI']  - sig_idx['delay_SM_common_I'] - sig_idx['delay_motor_image'] - sig_idx['delay_sensory_image']

    # sensory & unique SM
    sig_idx['stim_sound'] = sig_idx['sensory_sound_AIT'] | sig_idx['SM_sound_AIT']
    sig_idx['stim_image'] = sig_idx['sensory_image_AIT'] | sig_idx['SM_image_AIT']
    sig_idx['stim_text'] = sig_idx['sensory_text_AIT'] | sig_idx['SM_text_AIT']
    # sig_idx['stim_visual'] = sig_idx['sensory_visual_AIT'] | sig_idx['SM_visual_AV']

    sig_idx['sound'] = sig_idx['sensory_sound_AIT'] | sig_idx['SM_sound_AIT'] | sig_idx['motor_sound_AIT']
    sig_idx['image'] = sig_idx['sensory_image_AIT'] | sig_idx['SM_image_AIT'] | sig_idx['motor_image_AIT']
    sig_idx['text'] = sig_idx['sensory_text_AIT'] | sig_idx['SM_text_AIT'] | sig_idx['motor_text_AIT']

    sig_idx['all_AIT'] = sig_idx['sound'] | sig_idx['image'] | sig_idx['text'] | sig_idx['sensory_common_AIT'] | sig_idx['motor_common_AIT'] | sig_idx['SM_common_AIT']
    return sig_idx



def get_conjunctions_test(sig_idx):

    all_elecs = set()
    for key in sig_idx.keys():
        if type(sig_idx[key]) is not set:
            sig_idx[key] = set(sig_idx[key])
        all_elecs |= sig_idx[key]
    sig_idx['all_elecs'] = all_elecs

    # make for each modality
    # Post go is 0.3-0.5 to remove early visual responses
    # pre_artic = sig_idx['post_go'] & sig_idx['pre_resp_all']
    sig_idx['pre_artic_sound'] = sig_idx['post_go_sound'] & sig_idx['pre_resp_sound']
    sig_idx['pre_artic_image'] = sig_idx['post_go_image'] & sig_idx['pre_resp_image']
    sig_idx['pre_artic_text'] = sig_idx['post_go_text'] & sig_idx['pre_resp_text']
    sig_idx['pre_artic_visual'] = sig_idx['post_go_visual'] & sig_idx['pre_resp_visual']

    # general ones
    encoding = sig_idx['stim_sound_LS'] | sig_idx['stim_image_LS'] | sig_idx['stim_text_LS']
    pre_artic = sig_idx['pre_artic_sound'] | sig_idx['pre_artic_image'] | sig_idx['pre_artic_text']

    ## Encoding - Motor
    sig_idx['sensory_sound'] = sig_idx['stim_sound_LS'] - sig_idx['pre_artic_sound']# - pre_artic #
    sig_idx['sensory_image'] = sig_idx['stim_image_LS'] - sig_idx['pre_artic_image']# - pre_artic #
    sig_idx['sensory_text'] = sig_idx['stim_text_LS'] - sig_idx['pre_artic_text']# pre_artic #
    sig_idx['sensory_visual'] = sig_idx['stim_visual_LS'] - sig_idx['pre_artic_visual']# pre_artic #

    ## Motor - Encoding
    sig_idx['motor_sound'] = sig_idx['pre_artic_sound'] - encoding #- sig_idx['stim_sound_LS']
    sig_idx['motor_image'] = sig_idx['pre_artic_image'] - encoding #- sig_idx['stim_image_LS']
    sig_idx['motor_text'] = sig_idx['pre_artic_text'] - encoding #- sig_idx['stim_text_LS']
    sig_idx['motor_visual'] = sig_idx['pre_artic_visual'] - encoding #- sig_idx['stim_visual_LS']

    ## Encoding && Motor
    sig_idx['SM_sound'] = sig_idx['stim_sound_LS'] & pre_artic #sig_idx['pre_artic_sound']
    sig_idx['SM_image'] = sig_idx['stim_image_LS'] & pre_artic #sig_idx['pre_artic_image']
    sig_idx['SM_text'] = sig_idx['stim_text_LS'] & pre_artic #sig_idx['pre_artic_text']
    sig_idx['SM_visual'] = sig_idx['stim_visual_LS'] & pre_artic #sig_idx['pre_artic_visual']

    ## Commons
    sig_idx['sensory_common_AIT'] = sig_idx['sensory_sound'] & sig_idx['sensory_image'] & sig_idx['sensory_text']
    sig_idx['motor_common_AIT'] = sig_idx['motor_sound'] & sig_idx['motor_image'] & sig_idx['motor_text']
    sig_idx['SM_common_AIT'] = sig_idx['SM_sound'] & sig_idx['SM_image'] & sig_idx['SM_text']

    sig_idx['sensory_common_AV'] = sig_idx['sensory_sound'] & sig_idx['sensory_visual']
    sig_idx['motor_common_AV'] = sig_idx['motor_sound'] & sig_idx['motor_visual']
    sig_idx['SM_common_AV'] = sig_idx['SM_sound'] & sig_idx['SM_visual']

    # Uniques
    sig_idx['SM_sound_AIT'] = sig_idx['SM_sound'] - sig_idx['SM_image'] - sig_idx['SM_text']
    sig_idx['SM_image_AIT'] = sig_idx['SM_image'] - sig_idx['SM_sound'] - sig_idx['SM_text']
    sig_idx['SM_text_AIT'] = sig_idx['SM_text'] - sig_idx['SM_sound'] - sig_idx['SM_image']
    sig_idx['SM_sound_AV'] = sig_idx['SM_sound'] - sig_idx['SM_visual']
    sig_idx['SM_visual_AV'] = sig_idx['SM_visual'] - sig_idx['SM_sound']

    sig_idx['motor_sound_AIT'] = sig_idx['motor_sound'] - sig_idx['motor_image'] - sig_idx['motor_text']
    sig_idx['motor_image_AIT'] = sig_idx['motor_image'] - sig_idx['motor_sound'] - sig_idx['motor_text']
    sig_idx['motor_text_AIT'] = sig_idx['motor_text'] - sig_idx['motor_sound'] - sig_idx['motor_image']
    sig_idx['motor_sound_AV'] = sig_idx['motor_sound'] - sig_idx['motor_visual']
    sig_idx['motor_visual_AV'] = sig_idx['motor_visual'] - sig_idx['motor_sound']

    sig_idx['sensory_sound_AIT'] = sig_idx['sensory_sound'] - sig_idx['sensory_image'] - sig_idx['sensory_text']
    sig_idx['sensory_image_AIT'] = sig_idx['sensory_image'] - sig_idx['sensory_sound'] - sig_idx['sensory_text']
    sig_idx['sensory_text_AIT'] = sig_idx['sensory_text'] - sig_idx['sensory_sound'] - sig_idx['sensory_image']
    sig_idx['sensory_sound_AV'] = sig_idx['sensory_sound'] - sig_idx['sensory_visual']
    sig_idx['sensory_visual_AV'] = sig_idx['sensory_visual'] - sig_idx['sensory_sound']

    ## Delays ##
    # All Delay
    sig_idx['delay_sound'] = sig_idx['delay_sound_LS']
    sig_idx['delay_image'] = sig_idx['delay_image_LS']
    sig_idx['delay_text'] = sig_idx['delay_text_LS']
    sig_idx['delay_visual'] = sig_idx['delay_visual_LS']

    sig_idx['delay_all_AIT'] = sig_idx['delay_sound'] | sig_idx['delay_image'] | sig_idx['delay_text']
    sig_idx['delay_all_AV'] = sig_idx['delay_sound'] | sig_idx['delay_visual']

    # uniq delay
    sig_idx['delay_sound_AIT'] = sig_idx['delay_sound'] - sig_idx['delay_image'] - sig_idx['delay_text']
    sig_idx['delay_image_AIT'] = sig_idx['delay_image'] - sig_idx['delay_sound'] - sig_idx['delay_text']
    sig_idx['delay_text_AIT'] = sig_idx['delay_text'] - sig_idx['delay_sound'] - sig_idx['delay_image']
    sig_idx['delay_sound_AV'] = sig_idx['delay_sound'] - sig_idx['delay_visual']
    sig_idx['delay_visual_AV'] = sig_idx['delay_visual'] - sig_idx['delay_sound']

    # common delay
    sig_idx['delay_common_AIT'] = sig_idx['delay_sound'] & sig_idx['delay_image'] & sig_idx['delay_text']
    sig_idx['delay_common_AV'] = sig_idx['delay_sound'] & sig_idx['delay_visual']

    # conjunction with other categories
    sig_idx['delay_SM_sound_AV'] = sig_idx['delay_sound'] & sig_idx['SM_sound_AV']
    sig_idx['delay_SM_common_A'] = sig_idx['delay_sound'] & sig_idx['SM_common_AV']
    sig_idx['delay_motor_sound'] = sig_idx['delay_sound'] & sig_idx['motor_sound']
    sig_idx['delay_sensory_sound'] = sig_idx['delay_sound'] & sig_idx['sensory_sound']
    sig_idx['delay_sound_only'] = sig_idx['delay_sound'] - sig_idx['delay_SM_sound_AV']  - sig_idx['delay_SM_common_A'] - sig_idx['delay_motor_sound'] - sig_idx['delay_sensory_sound']

    sig_idx['delay_SM_visual_AV'] = sig_idx['delay_visual'] & sig_idx['SM_visual_AV']
    sig_idx['delay_SM_common_V'] = sig_idx['delay_visual'] & sig_idx['SM_common_AV']
    sig_idx['delay_motor_visual'] = sig_idx['delay_visual'] & sig_idx['motor_visual']
    sig_idx['delay_sensory_visual'] = sig_idx['delay_visual'] & sig_idx['sensory_visual']
    sig_idx['delay_visual_only'] = sig_idx['delay_visual'] - sig_idx['delay_SM_visual_AV'] - sig_idx['delay_SM_common_V'] - sig_idx['delay_motor_visual'] - sig_idx['delay_sensory_visual']


    # sensory & unique SM
    sig_idx['stim_sound'] = sig_idx['sensory_sound_AIT'] | sig_idx['SM_sound_AIT']
    sig_idx['stim_image'] = sig_idx['sensory_image_AIT'] | sig_idx['SM_image_AIT']
    sig_idx['stim_text'] = sig_idx['sensory_text_AIT'] | sig_idx['SM_text_AIT']
    # sig_idx['stim_visual'] = sig_idx['sensory_visual_AIT'] | sig_idx['SM_visual_AV']

    sig_idx['sound'] = sig_idx['sensory_sound_AIT'] | sig_idx['SM_sound_AIT'] | sig_idx['motor_sound_AIT']
    sig_idx['image'] = sig_idx['sensory_image_AIT'] | sig_idx['SM_image_AIT'] | sig_idx['motor_image_AIT']
    sig_idx['text'] = sig_idx['sensory_text_AIT'] | sig_idx['SM_text_AIT'] | sig_idx['motor_text_AIT']

    sig_idx['all_AIT'] = sig_idx['sound'] | sig_idx['image'] | sig_idx['text'] | sig_idx['sensory_common_AIT'] | sig_idx['motor_common_AIT'] | sig_idx['SM_common_AIT']
    return sig_idx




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