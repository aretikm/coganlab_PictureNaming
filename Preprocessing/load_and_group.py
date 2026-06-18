# Pipeline for loading data in, adding channel names to h5 files, and grouping significant channels
import logging
import sys
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S',
    stream=sys.stdout,
)
logger = logging.getLogger(__name__)
import sys
import os

from sys import platform
import sys
if platform == 'linux':
    directory ='/hpc/home/akm87/scripts/coganlab_PictureNaming'
    root = '/hpc/home/akm87/workspace/BIDS-1.3_PictureNaming/BIDS'
elif platform == 'darwin':
    directory = '/Users/areti/Documents/Duke/CoganLab/coganlab_PictureNaming'
else:
    directory ='C:\\Users\\akm87\\Documents\\github\\coganlab_PictureNaming'
    root = 'C:\\Users\\akm87\\Box\\CoganLab\\BIDS-1.3_PictureNaming\\BIDS'

utils = os.path.join(directory, 'Preprocessing', 'utils')
analysis = os.path.join(directory, 'Analysis')
sys.path.append(utils)
sys.path.append(analysis)
from ieeg.arrays.label import LabeledArray
import json
import h5py



from group import load_arr_h5, get_sig_dict, save_sig, chs2atlas, format_chans, remove_wm
from plotters import get_conjunctions, get_conjunctions_old
import config as config
import numpy as np


def reload_data(root, subjects, conds, out_path, time):
    print(f"Re loading zscore and mask data to {out_path}")
    zscore = load_arr_h5(root, subjects, conds, 'zscore', timing=time, n_jobs=1, avg=False)
    out_f = os.path.join(out_path, 'zscore')
    zscore.tofile(out_f)
    print(f"Conditions Loaded: {zscore.labels[0]}\nData Shape: {zscore.shape}\nTime Range: {zscore.labels[-1][0]} to {zscore.labels[-1][-1]} s")

    mask = load_arr_h5(root, subjects, conds, 'mask', timing=time, n_jobs=-1)
    out_f = os.path.join(out_path, 'mask')
    mask.tofile(out_f)
    print(f"Conditions Loaded: {mask.labels[0]}\nData Shape: {mask.shape}\nTime Range: {mask.labels[2][0]} to {mask.labels[2][-1]} s")


def load_stats(out_path, data_type):
    # LOAD DATA FROM group_WMusc FOLDER
    print(f"Loading {data_type} data from {out_path}")
    in_f = os.path.join(out_path, data_type)
    data = LabeledArray.fromfile(in_f)
    print(f"Conditions Loaded: {data.labels[0]}\nData Shape: {data.shape}\nTime Range: {data.labels[-1][0]} to {data.labels[-1][-1]} s")
    return data


def reload_sig_idx(root, out_path, mask, combos, rm_wm=True):
    out_f = os.path.join(out_path, 'sig_indices.json')
    sig_idx = get_sig_dict(mask, combos)

    # USING OLD CONJUNCTIONS FOR NOW
    sig = get_conjunctions_old(sig_idx)
    save_sig(sig, out_f)

    sig_nowm = remove_wm(root, mask['stim_sound_LS'], sig)
    save_sig(sig_nowm, os.path.join(out_path, 'sig_indices_v2_nowm.json'))
    print('Done')


def load_sig_idx(out_path, category=None):
    import json
    if category is None:
        with open(os.path.join(out_path, 'sig_indices.json'), 'r') as f:
            sig_idx = json.load(f)
    elif category:
        with open(os.path.join(out_path, f'sig_indices_{category}.json'), 'r') as f:
            sig_idx = json.load(f)

    for key, value in sig_idx.items():
        sig_idx[key] = set(value)

    return sig_idx


def get_roi_specific():
    ch_labels_roi,ch_labels_clean = chs2atlas(mask['stim_sound_LS'].labels[0])
    subjs_s, chans = format_chans(mask['stim_sound_LS'].labels[0], skip=False, split_on='-')
    elecs=[]
    name = 'heschl'
    search_on = 'TE1'
    for i, ch in enumerate(chans):
        try:
            label = ch_labels_clean[ch]
            if search_on in label:
                print(label)
                elecs.append(i)
        except KeyError as e:
            print(ch)
    
    with open(os.path.join(out_path, 'sig_indices.json'), 'r') as f:
        sig_idx = json.load(f)

    sig_idx[name] = elecs
    save_sig(sig_idx, os.path.join(out_path, 'sig_indices.json'))


def add_chans_to_file(filename, chan_names):
    print(f"NUMBER OF CHANS: {len(chan_names)}")
    with h5py.File(filename, 'a') as f:
        if 'ch_names' in f:
            print(f"Channel names already exist in {filename}.")
        else:
            f.create_dataset(
                'ch_names',
                data=np.array(chan_names, dtype=h5py.string_dtype(encoding='utf-8'))
            )
            print(f"Channel names added to {filename}.")


def process_subject_chans(sub, deriv='cleanWMusc'):
    from ieeg.io import raw_from_layout
    from ieeg.io import get_data
    layout = get_data("PictureNaming", root=config.LAB_root)

    if sub == 'group' or sub in config.BAD_PATIENTS:
        return
    print(f"Processing {sub}...")

    stats_dir = os.path.join(root, 'derivatives', 'stats', sub)
    gamma_dir = os.path.join(root, 'derivatives', 'gamma', sub)
    h5_gamma = os.path.join(gamma_dir, f"{sub}_gamma.h5")
    h5_gamma_perm = os.path.join(stats_dir, f"{sub}_gamma_perm.h5")

    raw = raw_from_layout(
        layout.derivatives[("derivatives/" + deriv)],
        subject=sub, desc=deriv, extension='.edf', preload=False
    )
    good_chs = [ch for ch in raw.ch_names if ch not in raw.info['bads']]

    add_chans_to_file(h5_gamma, good_chs)
    add_chans_to_file(h5_gamma_perm, good_chs)
    
    print(f"{sub} DONE")


def add_events_to_file(filename, key, events, event_ids, event_labels):
    print(f"Adding events for {key} to {filename}")
    with h5py.File(filename, 'a') as f:
        grp = f.require_group(key)
        for dset in ["events", "event_ids", "event_labels"]:
            if dset in grp:
                print(f"Resetting existing {dset} dataset in {key}.")
                del grp[dset]
        
        grp.create_dataset('events', data=events)
        grp.create_dataset('event_ids', data=np.array(event_ids))
        grp.create_dataset('event_labels',data=np.array(event_labels, dtype=h5py.string_dtype(encoding='utf-8')))
        print(f"{len(events)} Events added under {key}.\n\n")


def process_subject_events(sub, deriv='cleanWMusc'):
    if sub == 'group' or sub in config.BAD_PATIENTS:
        return
    print(f"Processing {sub}...")

    stats_dir = os.path.join(root, 'derivatives', 'stats', sub)
    gamma_dir = os.path.join(root, 'derivatives', 'gamma', sub)
    h5_gamma = os.path.join(gamma_dir, f"{sub}_gamma.h5")
    h5_gamma_perm = os.path.join(stats_dir, f"{sub}_gamma_perm.h5")

    with h5py.File(h5_gamma, 'r') as f:
        for key in f.keys():
            try:
                # add event to specific key in file
                events = f[f"{key}/events"][:]
                event_ids = f[f"{key}/event_ids"][:]
                event_labels = f[f"{key}/event_labels"][:]
                add_events_to_file(h5_gamma_perm, key, events, event_ids, event_labels)
            except Exception as e:
                print(f"Could not add events for {key} in {sub}: {e}")

def add_start_cue(layout, subs):
    import preproc_helpers as ph
    ep = ('StartCue', 'Cue')
    epochs, t, names = zip(*(ph.zip_epochs(ep)))

    for sub in subs:
        print(f"Processing {sub}...")
        good = ph.load_data_wrapper(layout, sub, deriv='clean', car=True, mark_chans=False)
        ph.extract_gamma(layout, good, ep, sub)
        print(f"Extracted gamma for {sub}... Now gamma perm")
        ph.run_gamma_perm_single(layout.root, sub, 'startcue')
        print(f"Done with {sub}.")      

def test_print_files(sub):
    h5_gamma = os.path.join(root, 'derivatives', 'gamma', sub, f'{sub}_gamma.h5')
    h5_file = os.path.join(root, 'derivatives', 'stats', sub, f'{sub}_gamma_perm.h5')
    name = 'startcue'
    with h5py.File(h5_gamma, 'r') as f:
        # print(f"Keys in {h5_gamma}: {list(f.keys())}")
        # events = f[f"{name}/events"][:]
        # event_ids = f[f"{name}/event_ids"][:]
        # event_labels = f[f"{name}/event_labels"][:]
        # ch_names = f[f'{name}/ch_names'][:]
        # print(f"Events in {name}: {events}, {len(events)} total")
        # print(f"Event IDs in {name}: {event_ids}")
        # print(f"Event Labels in {name}: {event_labels}")
        # print(f"Chan names: {ch_names}, total: {len(ch_names)}")
        try:
            events = f[f"{name}/data"][:]
            print(f"Data shape for {sub}: {events.shape}")
        except Exception as e:
            print(f"Could not read data for {name} in {sub}")



    # with h5py.File(h5_file, 'r') as f:
    #     print(f"Keys in {h5_file}: {list(f.keys())}")
    #     events_perm = f[f"{name}/events"][:]
    #     print(f"Events in {name}: {events_perm}, {len(events_perm)} total, Unique of each trial type: {np.unique(events_perm, return_counts=True)}")
    #     print(len(f[f"{name}/ch_names"][:]))
    #     event_ids_perm = f[f"{name}/event_ids"][:]
    #     event_labels_perm = f[f"{name}/event_labels"][:]



out_path = os.path.join(root, 'derivatives', 'stats', 'group')
os.makedirs(out_path, exist_ok=True)

subjects =['D0077', 'D0079', 'D0081', 'D0084', 'D0085', 'D0086', 'D0088', 'D0090', 
            'D0093', 'D0094', 'D0096', 'D0100', 'D0101', 'D0102', 'D0105', 'D0106', 
            'D0107', 'D0108', 'D0119', 'D0121', 'D0122', 'D0123', 'D0125',
            'D0092', 'D0118', 'D0126', 'D0130', 'D0131', 'D0134', 'D0137', 'D0138', 'D0139']
old_conds = ['stim_sound_LS', 'stim_image_LS','stim_text_LS', 'stim_visual_LS',
        'stim_sound_JL', 'stim_image_JL','stim_text_JL', 'stim_visual_JL',
        'resp_sound_LS', 'resp_image_LS','resp_text_LS', 'resp_visual_LS',
        'go_sound_LS', 'go_image_LS','go_text_LS', 'go_visual_LS',
        'resp', 'go']
conds = [#'stim_sound_LS', 'stim_image_LS','stim_text_LS', 'stim_visual_LS',
        #stim_sound_JL', 'stim_image_JL','stim_text_JL', 'stim_visual_JL',
        #'resp_sound_LS', 'resp_image_LS','resp_text_LS', 'resp_visual_LS',
        #'go_sound_LS', 'go_image_LS','go_text_LS', 'go_visual_LS',
        'stimoff_sound_LS', 'stimoff_image_LS','stimoff_text_LS', 'stimoff_visual_LS',
        'stimoff_sound_JL', 'stimoff_image_JL','stimoff_text_JL', 'stimoff_visual_JL',
        'resp', 'go']


old_combos=[
    # special ones, before and after certain events
    ('resp', (-0.5, 0), 'pre_resp'),
    ('go', (-1, 0), 'pre_go'),
    ('go', (0, 0.5), 'post_go'),
    ('stim_sound_LS', (1, 1.5), 'post_aud'),
    ('stim_image_LS', (1, 1.5), 'post_image'),
    ('stim_text_LS', (1, 1.5), 'post_text'),
    ('stim_visual_LS', (1, 1.5), 'post_visual'),

    # regular ones, around stimulus presentation
    ('stim_sound_LS', (0, 0.83), 'stim_sound_LS'),
    ('stim_image_LS', (0, 0.5), 'stim_image_LS'),
    ('stim_text_LS', (0, 0.5), 'stim_text_LS'),
    ('stim_visual_LS', (0, 0.5), 'stim_visual_LS'),
    ('stim_sound_JL', (0, 0.5), 'stim_sound_JL'),
    ('stim_image_JL', (0, 0.5), 'stim_image_JL'),
    ('stim_text_JL', (0, 0.5), 'stim_text_JL'),
    ('stim_visual_JL', (0, 0.5), 'stim_visual_JL'),

    # regular ones, around response
    ('resp_sound_LS', (-0.5, 0.5), 'resp_sound_LS'),
    ('resp_image_LS', (-0.5, 0.5), 'resp_image_LS'),
    ('resp_text_LS', (-0.5, 0.5), 'resp_text_LS'),
    ('resp_visual_LS', (-0.5, 0.5), 'resp_visual_LS'),

    # strictly motor, before response
    ('resp_sound_LS', (-0.5, 0), 'resp_sound_pre'),
    ('resp_image_LS', (-0.5, 0), 'resp_image_pre'),
    ('resp_text_LS', (-0.5, 0), 'resp_text_pre'),
    ('resp_visual_LS', (-0.5, 0), 'resp_visual_pre')
]

# sound max: 0.83 s
# image max: 1 s
# text max: 1 s
# delay: 1-1.25s relative to stim OFFset
# go: 0.5s

combos_v2 = [
    ('stim_sound_LS', (0, 0.83), 'stim_sound_LS'),
    ('stim_image_LS', (0, 1), 'stim_image_LS'),
    ('stim_text_LS', (0, 1), 'stim_text_LS'),
    ('stim_visual_LS', (0, 1), 'stim_visual_LS'),

    # shortest delays
    ('stim_sound_LS', (0.83, 1.83), 'delay_sound_LS'),
    ('stim_image_LS', (1, 2), 'delay_image_LS'),
    ('stim_text_LS', (1, 2), 'delay_text_LS'),
    ('stim_visual_LS', (1, 2), 'delay_visual_LS'),

    # before go cue
    ('go_sound_LS', (-1, 0), 'pre_go_sound'),
    ('go_image_LS', (-1, 0), 'pre_go_image'),
    ('go_text_LS', (-1, 0), 'pre_go_text'),
    ('go_visual_LS', (-1, 0), 'pre_go_visual'),

    ('resp', (-0.5, 0), 'pre_resp'),
    ('go', (-1, 0), 'pre_go'),
    ('go', (0, 0.5), 'post_go'),

    # after go cue
    # ('go_sound_LS', (0, 0.2), 'post_go_sound'),
    # ('go_image_LS', (0, 0.2), 'post_go_image'),
    # ('go_text_LS', (0, 0.2), 'post_go_text'),
    # ('go_visual_LS', (0, 0.2), 'post_go_visual'),

    ('go_sound_LS', (0.3, 0.5), 'post_go_sound'),
    ('go_image_LS', (0.3, 0.5), 'post_go_image'),
    ('go_text_LS', (0.3, 0.5), 'post_go_text'),
    ('go_visual_LS', (0.3, 0.5), 'post_go_visual'),


    # before resp onset
    ('resp_sound_LS', (-0.25, 0), 'pre_resp_sound'),
    ('resp_image_LS', (-0.25, 0), 'pre_resp_image'),
    ('resp_text_LS', (-0.25, 0), 'pre_resp_text'),
    ('resp_visual_LS', (-0.25, 0), 'pre_resp_visual'),

    # after resp onset
    ('resp_sound_LS', (0, 0.5), 'post_resp_sound'),
    ('resp_image_LS', (0, 0.5), 'post_resp_image'),
    ('resp_text_LS', (0, 0.5), 'post_resp_text'),
    ('resp_visual_LS', (0, 0.5), 'post_resp_visual')

]
combos_v1 = [
    # special ones, before and after certain events
    ('resp', (-0.5, 0), 'pre_resp'),
    ('go', (-1, 0), 'pre_go'),
    ('go', (0, 0.5), 'post_go'),
    ('stim_sound_LS', (1, 1.5), 'post_aud'),
    ('stim_image_LS', (1, 1.5), 'post_image'),
    ('stim_text_LS', (1, 1.5), 'post_text'),
    ('stim_visual_LS', (1, 1.5), 'post_visual'),

    # regular ones, around stimulus presentation
    ('stim_sound_LS', (0, 0.83), 'stim_sound_LS'),
    ('stim_image_LS', (0, 1), 'stim_image_LS'),
    ('stim_text_LS', (0, 1), 'stim_text_LS'),
    ('stim_visual_LS', (0, 1), 'stim_visual_LS'),
    ('stim_sound_JL', (0, 0.83), 'stim_sound_JL'),
    ('stim_image_JL', (0, 1), 'stim_image_JL'),
    ('stim_text_JL', (0, 1), 'stim_text_JL'),
    ('stim_visual_JL', (0, 1), 'stim_visual_JL'),

    # regular ones, around response
    ('resp_sound_LS', (-0.5, 0.5), 'resp_sound_LS'),
    ('resp_image_LS', (-0.5, 0.5), 'resp_image_LS'),
    ('resp_text_LS', (-0.5, 0.5), 'resp_text_LS'),
    ('resp_visual_LS', (-0.5, 0.5), 'resp_visual_LS'),

    # strictly motor, before response
    ('resp_sound_LS', (-0.5, 0), 'resp_sound_pre'),
    ('resp_image_LS', (-0.5, 0), 'resp_image_pre'),
    ('resp_text_LS', (-0.5, 0), 'resp_text_pre'),
    ('resp_visual_LS', (-0.5, 0), 'resp_visual_pre')
]



combos_test = [
    ("stim_sound_LS", (0, 0.8), "sound", "stim"),
    ("stim_image_LS", (0, 1.0), "image", "stim"),
    ("stim_text_LS",  (0, 1.0), "text",  "stim"),
    ("stim_visual_LS",(0, 1.0), "visual","stim"),

    ("go_sound_LS", (0, 0.2), "sound", "cue"),
    ("go_image_LS", (0, 0.2), "image", "cue"),
    ("go_text_LS",  (0, 0.2), "text",  "cue"),
    ("go_visual_LS",(0, 0.2), "visual","cue"),

    ("resp_sound_LS", (-0.5, 0), "sound", "motor"),
    ("resp_image_LS", (-0.5, 0), "image", "motor"),
    ("resp_text_LS",  (-0.5, 0), "text",  "motor"),
    ("resp_visual_LS",(-0.5, 0), "visual","motor")
]


if __name__ == '__main__':
    # reload_data(root, subjects, conds, out_path, time=(-2,2))

    zscore = load_arr_h5(root, subjects, conds, 'zscore', timing=(-2,2), n_jobs=1, avg=False)
    mask = load_stats(out_path, 'mask')
    reload_sig_idx(root, out_path, mask, combos)
    get_roi_specific()

    # from ieeg.io import get_data
    # import config as config
    # subs =['D0084', 'D0085', 'D0086', 'D0088', 'D0090', 
    #         'D0093', 'D0094', 'D0096', 'D0100', 'D0101', 'D0102', 'D0105', 'D0106', 
    #         'D0107', 'D0108', 'D0119', 'D0121', 'D0122', 'D0123', 'D0125',
    #         'D0092', 'D0118', 'D0126', 'D0130', 'D0131', 'D0134', 'D0137', 'D0138', 'D0139']
    # layout = get_data("PictureNaming", root=config.LAB_root)
    # add_start_cue(layout, subs)



# reload_sig_idx(out_path, mask, combos)
