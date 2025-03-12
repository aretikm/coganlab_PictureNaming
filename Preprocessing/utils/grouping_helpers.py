import os
import sys
from bids import BIDSLayout  # pybids
import logging
try:
    import utils.preproc_helpers as ph
except ModuleNotFoundError:
    import preproc_helpers as ph
import mne


def get_suffix(do_type):
    allowed = ["zscore", "power", "pval", "mask"]
    if do_type not in allowed:
        print("Do type must be one of the following: {}".format(allowed))
    
    suffix = do_type

    if do_type == "power" or do_type == "zscore":
        suffix += "-epo.fif"
    else:
        suffix += "-ave.fif"
    
    match do_type:
        case "zscore":
            fif_read = lambda f: mne.read_epochs(f, False, preload=True)
        case "power":
            fif_read = lambda f: mne.read_epochs(f, False, preload=True)
        case "pval":
            fif_read = mne.read_evokeds
        case "mask":
            fif_read = mne.read_evokeds

    return fif_read, suffix


def get_sig_chans_patient(layout, sub, ep):
    '''
    This function should go through a set of epochs for a specific patient and get the significant channels (and epoch mask)
    should return patient_data - dictionary {epoch_name: {significant_channel: epoch_mask}}
    '''
    all_epochs = ph.zip_epochs(ep)
    patient_data = {}
    for ep, times, name in all_epochs:
        # print(name)
        if name == 'start':
            continue
        save_dir = os.path.join(layout.root, "derivatives", "stats", sub)
        # print(save_dir)
        suffix_m = get_suffix("mask")
        epoch_mask = mne.read_evokeds(f"{save_dir}/{name}_{suffix_m}")[0]
        condition_data = {}
        for idx, mask in enumerate(epoch_mask.data):
            if (mask == 1).any():
                # print(epoch_mask.ch_names[idx])
                sig_tp = (mask == 1) # time points that are significant
                condition_data[epoch_mask.ch_names[idx]] = sig_tp # append current channel as significant
        patient_data[name] = condition_data

    return patient_data

def get_sig_chans(layout, subjects, ep):
    '''
    This function iterates through each subject and gets the significant channels for each epoch
    and puts them in a dictionary 
    '''
    save_dir = os.path.join(layout.root, "derivatives", "grouping")
    sig_data = {}
    for sub in subjects:
        patient_data = get_sig_chans_patient(layout, sub, ep)
        print(patient_data.keys())
        sig_data[sub] = patient_data

    print(sig_data.keys)
    return sig_data  


def remove_zeros(sub):
    spl = sub.replace("D", "")
    id = spl.lstrip('0')
    if id == "107":
        id = '107A'
    out = "D" + id
    return out