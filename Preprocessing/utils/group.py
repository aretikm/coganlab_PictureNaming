import logging
logger = logging.getLogger(__name__)
# Helper functions for running grouping electrode stuff
import utils.config as config


def replace_value(x):
    ''' Replaces channel names
    
    At times, the channels aren't labeled the same way in the
    BIDS database and in the electrode localization folders. This
    replaces the name with the one used in electrode localization
    folders so that they can be plotted.
    '''
    if x[0:4] == 'LPUL':
        logging.info(f"reformatting {x} to LPULV")
        num = x[4:]
        return ('LPULV' + str(num))
    if x[0:3] == 'RAI':
        logging.info(f"removing {x}")
        return None
    return x

def load_stats(layout, stat_type, cond, contrast: str = '', exclude: list=[]):
    '''Loads ALL patient stats files into a Labeled Array to be used for data analysis

    - exclude is a list of subjects to exclude from the analysis. Defaults to an empty list
        - by default excludes BAD_PATIENTS from config from the analysis. excludes is to just
            exclude even more

    - cond is condition to load
    - contrast is for when I run time_perm stats comparing across conditions 
        instead of just comparing to baseline
    '''
    import os
    import numpy as np
    import mne
    from ieeg.calc.mat import LabeledArray
    logging.info(f"Loading {stat_type} for {cond} || contrast: {contrast}, exclude: {exclude}")
    suffix = stat_type
    if stat_type == "power" or stat_type == "zscore":
        suffix += "-epo.fif"
    else:
        suffix += "-ave.fif"
    
    match stat_type:
        case "zscore":
            fif_read = lambda f: mne.read_epochs(f, False, preload=True)
        case "power":
            fif_read = lambda f: mne.read_epochs(f, False, preload=True)
        case "significance":
            fif_read = mne.read_evokeds
        case "pval":
            fif_read = mne.read_evokeds
        case "mask":
            fif_read = mne.read_evokeds

    subjects = layout.get(return_type='id', target="subject")
    subjects = [s for s in subjects if s not in config.BAD_PATIENTS and s not in exclude]
    
    chans = []
    data_lst = []
    valid_subs = []

    stats_dir = os.path.join(layout.root, "derivatives", "stats")
    for i, sub in enumerate(subjects):
        sub_stats_dir = os.path.join(stats_dir, sub, f'{cond}_{suffix}')
        
        sub_dataset = fif_read(sub_stats_dir)

        match stat_type:
            case "zscore":
                pass
            case "power":
                pass
            case "pval":
                pass
            case "mask":
                sub_data = sub_dataset[0].data
                sub_chans = sub_dataset[0].ch_names

                # # replace channel names that are wrong - do this later. Don't seem to need it rn
                # sub_chans = [replace_value(ch) for ch in sub_chans]
                # sub_chans = [ch for ch in sub_chans if ch is not None]
                if i == 0:
                    times = sub_dataset[0].times

        del sub_dataset

        logging.info("{}: sub_data shape: {}, time dim: {}, num_chans: {}".format(sub, sub_data.shape, times.shape, len(sub_chans)))

        good_chans = [f"{sub} {ch}" for ch in sub_chans]

        data_lst.append(sub_data)
        chans.extend(good_chans)

        logging.info("Data_list: {}, data shape: {}, chans: {}".format(len(data_lst), data_lst[i].shape, len(chans)))

    # create outer data structures
    data_raw = np.concatenate(data_lst, axis=0)
    labels = [chans, times]
    data = LabeledArray(data_raw, labels)
    return data