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
    
    # get naming convention
    suffix = stat_type
    if stat_type == "power" or stat_type == "zscore":
        suffix += "-epo.fif"
    else:
        suffix += "-ave.fif"
    
    # pull correct function to read data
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

    # get list of subjects to pull data from excluding bad patients (in config file)
    subjects = layout.get(return_type='id', target="subject")
    subjects = [s for s in subjects if s not in config.BAD_PATIENTS and s not in exclude]
    
    chans = []
    data_lst = []
    valid_subs = []

    stats_dir = os.path.join(layout.root, "derivatives", "stats")
    for i, sub in enumerate(subjects):
        # read in .fif stats file
        sub_stats_dir = os.path.join(stats_dir, sub, f'{cond}_{suffix}')
        
        sub_dataset = fif_read(sub_stats_dir)

        # format correctly depending on stat type
        match stat_type:
            case "zscore":
                pass
            case "power":
                pass
            case "pval":
                pass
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


def sort_onsets(data_inp, time_range):
    '''Select channels with significant mask within a time range (time_range)
    '''
    import numpy as np
    from ieeg.calc.mat import LabeledArray

    times = data_inp.labels[1]
    times = [float(i) for i in times]
    print("times: {}".format(len(times)))

    chans = data_inp.labels[0]
    print("chans: {}".format(len(chans)))
    data = data_inp.__array__()
    print(data)

    onsets = {}