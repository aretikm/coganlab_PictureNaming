import logging
logging.basicConfig(filename="grouping.log", level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


# Helper functions for running grouping electrode stuff
import utils.config as config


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
                if i == 0:
                    times = sub_dataset[0].times

        del sub_dataset

        print(len(sub_data[0]), sub_chans, times)


