## Description: Produce spectrograms for each subject

import os
import sys
os.environ["QT_QPA_PLATFORM_PLUGIN_PATH"] = os.path.join(os.path.dirname(sys.executable), "Library", "plugins", "platforms")

from ieeg.io import get_data, raw_from_layout
from ieeg.navigate import crop_empty_data, outliers_to_nan, trial_ieeg, channel_outlier_marker
from ieeg.timefreq import gamma
from ieeg.timefreq.multitaper import spectrogram
from ieeg.timefreq.utils import crop_pad, wavelet_scaleogram
from ieeg.viz.parula import parula_map
from ieeg.calc import stats, scaling
from ieeg.calc.scaling import rescale
from ieeg.viz.ensemble import chan_grid
import mne
from itertools import product
from bids import BIDSLayout 
import numpy as np
from ieeg import Doubles
print("_______Finished loading packages__________")

print("_______Setting paths________")
# paths
HOME = os.path.expanduser("~")
LAB_root = os.path.join(HOME, "Box", "CoganLab")
PN_path = os.path.join(LAB_root, "BIDS-1.3_PictureNaming", "BIDS")

print("PN path: {}".format(PN_path))

# layout is a lightweight container for all files in a BIDS directory
#layout = get_data("PictureNaming", root=LAB_root)
layout = BIDSLayout(PN_path, derivatives=True)
print(layout)

subjects = layout.get(return_type="id", target="subject")

print("_________________paths and layout set_______________")
#for one patient
#subjects = 
subjects = ['D0097']
not_done = []
#sub = 'D0076'



for sub in subjects:
    if '75' in sub:
        continue
    try:
        print("Dropping bad channels and Common average referencing")
        # drop bad channels and CAR
        raw = raw_from_layout(layout.derivatives["derivatives/clean"], subject=sub, desc = "clean", extension = '.edf')

        if "Trigger" in raw.ch_names:
            raw.drop_channels(["Trigger"])

        ## Crop raw data to minimize processing time
        good = crop_empty_data(raw, )

        # mark channel outliers as bad, only need to do once
        # if '102' in sub:
        #     raw.info['bads'] = channel_outlier_marker(good, 3, 2)
        
        print("Dropping bad channels: {}".format(raw.info['bads']))
        # Drop the bad channels, load data, do common average referencing
        good.drop_channels(raw.info['bads'])
        good.load_data()
        #if '80' not in sub: # Trying no CAR for 80
        ch_type = raw.get_channel_types(only_data_chs=True)[0]
        good.set_eeg_reference(ref_channels="average", ch_type=ch_type)
        print("CAR-ed")
        # set save path
        save_dir = os.path.join(layout.root, 'derivatives', 'spec', 'wavelet', sub)
        if not os.path.exists(save_dir):
            os.makedirs(save_dir)

        print("_____________Running wavelet spectrograms_____________")
        # run the wavelet spectrograms to remove any other noisy channels
        for epoch, t, name in zip(
                ("StartCue", "Stimulus/image", "Stimulus/text", "Stimulus/sound", "GoCue/ListenSpeak", "Response"),
                ((-0.5, 0.5), (-0.5, 2), (-0.5, 2), (-0.5, 2), (-1, 2), (-1, 1)),
                ("start", "stim_vis", "stim_text", "stim_aud", "go", "resp", )):
        # for epoch, t, name in zip(("StartCue", "Response"),
        #                           ((-0.5, 0.5), (-1, 1)),
        #                           ("start", "resp", )):
            times = [None, None]
            times[0] = t[0] - 0.5
            times[1] = t[1] + 0.5
            trials = trial_ieeg(good, epoch, times, preload=True)
            outliers_to_nan(trials, outliers=10)
            spec = wavelet_scaleogram(trials, n_jobs=5, decim=int(
                good.info['sfreq'] / 100))
            crop_pad(spec, "0.5s")
            if epoch == "StartCue":
                base = spec.copy().crop(-0.5, 0)

            spec_a = rescale(spec, base, copy=True, mode='ratio').average(
                lambda x: np.nanmean(x, axis=0), copy=True
            )

            spec_a._data = np.log10(spec_a._data) * 20
            fnames = [os.path.relpath(f, layout.root) for f in good.filenames]
            spec_a.info['subject_info']['files'] = tuple(fnames)
            spec_a.info['bads'] = good.info['bads']
            filename = os.path.join(save_dir, f'{name}-tfr.h5')
            mne.time_frequency.write_tfrs(filename, spec_a, overwrite=True)

    except:
         print("Skipping patient {}".format(sub))
         not_done.append(sub)


print("_____________________SUBJECTS NOT COMPLETED________________")
print(not_done)


# -------------------JUST running start-----------------#

# raw = raw_from_layout(layout.derivatives["derivatives/clean"], subject=sub, desc="clean", extension = '.edf')

# if "Trigger" in raw.ch_names:
#     raw.drop_channels(["Trigger"])

# ## Crop raw data to minimize processing time
# good = crop_empty_data(raw, )

# # mark channel outliers as bad
# good.info['bads'] = channel_outlier_marker(good, 3, 2)

# # Drop the bad channels, load data, do common average referencing
# good.drop_channels(good.info['bads'])
# good.load_data()
# ch_type = raw.get_channel_types(only_data_chs=True)[0]
# good.set_eeg_reference(ref_channels="average", ch_type=ch_type)
# # set save path
# save_dir = os.path.join(layout.root, 'derivatives', 'spec', 'wavelet', sub)
# if not os.path.exists(save_dir):
#     os.makedirs(save_dir)

# times = [None, None]
# times[0] = -1 - 0.5
# times[1] = 1 + 0.5
# trials = trial_ieeg(good, "StartCue", times, preload=True)
# outliers_to_nan(trials, outliers=10)
# spec = wavelet_scaleogram(trials, n_jobs=5, decim=int(
#     good.info['sfreq'] / 100))
# crop_pad(spec, "0.5s")
# if "StartCue" == "StartCue":
#     base = spec.copy().crop(-0.5, 0)

# spec_a = rescale(spec, base, copy=True, mode='ratio').average(
#     lambda x: np.nanmean(x, axis=0), copy=True
# )

# spec_a._data = np.log10(spec_a._data) * 20
# fnames = [os.path.relpath(f, layout.root) for f in good.filenames]
# spec_a.info['subject_info']['files'] = tuple(fnames)
# spec_a.info['bads'] = good.info['bads']
# filename = os.path.join(save_dir, f'{"start"}-tfr.h5')
# mne.time_frequency.write_tfrs(filename, spec_a, overwrite=True)
