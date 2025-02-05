## Description: Produce spectrograms for each subject

import os
import sys
os.environ["QT_QPA_PLATFORM_PLUGIN_PATH"] = os.path.join(os.path.dirname(sys.executable), "Library", "plugins", "platforms")

import mne.time_frequency
from bids import BIDSLayout 

from ieeg.io import get_data, raw_from_layout
from ieeg.navigate import trial_ieeg, channel_outlier_marker, crop_empty_data,\
    outliers_to_nan
from ieeg.calc.scaling import rescale
import os
from ieeg.timefreq.utils import wavelet_scaleogram, crop_pad
import numpy as np

print("Finished loading packages")
print("_______Setting paths________")
# paths
HOME = os.path.expanduser("~")
LAB_root = os.path.join(HOME, "Box", "CoganLab")
PN_path = os.path.join(LAB_root, "BIDS-1.3_PictureNaming", "BIDS")
print(PN_path)

# layout is a lightweight container for all files in a BIDS directory
layout = BIDSLayout(PN_path, derivatives=True)

subjects = layout.get(return_type="id", target="subject")
print(subjects)
not_done = []

print("paths and layout set")

########## Focusing on D76 ###############
subjects = ['D0077']

for sub in subjects:
    if '75' in sub:
        continue
    
    try:
         # load data
        filt = raw_from_layout(layout.derivatives["derivatives/clean"], subject = sub, desc = 'clean', extension = '.edf', preload=False)

        ## Crop raw data to minimize processing time
        good = crop_empty_data(filt, ).copy()

        if "Trigger" in filt.ch_names:
                filt.drop_channels(["Trigger"])

        # mark channel outliers as bad, only need to do once
        # good.info['bads'] = channel_outlier_marker(good, 3, 2)
        print("Dropping bad channels: {}".format(filt.info['bads']))
        # Drop the bad channels, load data, do common average referencing
        good.drop_channels(filt.info['bads'])
        good.load_data()

        ch_type = filt.get_channel_types(only_data_chs=True)[0]
        good.set_eeg_reference(ref_channels="average", ch_type=ch_type)

        save_dir = os.path.join(layout.root, 'derivatives', 'spec', 'multitaper', sub)
        if not os.path.exists(save_dir):
            os.makedirs(save_dir)

        print("_____________Running multitaper spectrograms_____________")
        for epoch, t, name in zip(
                    ("StartCue", "Stimulus/image", "Stimulus/text", "Stimulus/sound", "GoCue/ListenSpeak", "Response"),
                    ((-0.5, 0.5), (-0.5, 2), (-0.5, 2), (-0.5, 2), (-1, 2), (-1, 1)),
                    ("start", "stim_vis", "stim_text", "stim_aud", "go", "resp", )):
                t1 = t[0] - 0.5
                t2 = t[1] + 0.5
                trials = trial_ieeg(good, epoch, (t1, t2), preload=True)
                outliers_to_nan(trials, outliers=10)
                freq = np.linspace(0.5, 200, num=80) # change to 200
                kwargs = dict(average=False, n_jobs=-2, freqs=freq, return_itc=False,
                            n_cycles=freq/2, time_bandwidth=4,
                            # n_fft=int(trials.info['sfreq'] * 2.75),
                            decim=20, )
                            # adaptive=True)

                spectra = trials.compute_tfr(method="multitaper",  **kwargs)
                del trials
                crop_pad(spectra, "0.5s")
                if name == "start":
                    base = spectra.average(lambda x: np.nanmean(x, axis=0), copy=True)
                    base = base.crop(-0.5, 0) # try a baseline before timepoint 0? check notes

                spectra = spectra.average(lambda x: np.nanmean(x, axis=0), copy=True)
                rescale(spectra._data, base._data, mode='ratio', axis=-1)

                # new
                #spectra = rescale(spectra_1, base, copy=True, mode='ratio').average(
                    # lambda x: np.nanmean(x, axis=0), copy=True)

                fnames = [os.path.relpath(f, layout.root) for f in good.filenames]
                spectra.info['subject_info']['files'] = tuple(fnames)
                spectra.info['bads'] = good.info['bads']
                filename = os.path.join(save_dir, f'{name}-tfr.h5')
                mne.time_frequency.write_tfrs(filename, spectra, overwrite=True)
    except:
         print("Skipping patient {}".format(sub))
         not_done.append(sub)


print("_____________________SUBJECTS NOT COMPLETED________________")
print(not_done)
          
    
