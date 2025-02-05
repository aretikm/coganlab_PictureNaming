
import os
import sys

os.environ["QT_QPA_PLATFORM_PLUGIN_PATH"] = os.path.join(os.path.dirname(sys.executable), "Library", "plugins", "platforms")

import mne
import datetime
import numpy as np
from ieeg.navigate import crop_empty_data, channel_outlier_marker, trial_ieeg, outliers_to_nan
from ieeg.mt_filter import line_filter
from ieeg.io import get_data, raw_from_layout, save_derivative, update
from ieeg.calc import stats, scaling
from ieeg.calc.scaling import rescale
from ieeg.viz.ensemble import chan_grid
from ieeg.timefreq.utils import crop_pad, wavelet_scaleogram
from ieeg.timefreq import gamma, utils
from ieeg.viz.parula import parula_map
from matplotlib import pyplot as plt
from bids import BIDSLayout 

HOME = os.path.expanduser("~")
LAB_root = os.path.join(HOME, "Box", "CoganLab")
PN_path = os.path.join(LAB_root, "BIDS-1.3_PictureNaming", "BIDS")

print("PN path: {}".format(PN_path))

# layout is a lightweight container for all files in a BIDS directory
layout = BIDSLayout(PN_path, derivatives=True)
print(layout)

# gets all subject ids in layout container
subjects = layout.get(return_type="id", target="subject")
print(subjects)
not_ready = ['D0075', 'D0076', 'D0081', 'D0082', 'D0090', 'D0092', 'D0103', 'D115']
done = ['D0077', 'D0079', 'D0080', 'D0084', 'D0085', 'D0086', 'D0088', 'D0091', 'D0093', 'D0094']
#sub = 'D0093'
not_done = []

for sub in subjects:
    if sub in not_ready:
        print("Skipping patient {}".format(sub))
        continue
    if sub in done:
        print("Patient {} already completed".format(sub))
        continue
# load data
    try:
        raw = raw_from_layout(layout.derivatives['derivatives/clean'], subject=sub, desc="clean", extension = '.edf', preload=False)

        # drop trigger channel and bad chans
        if "Trigger" in raw.ch_names:
            raw.drop_channels(["Trigger"])

        print("Dropping bad channels: {}".format(raw.info['bads']))
        good = raw.copy().drop_channels(raw.info['bads'])
        good.load_data()

        # CAR referencing
        ch_type = raw.get_channel_types(only_data_chs=True)[0]
        good.set_eeg_reference(ref_channels="average", ch_type=ch_type)
        print("CAR-ed")

        del raw

        # Set directories
        stats_dir = os.path.join(layout.root, 'derivatives', 'stats', sub)
        gamma_dir = os.path.join(layout.root, 'derivatives', 'gamma', sub)
        if not os.path.exists(stats_dir):
            os.makedirs(stats_dir)
        if not os.path.exists(gamma_dir):
            os.makedirs(gamma_dir)

        # get epochs
        #  zip(
        #       ("StartCue", "Stimulus/image", "Stimulus/text", "Stimulus/sound", "GoCue/ListenSpeak", "Response"),
        #       ((-0.5, 0.5), (-0.5, 2), (-0.5, 2), (-0.5, 2), (-1, 2), (-1, 1)),
        #       ("start", "stim_vis", "stim_text", "stim_aud", "go", "resp", ))

        # All for now
        gamma_epoch = zip(
            ("StartCue", "Stimulus/image", "Stimulus/text", "Stimulus/sound", "GoCue/ListenSpeak", "Response"),
            ((-0.5, 0.5), (-0.5, 2), (-0.5, 2), (-0.5, 2), (-1, 2), (-1, 1)),
            ("start", "stim_vis", "stim_text", "stim_aud", "go", "resp")
        )
        baseline = "StartCue"

        for epoch_phase, t_phase, tag_phase in gamma_epoch:
            out = []

            # extract gamma
            for epoch, t, tag in zip((baseline, epoch_phase),
                                    ((-0.5,0), t_phase),
                                    ('Baseline', tag_phase)):
                times = [None, None]
                times[0] = t[0] - 0.5
                times[1] = t[1] + 0.5
                trials = trial_ieeg(good, epoch, times, preload=True)
                outliers_to_nan(trials, outliers=10)

                gamma.extract(trials, copy=False, n_jobs=-1)
                utils.crop_pad(trials, "0.5s")
                trials.resample(100)
                trials.filenames = good.filenames
                out.append(trials)
                del trials

            # get and cut baseline
            base = out.pop(0)

            # permutation parameters
            nperm = 100000

            # run permutation: pool gamma
            mask = dict() # mask is a bool array marking time points where significant cluster was found
            data = []
            sig2 = base.get_data(copy = True)

            epoch = out[0]
            t = t_phase
            tag = tag_phase

            sig1 = epoch.get_data(tmin=t[0], tmax=t[1], copy=True)

            # time-perm: test whether signal is greater than baseline, one-tailed t-test
            mask[tag], p_act = stats.time_perm_cluster(
                sig1, sig2, p_thresh=0.05, axis=0, tails=1, n_perm=nperm, n_jobs=-10, ignore_adjacency=1
            )

            # epoch_mask holds significance mask over time
            #       - stores which time points have significant differences between conditions
            #       - plotting mask - visualize sig time windows in gamma band
            #       - mask saved as .fif
            epoch_mask = mne.EvokedArray(mask[tag], epoch.average().info, tmin=t[0])

            #utils.batch.plot_save_gammamask(mask[tag], epoch_mask, gamma_dir, f'{tag}.jpg')
            # plot gamma mask
            fig, ax = plt.subplots()
            ax.imshow(mask[tag], cmap='Reds')
            channel_names = epoch_mask.ch_names[::5]
            ax.set_yticks(range(0, len(channel_names)*5, 5))
            ax.set_yticklabels(channel_names)
            time_stamps = epoch_mask.times[::20]
            ax.set_xticks(range(0, len(time_stamps)*20, 20))
            ax.set_xticklabels(time_stamps)
            try:
                zero_time_index = np.where(epoch_mask.times == 0)[0][0]
                ax.axvline(x=zero_time_index, color='black', linestyle='--', linewidth=1)
            except Exception as e:
                print('No zero time found')
            fig.savefig(os.path.join(gamma_dir, f'{tag}.jpg'), dpi=300)
            plt.close(fig)

            # baseline correction
            power = scaling.rescale(epoch, base, 'mean', copy=True)
            z_score = scaling.rescale(epoch, base, 'zscore', copy=True)

            # calculate the p_vals
            p_vals = mne.EvokedArray(p_act, epoch_mask.info, tmin=t[0])

            data.append((tag, epoch_mask.copy(), power.copy(), z_score.copy(), p_vals.copy()))

            # save stats
            for tag, epoch_mask, power, z_score, p_vals in data:
                power.save(stats_dir + f"/{tag}_power-epo.fif", overwrite=True,fmt='double')
                z_score.save(stats_dir + f"/{tag}_zscore-epo.fif", overwrite=True,fmt='double')
                epoch_mask.save(stats_dir + f"/{tag}_mask-ave.fif", overwrite=True)
                p_vals.save(stats_dir + f"/{tag}_pval-ave.fif", overwrite=True)
            
            base.save(stats_dir + f"/base-epo.fif", overwrite=True)
            del data, sig1, sig2, base, mask

            # later - run permutation to contrast gamma between conditions
    except:
        not_done.append(sub)

print("____________________SUBJECTS NOT COMPLETED___________________")
print(not_done)