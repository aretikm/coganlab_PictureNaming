import logging # FIGURE OUT LOGGING
logging.basicConfig(filename="grouping.log", level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

import utils.group as group
import utils.config as config
import utils.preproc_helpers as ph

from ieeg.io import get_data
import os

from itertools import product
# for running many conds
plot_onsets = False
plot_brains = True
debug = False

sig = {} # holds the set of significant electrode indices

# all base epochs
epochs = tuple(e for e in ["Response"] + ["GoCue"] + list(map("/".join, product(['Stimulus/image', 'Stimulus/text', 'Stimulus/sound'], ['JustListen', 'ListenSpeak']))))
ep = ph.zip_epochs(epochs)
e, t, names = zip(*ep)

conds = list(names)
conds.append("pre_resp")
conds.append("post_aud")

layout = get_data("PictureNaming", root=config.LAB_root)
print(layout)


if not debug:
    for cond in conds:
        logging.info(f"Loading stats for {cond}")

        # data_sig is len significant,
        # sorted_idx is indices in data,
        # chans_idx is indices in LARGE dataset
        if cond == "pre_resp": # 0.5s before resp onset
            data_orig = group.load_stats(layout, 'mask', "resp")
            data, _, chans_idx = group.sort_onsets(data_orig, time_range=(-0.5, 0))
        elif cond == "post_aud": # 0.55 second after stimulus onset - JL condition
            # shortest aud stim is 0.55 seconds and I don't want any delay condition
            data_orig = group.load_stats(layout, 'mask', 'stim_sound_JL')
            data, _, chans_idx = group.sort_onsets(data_orig, time_range=(0, 0.55))
        else:
            data_orig = group.load_stats(layout, 'mask', cond)
            data, sorted_idx, chans_idx = group.sort_onsets(data_orig) 
        
        sig[cond] = chans_idx

        if plot_onsets:
            logging.info(f"Plotting sorted onsets for {cond}")
            group.plot_onsets(layout, data, cond)
        if plot_brains:
            col = group.get_color(cond)
            fig = group.plot_brain(data_orig, chans_idx, col)
            group.save_brain_plots(layout, fig, cond)
else:
    cond = ''
    data = group.load_stats(layout, 'mask', cond)
    data, sorted_idx, chans_idx = group.sort_onsets(data)


subs = group.get_unique_subs(data.labels[0])

## Get Conjunctions
print(sig.keys())

print("# aud JL: {}".format(len(sig['stim_sound_JL'])))
# TESTING - WORKS move on to plots
#group.plot_brain(layout, data_orig, sig['stim_sound_JL'], (0,0,0))
# print("# pre_resp: {}".format(len(sig['pre_resp'])))
# stim_aud_pre_resp = sig['stim_sound_JL'] & sig['pre_resp']
# print("# conjunction: {}".format(len(stim_aud_pre_resp)))
