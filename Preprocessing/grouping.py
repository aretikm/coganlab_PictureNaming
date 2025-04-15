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
plot_brains = False
debug = False
print_lengths = True

sig = {} # holds the set of significant electrode indices

# all base epochs
epochs = tuple(e for e in ["Response"] + ["GoCue"] + list(map("/".join, product(['Stimulus/image', 'Stimulus/text', 'Stimulus/sound'], ['JustListen', 'ListenSpeak']))))
ep = ph.zip_epochs(epochs)
e, t, names = zip(*ep)

conds = list(names)
conds.append("pre_resp")
conds.append("post_aud")
conds.append("post_image")
conds.append("post_text")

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
        elif cond == "post_image": # 1 second after stimulus onset - JL condition
            # all images shown for 1 second
            data_orig = group.load_stats(layout, 'mask', 'stim_image_JL')
            data, _, chans_idx = group.sort_onsets(data_orig, time_range=(0, 1))
        elif cond == "post_text": # 1 second after stimulus onset - JL condition
            # all text stim displayed for 1 second
            data_orig = group.load_stats(layout, 'mask', 'stim_text_JL')
            data, _, chans_idx = group.sort_onsets(data_orig, time_range=(0, 1))
        else:
            data_orig = group.load_stats(layout, 'mask', cond)
            data, sorted_idx, chans_idx = group.sort_onsets(data_orig) 
        
        sig[cond] = chans_idx

        if plot_onsets:
            logging.info(f"Plotting sorted onsets for {cond}")
            group.plot_onsets(layout, data, cond)
        if plot_brains:
            col = group.get_color(cond)
            fig = group.plot_brain(data_orig, chans_idx, cond_col=col)
            group.save_brain_plots(layout, fig, cond)
else:
    cond = ''
    data = group.load_stats(layout, 'mask', cond)
    data, sorted_idx, chans_idx = group.sort_onsets(data)


subs = group.get_unique_subs(data.labels[0])

if print_lengths:
    for key in sig.keys():
        print(f"# {key}: {len(sig[key])}")


##########CONJUNCTIONS############
sensorimotor_aud = sig['post_aud'] & sig['pre_resp']
fig = group.plot_brain(data_orig, sensorimotor_aud, (0, 0.5, 0.5))
group.save_brain_plots(layout, fig, 'sensorimotor_aud')

sensorimotor_image = sig['post_image'] & sig['pre_resp']
fig = group.plot_brain(data_orig, sensorimotor_image, (0, 0.5, 1))
group.save_brain_plots(layout, fig, 'sensorimotor_image')

sensorimotor_text = sig['post_text'] & sig['pre_resp']
fig = group.plot_brain(data_orig, sensorimotor_text, (1, 0, 0.5))
group.save_brain_plots(layout, fig, 'sensorimotor_text')


sensorimotor_all_conds = sig['pre_resp'] & sig['post_aud'] & sig['post_image'] & sig['post_text']
col = group.get_color('sensorimotor')
fig = group.plot_brain(data_orig, sensorimotor_all_conds, col)
group.save_brain_plots(layout, fig, 'sensorimotor_all_conds')