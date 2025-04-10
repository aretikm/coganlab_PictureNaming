import logging # FIGURE OUT LOGGING
logging.basicConfig(filename="grouping.log", level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

import utils.group as group
import utils.config as config
import utils.preproc_helpers as ph

from ieeg.io import get_data


from itertools import product
# for running many conds
plot_onsets = True
debug = False

sig = {} # holds the set of significant electrode indices

# all base epochs
epochs = tuple(e for e in list(map("/".join, product(["Stimulus"], ["image", "sound", "text"], ['JustListen', 'ListenSpeak']))))
ep = ph.zip_epochs(epochs)
e, t, names = zip(*ep)


if not plot_onsets:
    names.append("pre_resp")

layout = get_data("PictureNaming", root=config.LAB_root)
print(layout)


if not debug:
    for name in names:
        logging.info(f"Loading stats for {name}")

        data = group.load_stats(layout, 'mask', name)
        
        # data_sig is len significant,
        # sorted_idx is indices in data,
        # chans_idx is indices in LARGE dataset
        if name == "pre_resp":
            data, _, chans_idx = group.sort_onsets(data, time_range=(-0.5, 0))
        else:
            data, sorted_idx, chans_idx = group.sort_onsets(data) 
        
        sig[name] = chans_idx

        if plot_onsets:
            logging.info(f"Plotting sorted onsets for {name}")
            group.plot_onsets(layout, data, name)
else:
    cond = ''
    data = group.load_stats(layout, 'mask', cond)
    data, sorted_idx, chans_idx = group.sort_onsets(data)


## Get Conjunctions
print(sig.keys())

print("# aud JL: {}".format(len(sig['stim_sound_JL'])))
print("# pre_resp: {}".format(len(sig['pre_resp'])))


stim_aud_pre_resp = sig['stim_sound_JL'] & sig['pre_resp']
print("# conjunction: {}".format(len(stim_aud_pre_resp)))