import logging # FIGURE OUT LOGGING
logging.basicConfig(filename="grouping.log", level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

import utils.group as group
import utils.config as config
import utils.preproc_helpers as ph

from ieeg.io import get_data


from itertools import product

epochs = tuple(e for e in list(map("/".join, product(["Stimulus"], ["image", "sound", "text"], ['JustListen', 'ListenSpeak']))))
ep = ph.zip_epochs(epochs)
e, t, names = zip(*ep)
print(names)

layout = get_data("PictureNaming", root=config.LAB_root)
print(layout)

# for running many conds
plot_onsets = False
debug = False
cond =  "stim_text"
if plot_onsets:
    if not debug:
        for name in names:
            logging.info(f"Loading stats for {name}")
            data = group.load_stats(layout, 'mask', name)
            logging.info(f"Sorting and plotting onsets for {name}")
            # data_sig is len significant,
            # sorted_idx is indices in data,
            # chans_idx is indices in LARGE dataset
            data, sorted_idx, chans_idx = group.sort_onsets(data) 
            group.plot_onsets(layout, data, name)
    else:
        data = group.load_stats(layout, 'mask', cond)
        data, sorted_idx, chans_idx = group.sort_onsets(data)


sig = {}

# load response but only .5 seconds before response onset
data = group.load_stats(layout, 'mask', 'resp')
data, _, chans_idx = group.sort_onsets(data, time_range=(-0.5, 0))
group.plot_onsets(layout, data, 'pre_resp')
sig['pre_resp'] = chans_idx

if not debug:
    # load the significant indices into a dictionary
    # dictionary is sig[condition name] = set([significant indices])
    for name in names:
        logging.info(f"Loading stats for {name}")
        data = group.load_stats(layout, 'mask', name)
        _, _, chans_idx = group.sort_onsets(data)
        sig[name] = chans_idx
else: #DEBUGGING
    data = group.load_stats(layout, "mask", cond)
    _, _, chans_idx = group.sort_onsets(data)
    sig[cond] = chans_idx
    print(sig)
    print(type(sig[cond]))
    print(len(sig[cond]))


## Get Conjunctions
print(sig.keys())

print("# aud JL: {}".format(len(sig['stim_sound_JL'])))
print("# pre_resp: {}".format(len(sig['pre_resp'])))


stim_aud_pre_resp = sig['stim_sound_JL'] & sig['pre_resp']
print("# conjunction: {}".format(len(stim_aud_pre_resp)))