import logging # FIGURE OUT LOGGING
logging.basicConfig(filename="grouping.log", level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

import utils.group as group
import utils.config as config
import utils.preproc_helpers as ph

from ieeg.io import get_data


from itertools import product

epochs = tuple(e for e in list(map("/".join, product(["Stimulus"], ["image", "sound", "text"], ['JustListen', 'ListenSpeak']))))
epochs = tuple(list(epochs) + ["Response"])
ep = ph.zip_epochs(epochs)
e, t, names = zip(*ep)
print(names)

layout = get_data("PictureNaming", root=config.LAB_root)
print(layout)

# for running many conds
plot_onsets = False
debug = True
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