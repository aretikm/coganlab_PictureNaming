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
for name in names:
    logging.info(f"Loading stats for {name}")
    data = group.load_stats(layout, 'mask', name)
    logging.info(f"Sorting and plotting onsets for {name}")
    data, sorted_idx, chans_idx = group.sort_onsets(data)
    group.plot_onsets(layout, data, name, sorted_idx)

# cond =  "stim_sound"
# data = group.load_stats(layout, 'mask', cond)



