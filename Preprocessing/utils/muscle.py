import mne.time_frequency
from ieeg.viz.ensemble import chan_grid
from ieeg.viz.parula import parula_map
from ieeg.io import get_data, update, get_bad_chans
import os
import matplotlib.pyplot as plt
from bids import BIDSLayout 

import group as group
import config as config
import preproc_helpers as ph

from ieeg.io import get_data


HOME = os.path.expanduser("~")
LAB_root = os.path.join(HOME, "Box", "CoganLab")
PN_path = os.path.join(LAB_root, "BIDS-1.3_PictureNaming", "BIDS")
print(PN_path)


layout = get_data("PictureNaming", root=config.LAB_root)
print(layout)

sub = 'D0123'
## LOAD DATA AND DO CHANNEL OUTLIER REMOVAL
# good = ph.load_data_wrapper(layout, sub, 'clean', 0, 1)
# good = ph.load_data_wrapper(layout, sub, 'clean', 0, 0)
# update(good, layout, "outlier_removal")

filename = os.path.join(layout.root, 'derivatives', 'spec', 'wavelet', sub, f'resp-tfr.h5')
spec = mne.time_frequency.read_tfrs(filename)
info_file = os.path.join(layout.root, spec.info['subject_info']['files'][0])
all_bad = get_bad_chans(info_file)
spec.info.update(bads=[b for b in all_bad if b in spec.ch_names])
import matplotlib as mpl
figs = chan_grid(spec, size=(20, 10), vlim=(-2, 2), cmap=parula_map, show=True, yscale="log")

# fig_path = os.path.join(layout.root, 'derivatives', 'spec', 'wavelet', sub, 'figs')
# if not os.path.exists(fig_path):
#     os.makedirs(fig_path)


update(spec, layout, "muscle")

names = []
for i in (range(1, 16)):
    n = 'LTLI' + str(i)
    names.append(n)

all_bad.extend(names)