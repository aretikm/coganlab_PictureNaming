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
print("DONE IMPORTING")


HOME = os.path.expanduser("~")
# LAB_root = os.path.join(HOME, "Box", "CoganLab")
# PN_path = os.path.join(LAB_root, "BIDS-1.3_PictureNaming", "BIDS")
# print(PN_path)


layout = get_data("PictureNaming", root=config.LAB_root)
print(layout)

sub = 'D0093'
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
for i in (range(1, 15)):
    n = 'LTMM' + str(i)
    names.append(n)

all_bad.extend(names)


names_to_remove = names

# If your array is called arr (e.g., all_bad or spec.ch_names)
all_bad = [x for x in all_bad if x not in names_to_remove]


# update back to good: 
goods = ['LTMS11', 'LTMS13', 'LTMS15']
fnames = spec.info['subject_info'].get('files', None)
all_bad = [x for x in all_bad if x not in goods]
import os
for i, file in enumerate(fnames):
    fname = os.path.join(layout.root, file)
    update(fname, channels=goods, status='good', verbose=None)
