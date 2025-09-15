from sys import platform
import sys
if platform == 'linux':
    directory ='/hpc/home/akm87/scripts/coganlab_PictureNaming'
elif platform == 'darwin':
    directory = '/Users/areti/Documents/Duke/CoganLab/coganlab_PictureNaming'
else:
    directory ='C:\\Users\\akm87\\Documents\\github\\coganlab_PictureNaming'
import os
utils = os.path.join(directory, 'Preprocessing', 'utils')
analysis = os.path.join(directory, 'Analysis')

sys.path.append(utils)
sys.path.append(analysis)
import mne.time_frequency
from ieeg.viz.ensemble import chan_grid
from ieeg.viz.parula import parula_map
from ieeg.io import get_data, update, get_bad_chans
import os
import matplotlib.pyplot as plt
from bids import BIDSLayout 
from ieeg.io import raw_from_layout, update
import group as group
import config as config
import preproc_helpers as ph

from ieeg.io import get_data
print("DONE IMPORTING")

layout = get_data("PictureNaming", root=config.LAB_root)
print(layout)

sub = 'D0121'
deriv='cleanWMusc'
## LOAD DATA AND DO CHANNEL OUTLIER REMOVAL
# good = ph.load_data_wrapper(layout, sub, 'clean', 0, 1)
# good = ph.load_data_wrapper(layout, sub, 'clean', 0, 0)
# update(good, layout, "outlier_removal")

# SPECS ISNT WORKING FOR US ANYMORE
# filename = os.path.join(layout.root, 'derivatives', 'spec', 'wavelet', sub, f'resp-tfr.h5')
# spec = mne.time_frequency.read_tfrs(filename)
# info_file = os.path.join(layout.root, spec.info['subject_info']['files'][0])
# desc = spec.info['description']
# all_bad = get_bad_chans(info_file)
# spec.info.update(bads=[b for b in all_bad if b in spec.ch_names])

# figs = chan_grid(spec, size=(20, 10), vlim=(-2, 2), cmap=parula_map, show=True, yscale="log")

# fig_path = os.path.join(layout.root, 'derivatives', 'spec', 'wavelet', sub, 'figs')
# if not os.path.exists(fig_path):
#     os.makedirs(fig_path)

# Instead, switching to using raw instead, will update files the same. Need to pull up figures from figures folder
raw = raw_from_layout(layout.derivatives[("derivatives/" + deriv)],
                          subject=sub, desc=deriv,
                          extension='.edf', preload=False)

all_bad = raw.info['bads']


names = []
for i in (range(1, 5)):
    n = 'LFP' + str(i)
    names.append(n)

all_bad.extend(names)


raw.info.update(bads=[b for b in all_bad if b in raw.ch_names])

rands = ['Fp1', 'Fp2', 'F3', 'F4', 'C3', 'C4', 'P3', 'P4', 'F7', 'F8', 'T3', 'T4', 'T5', 'T6', 'O1', 'O2', 
         'Fz', 'Cz', 'Pz']

# update(raw, layout, "muscle")
update(raw, layout, "noisy")


names = []
for i in (range(1, 16)):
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
