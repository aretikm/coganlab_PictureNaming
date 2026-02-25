# %%

# setting paths, loading layout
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
import os
from ieeg.io import raw_from_layout, update
import config
from ieeg.navigate import channel_outlier_marker
from ieeg.io import get_data
print("DONE IMPORTING")

layout = get_data("PictureNaming", root=config.LAB_root)
print(layout)
# %%
# IF haven't done channel outlier removal yet
subs = ['D0118', 'D0126', 'D0129', 'D0130', 'D0131', 'D0134', 'D0135', 'D0137', 'D0138', 'D0139']
for sub in subs:
    raw = raw_from_layout(layout.derivatives[("derivatives/" + deriv)],subject=sub, desc=deriv, extension='.edf', preload=False)
    raw.info['bads'] = channel_outlier_marker(raw, 3, 2)
    update(raw, layout, "auto-detected from channel_outlier_marker")
    del raw

# %%

sub = 'D0138'
deriv='clean'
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

# raw.info['bads'] = channel_outlier_marker(raw, 3, 2)
# update(raw, layout, "auto-detected from channel_outlier_marker")

all_bad = list(raw.info['bads'])

# %%

names = []
for i in range(1, 13):
    n = 'LTPI' + str(i)
    names.append(n)

all_bad.extend(names)
print(all_bad)

# %%
# Update bads
raw.info.update(bads=[b for b in all_bad if b in raw.ch_names])

# update(raw, layout, "muscle")
update(raw, layout, "noisy")

# %%
rands = ['Fp1', 'Fp2', 'F3', 'F4', 'C3', 'C4', 'P3', 'P4', 'F7', 'F8', 'T3', 'T4', 'T5', 'T6', 'O1', 'O2', 
         'Fz', 'Cz', 'Pz']

# %%
# Remove names from all_bad
names = []
for i in (range(1, 18)):
    n = 'LTPI' + str(i)
    names.append(n)
names_to_remove = names

# If your array is called arr (e.g., all_bad or spec.ch_names)
all_bad = [x for x in all_bad if x not in names_to_remove]

# %%

# update names back to good: 
goods = ['LTMS11', 'LTMS13', 'LTMS15']
fnames = spec.info['subject_info'].get('files', None)
all_bad = [x for x in all_bad if x not in goods]
import os
for i, file in enumerate(fnames):
    fname = os.path.join(layout.root, file)
    update(fname, channels=goods, status='good', verbose=None)

#%%
########################### FIXING BAD CHANNELS FROM .tsv FILE ###########################


# %% Load data to set bad channels
import os
import pandas as pd
import glob
sub = 'D0139'

deriv='clean'
raw = raw_from_layout(layout.derivatives[("derivatives/" + deriv)],
                          subject=sub, desc=deriv,
                          extension='.edf', preload=False)
all_bad = list(raw.info['bads'])
print(all_bad)


#%% If pulling bad channels from .tsv file

bad_root = os.path.join(layout.root, "derivatives", "recovered_channels")
bad_path = os.path.join(bad_root, f"sub-{sub}", "bad_channels.tsv")
bad_df = pd.read_csv(bad_path, sep="\t")
all_bad.extend(bad_df["name"].tolist())
print(all_bad)
# %%
# Update bads
raw.info.update(bads=[b for b in all_bad if b in raw.ch_names])

# update(raw, layout, "muscle")
update(raw, layout, "noisy")
# %%
