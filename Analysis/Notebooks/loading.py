import sys
#directory ='/hpc/home/akm87/scripts/coganlab_PictureNaming/Preprocessing/utils/'
directory='/Users/areti/Documents/Duke/CoganLab/coganlab_PictureNaming/Preprocessing/utils/'
sys.path.append(directory)
import preproc_helpers as ph
import group as group
import config as config
import json
import os
import mne


from ieeg.io import get_data
from itertools import product
print('Imported modules')

layout = get_data("PictureNaming", root=config.LAB_root)
print("Got Layout")
sub = sys.argv[1]
print("Running subject {}".format(sub))

# ep = tuple( # ALL POSSIBLE
#             ["StartCue", "Response", "GoCue"] +
#             list(map("/".join, product(['Stimulus/image', 'Stimulus/text', 'Stimulus/sound', 'Stimulus/visual'], ['ListenSpeak', 'JustListen']))) +  
#             list(map("/".join, product(['Response/image', 'Response/text', 'Response/sound', 'Response/visual'], ['ListenSpeak'])))
#         )

ep = tuple(["StartCue", "Stimulus/image", "Stimulus/text", "Stimulus/sound"])

print('Loading data')
good = ph.load_data_wrapper(layout, sub, deriv="clean", car=True, mark_chans=False)
# Step 1: Extract events from annotations
events, event_id = mne.events_from_annotations(good)

# Step 2: Epoch the data (example: 0 to 1 sec around each event)
epochs = mne.Epochs(good, events, event_id=event_id, tmin=0.0, tmax=1.0, baseline=None)

# Step 3: Count trials
n_trials = len(epochs)
print(f"Number of trials: {n_trials}")

# # epochs, t, names = zip(*(ph.zip_epochs(ep)))
# epochs = ph.zip_epochs(ep)
# out = ph.extract_gamma(good, epochs, sub) # out is a dictionary

# print('gamma extracted')

# gamma_dir = os.path.join(layout.root, 'derivatives', 'gamma', sub)

# if not os.path.exists(gamma_dir):
#     os.makedirs(gamma_dir)

# for key, item in out.items():
#     print(f"Saving Key: {key}, Item: {item}")
#     item.save(os.path.join(gamma_dir, key + '_gamma.fif'), overwrite=True)