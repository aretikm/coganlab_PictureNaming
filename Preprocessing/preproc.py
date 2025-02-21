# Preprocessing Pipeline
# Preprocessing handler

# imports
import Preprocessing.utils.preproc_helpers as preproc_helpers
import os
from itertools import product
from ieeg.io import get_data

HOME = os.path.expanduser("~")
LAB_root = os.path.join(HOME, "Box", "CoganLab")
opts = []
############# MAKE THIS WORK BETTER, MAYBE CMD LINE OPT? ####################
general = False
if general:
    ep = ('StartCue', 'Stimulus/image', 'Stimulus/text', 'Stimulus/sound', 'GoCue/ListenSpeak', 'Response')

else:
    #Potentially don't need to map gocue to all
    ep = tuple(e for e in ["StartCue"] + list(map("/".join, product(["Stimulus", "GoCue/ListenSpeak", "Response"], ["image", "sound", "text"]))))

# get layout
layout = get_data("PictureNaming", root=LAB_root)
# option to do all subjects or just one subject
# option for type of processing to do


# if linefilt
    # load raw data
    # do linefiltering
    # currently doing 60hz AND setting freqs = None
preproc_helpers.line_filter_wrapper(layout, sub)

## Load clean data if anything more than linefilt in options
# good is RawEDF - loaded
good = preproc_helpers.load_data_wrapper(layout, sub, deriv="clean", car=True, mark_chans=False)


# if wavelet
    # run wavelet spectrograms
    # options: epoch, t, name stuff
    # output - tfr
        # option - plot
epochs = preproc_helpers.zip_epochs(ep)
preproc_helpers.run_wavelet_spec(layout, sub, good, epochs, plot=True)

# if multitaper
    # run multitaper spectrogram
    # options: epoch, t, name stuff
    # output - tfr
        # option - plot
preproc_helpers.run_multitaper_spec(layout, sub, good, epochs, plot=True)

# gamma perm


# High Gamma Filter and Epoch
#   plus option to plot


