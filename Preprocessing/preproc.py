# Preprocessing Pipeline
# Preprocessing handler

# imports
import Preprocessing.utils.preproc_helpers as preproc_helpers

opts = []
# get layout
layout = preproc_helpers.get_bids_layout("PictureNaming", 1.3)
layout.get(return_type="id", target="subject")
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
ep = ('StartCue', 'Stimulus/image', 'Stimulus/text', 'Stimulus/sound', 'GoCue/ListenSpeak', 'Response')
epochs = preproc_helpers.zip_epochs(ep)
preproc_helpers.run_wavelet_spec(layout, sub, good, epochs, plot=True)

# if multitaper
    # run multitaper spectrogram
    # options: epoch, t, name stuff
    # output - tfr
        # option - plot
preproc_helpers.run_multitaper_spec(layout, sub, good, epochs, plot=True)

# gamma perm
    # needs some fixing, check Aaron's script out

# High Gamma Filter and Epoch
#   plus option to plot


