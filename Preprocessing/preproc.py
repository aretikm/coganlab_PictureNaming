# Preprocessing Pipeline
# Preprocessing handler

# imports
import helpers

opts = []
# get layout
layout = helpers.get_bids_layout("PictureNaming", 1.3)
layout.get(return_type="id", target="subject")
# option to do all subjects or just one subject
# option for type of processing to do


# if linefilt
    # load raw data
    # do linefiltering
    # currently doing 60hz AND setting freqs = None
helpers.line_filter_wrapper(layout, sub)

## Load clean data if anything more than linefilt in options
# good is RawEDF - loaded
good = helpers.load_data_wrapper(layout, sub, deriv="clean", car=True, mark_chans=False)


# if wavelet
    # run wavelet spectrograms
    # options: epoch, t, name stuff
    # output - tfr
        # option - plot
epochs = ('StartCue', 'Stimulus/image', 'Stimulus/text', 'Stimulus/sound', 'GoCue/ListenSpeak', 'Response')
run_wavelet_spec(layout, sub, good, epochs, plot=True)

# if multitaper
    # run multitaper spectrogram
    # options: epoch, t, name stuff
    # output - tfr
        # option - plot

# gamma perm
    # needs some fixing, check Aaron's script out

# CAR

# remove intermediates from mem

# High Gamma Filter and Epoch
#   plus option to plot


