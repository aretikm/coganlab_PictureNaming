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

# if wavelet
    # load clean data - raw from layout, no preload
    # drop trigger channel
    # crop empty data
    # remove bad channels
    # load good data, CAR
    # run wavelet spectrograms
    # options: epoch, t, name stuff
    # output - tfr
        # option - plot

# if multitaper
    # load clean data - raw from layout, no preload
    # drop trigger channel
    # crop empty data
    # remove bad channels
    # load good data, CAR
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


