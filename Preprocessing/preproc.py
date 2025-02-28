# Preprocessing Pipeline
# Preprocessing handler

# imports
import utils.preproc_helpers as ph
import os
from itertools import product
from ieeg.io import get_data
import logging # FIGURE OUT LOGGING


HOME = os.path.expanduser("~")
LAB_root = os.path.join(HOME, "Box", "CoganLab")

# get layout
layout = get_data("PictureNaming", root=LAB_root)
print(layout)


################# LOGGING - FIGURE OUT ###################
# log_fname = os.path.join(layout.root, "logs")
# if not os.path.exists(log_fname):
#     os.makedirs(log_fname)

# log_lev = logging.INFO ######## CMD LINE OPT TO RUN DEBUG OR NOT

# fname = os.path.join(log_fname, "preproc.log")
# print(fname)
# logging.basicConfig(filename=fname, level=log_lev)
# file_handler = logging.FileHandler(fname)

BAD_PATIENTS = ['D0075', 'D0076', 'D0081', 'D0082', 'D0090', 'D0092', 'D00103', 'D115'] #check excel
print("Removing patients from analysis: {}".format(BAD_PATIENTS))

subjects = layout.get(return_type="id", target="subject")
subjects = [s for s in subjects if s not in BAD_PATIENTS]

# IF ONLY RUNNING SINGLE PATIENT
subjects = ['D0077']

################ ITEMS TO RUN ##################
# option to do all subjects or just one subject
# option for type of processing to do
opt = {}
for sub in subjects:
    opt[sub] = ['gamma']

print(opt)
not_done = [] # REMOVE THIS ONCE LOGGING IS FIXED

############# MAKE THIS WORK BETTER, MAYBE CMD LINE OPT? ####################
general = False
if general:
    epochs = ('StartCue', 'Stimulus/image', 'Stimulus/text', 'Stimulus/sound', 'GoCue/ListenSpeak', 'Response')

else:
    #Potentially don't need to map gocue to all
    epochs = tuple(e for e in ["StartCue"] + list(map("/".join, product(["Stimulus", "GoCue/ListenSpeak", "Response"], ["image", "sound", "text"]))))


for sub, task_list in opt.items():

    print("RUNNING PATIENT {}".format(sub))
    for sub_task in task_list:
        print("RUNNING TASK {}".format(sub_task))
        # if linefilt
            # load raw data
            # do linefiltering
            # currently doing 60hz AND setting freqs = None
        if sub_task == 'line':
            ph.line_filter_wrapper(layout, sub)
            continue

        ## Load clean data if anything more than linefilt in options
        # good is RawEDF - loaded
        print("Loading Data")
        good = ph.load_data_wrapper(layout, sub, deriv="clean", car=True, mark_chans=False)
        print("Data Loaded")

        # if wavelet
            # run wavelet spectrograms
            # options: epoch, t, name stuff
            # output - tfr
                # option - plot
        if sub_task == 'wavelet':
            ph.run_wavelet_spec(layout, sub, good, epochs, plot=True)

        # if multitaper
            # run multitaper spectrogram
            # options: epoch, t, name stuff
            # output - tfr
                # option - plot
        if sub_task == 'multitaper':
            ph.run_multitaper_spec(layout, sub, good, epochs, plot=True)

        # gamma perm
        if sub_task == 'gamma':
            print("Running Gamma")
            # try:
            ph.run_gamma_perm(layout, sub, good, epochs, plot=True)
            # except:
                # not_done.append(sub)


# print("NOT COMPLETED: {}".format(not_done))
