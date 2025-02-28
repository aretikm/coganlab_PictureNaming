# Preprocessing Pipeline
# Preprocessing handler

# imports
import utils.preproc_helpers as ph
import os
from itertools import product
from ieeg.io import get_data

HOME = os.path.expanduser("~")
LAB_root = os.path.join(HOME, "Box", "CoganLab")

BAD_PATIENTS = ['D0076', 'D0081', 'D0082', 'D0090', 'D0092', 'D00103', 'D115'] #check excel
print("Removing patients from analysis: {}".format(BAD_PATIENTS))

# get layout
layout = get_data("PictureNaming", root=LAB_root)
print(layout)
# option to do all subjects or just one subject
# option for type of processing to do

subjects = layout.get(return_type="id", target="subject")
subjects = [s for s in subjects if s not in BAD_PATIENTS]

################ ITEMS TO RUN ##################
opt = {}
for sub in subjects:
    opt[sub] = ['gamma']

print(opt)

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
            ph.run_gamma_perm(layout, sub, good, epochs, plot=True)



