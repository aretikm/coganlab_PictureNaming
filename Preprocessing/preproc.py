# Preprocessing Pipeline
# Preprocessing handler

# imports
import utils.preproc_helpers as ph
import os
from itertools import product
from ieeg.io import get_data
import logging # FIGURE OUT LOGGING
print("imports done")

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

BAD_PATIENTS = ['D0075', 'D0076', 'D0081', 'D0082', 'D0090', 'D0092', 'D0103', 'D115'] #check excel
print("Removing patients from analysis: {}".format(BAD_PATIENTS))


DONE_PATIENTS = ['D0077', 'D0079', 'D0080', 'D0085']
print("Done Individually: {}".format(DONE_PATIENTS))
subjects = layout.get(return_type="id", target="subject")
subjects = [s for s in subjects if s not in BAD_PATIENTS]
subjects = [s for s in subjects if s not in DONE_PATIENTS]

# IF ONLY RUNNING SINGLE PATIENT
subjects = ['D0091']
################ ITEMS TO RUN ##################
# option to do all subjects or just one subject
# option for type of processing to do
opt = {}
opt["Subjects"] = {}
for sub in subjects:
    opt["Subjects"][sub] = ['gamma']


opt["Debug"] = 1 # debug = 1 will run script without try and except blocks to diagnose errors
opt["General"] = 0 # General = 1 will not split epochs by modality. General = 0 will split epochs by modality (vis, aud, text)
print(opt)

not_done = [] # REMOVE THIS ONCE LOGGING IS FIXED

############# MAKE THIS WORK BETTER, MAYBE CMD LINE OPT? ####################
general = False
if general:
    epochs = ('StartCue', 'Stimulus/image', 'Stimulus/text', 'Stimulus/sound', 'GoCue/ListenSpeak', 'Response')

else:
    #Potentially don't need to map gocue to all
    epochs = tuple(e for e in ["StartCue"] + list(map("/".join, product(["Stimulus", "GoCue/ListenSpeak", "Response"], ["image", "sound", "text"]))))


for sub, task_list in opt["Subjects"].items():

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

        try:
            good = ph.load_data_wrapper(layout, sub, deriv="clean", car=True, mark_chans=False)
        except Exception as e:
            if opt["Debug"]:
                print(f"Error Loading data for patient {sub}: {e}")
                raise e
            else:
                not_done.append({sub: "Loading error"})
                continue
        print("Data Loaded")

        # if wavelet
            # run wavelet spectrograms
            # options: epoch, t, name stuff
            # output - tfr
                # option - plot
        if sub_task == 'wavelet':
            print("Running Wavelet")
            try:
                ph.run_wavelet_spec(layout, sub, good, epochs, plot=True)
            except Exception as e:
                if opt["Debug"]:
                    print(f"Error running gamma perm for patient {sub}: {e}")
                    raise e
                else:
                    not_done.append({sub: "Gamma error"})
                    continue

        # if multitaper
            # run multitaper spectrogram
            # options: epoch, t, name stuff
            # output - tfr
                # option - plot
        if sub_task == 'multitaper':
            print("Running multitaper")
            try:
                ph.run_multitaper_spec(layout, sub, good, epochs, plot=True)
            except Exception as e:
                if opt["Debug"]:
                    print(f"Error running gamma perm for patient {sub}: {e}")
                    raise e
                else:
                    not_done.append({sub: "Gamma error"})
                    continue

        # gamma perm
        if sub_task == 'gamma':
            print("Running Gamma")
            try:
                ph.run_gamma_perm(layout, sub, good, epochs, plot=True)
            except Exception as e:
                if opt["Debug"]:
                    print(f"Error running gamma perm for patient {sub}: {e}")
                    raise e
                else:
                    not_done.append({sub: "Gamma error"})
                    continue


print("NOT COMPLETED: {}".format(not_done))
