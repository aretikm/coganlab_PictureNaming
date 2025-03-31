import logging # FIGURE OUT LOGGING
logging.basicConfig(filename="preproc.log", level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
# Preprocessing Pipeline
# Preprocessing handler

# imports

import utils.preproc_helpers as ph
import os
from itertools import product
from ieeg.io import get_data

from sys import platform

HOME = os.path.expanduser("~")

if platform == 'linux':
    LAB_root = os.path.join(HOME, "workspace")
    # add evironment variable here
    try:
        env_var: str = os.environ['SLURM_ARRAY_TASK_ID']
        logging.info("Running through slurm")
    except KeyError:
        env_var=None
else:
    LAB_root = os.path.join(HOME, "Box", "CoganLab")
    env_var = None
    logging.info("Running locally")



# get layout
layout = get_data("PictureNaming", root=LAB_root)
print(layout)

BAD_PATIENTS = ['D0075', 'D0076', 'D0081', 'D0082', 'D0090', 'D0092', 'D0103', 'D115'] #check excel
# logging.info("Removing patients from analysis: {}".format(BAD_PATIENTS))


#DONE_PATIENTS = ['D0077', 'D0079']
# logging.info("Done Individually: {}".format(DONE_PATIENTS))
subjects = layout.get(return_type="id", target="subject")
subjects = [s for s in subjects if s not in BAD_PATIENTS]
#subjects = [s for s in subjects if s not in DONE_PATIENTS]

# IF ONLY RUNNING SINGLE PATIENT
#subjects = ['D0080']
################ ITEMS TO RUN ##################
# option to do all subjects or just one subject
# option for type of processing to do
opt = {}
opt["Subjects"] = {}
for sub in subjects:
    opt["Subjects"][sub] = ['gamma']


opt["Debug"] = 0 # debug = 1 will run script without try and except blocks to diagnose errors
opt["General"] = 0 # General = 1 will not split epochs by modality. General = 0 will split epochs by modality (vis, aud, text)

############# MAKE THIS WORK BETTER, MAYBE CMD LINE OPT? ####################
if opt["General"]:
    epochs = ('StartCue', 'Stimulus/image', 'Stimulus/text', 'Stimulus/sound', 'GoCue/ListenSpeak', 'Response')

else:
    #Potentially don't need to map gocue to all
    #epochs = tuple(e for e in ["StartCue"] + list(map("/".join, product(["Stimulus", "GoCue/ListenSpeak", "Response"], ["image", "sound", "text"]))))
    epochs = tuple(e for e in list(map("/".join, product(['Stimulus/image', 'Stimulus/text', 'Stimulus/sound'], ['JustListen', 'ListenSpeak']))))
    print(epochs)
    ep = ph.zip_epochs(epochs)
    for e, t, name in ep:
        print("E: {}, t: {}, name: {}".format(e, t, name))


if env_var is None:
    logging.info("Running Preprocessing with options: {}".format(opt))


for sub, task_list in opt["Subjects"].items():
    if env_var is not None:
        if int(sub[1:]) != int(env_var):
            continue
        
    logging.info("RUNNING PATIENT {}".format(sub))
    for sub_task in task_list:
        if sub == 'Test':
            ph.test_logger()
            continue

        logging.info("RUNNING TASK {}".format(sub_task))
        # if linefilt
            # load raw data
            # do linefiltering
            # currently doing 60hz AND setting freqs = None
        if sub_task == 'line':
            try:
                ph.line_filter_wrapper(layout, sub)
            except Exception as e:
                if opt["Debug"]:
                    raise e
                else:
                    logging.error(f"\n\n\nSub: {sub}, Task: {sub_task}\n\tError: {e}")
                    continue
    

        ## Load clean data if anything more than linefilt in options
        # good is RawEDF - loaded
        print(f"{sub}: Loading Data")
        try:
            good = ph.load_data_wrapper(layout, sub, deriv="clean", car=True, mark_chans=False)
        except Exception as e:
            if opt["Debug"]:
                raise e
            else:
                logging.error(f"\n\n\nSub: {sub}, Task: {sub_task}\n\tError: {e}")
                continue
        print(f"{sub}: Data Loaded")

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
                    raise e
                else:
                    logging.error(f"\n\n\nSub: {sub}, Task: {sub_task}\n\tError: {e}")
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
                    raise e
                else:
                    logging.error(f"\n\n\nSub: {sub}, Task: {sub_task}\n\tError: {e}")
                    continue

        # gamma perm
        if sub_task == 'gamma':
            print("Running Gamma")
            try:
                ph.run_gamma_perm(layout, sub, good, epochs)
            except Exception as e:
                if opt["Debug"]:
                    raise e
                else:
                    logging.error(f"\n\n\nSub: {sub}, Task: {sub_task}\n\tError: {e}")
                    continue

