import logging 
logging.basicConfig(filename="preproc.log", level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
# Preprocessing Pipeline
# Preprocessing handler

# imports

import utils.preproc_helpers as ph
import utils.config as config
import os
from itertools import product
from ieeg.io import get_data

import argparse

# PARSE ARGS
parser = argparse.ArgumentParser(description="Run preprocessing on specified subjects")
parser.add_argument('--subjects', type=str, default="all",
                    help="Comma-separated list of subjects to run (e.g., D0080,D0081) or 'all'")
parser.add_argument('--tasks', type=str, default="gamma",
                    help="Comma-separated list of tasks (e.g., gamma,wavelet,multitaper,line)")
parser.add_argument('--debug', type=int, default=1,
                    help="Debug mode: 1 for True, 0 for False")
parser.add_argument('--general', type=int, default=0,
                    help="General mode: 1 for no modality split, 0 to split by modality")

args = parser.parse_args()

# get layout
layout = get_data("PictureNaming", root=config.LAB_root)
print(layout)

if args.subjects == "all":
    subjects = layout.get(return_type="id", target="subject")
    subjects = [s for s in subjects if s not in config.BAD_PATIENTS]
else:
    subjects = args.subjects.split(',')        

task_list = args.tasks.split(',')
opt = {"Subjects": {sub: task_list for sub in subjects},
       "Debug": args.debug,
       "General": args.general}


############# MAKE THIS WORK BETTER, MAYBE CMD LINE OPT? ####################
if opt["General"]:
    epochs = ('StartCue', 'Stimulus/image', 'Stimulus/text', 'Stimulus/sound', 'GoCue/ListenSpeak', 'Response')

else:
    #Potentially don't need to map gocue to all
    epochs = tuple(e for e in ["StartCue"] + ["Response"] + ["GoCue"] + list(map("/".join, product(['Stimulus/image', 'Stimulus/text', 'Stimulus/sound'], ['JustListen', 'ListenSpeak']))))
    # epochs = tuple(e for e in list(map("/".join, product(['Stimulus/image', 'Stimulus/text', 'Stimulus/sound'], ['JustListen', 'ListenSpeak']))))
    # epochs = ["Response"]
    epochs = "Stimulus/image/text"
    print(epochs)
    ep = ph.zip_epochs(epochs)
    for e, t, name in ep:
        print("E: {}, t: {}, name: {}".format(e, t, name))


if config.env_var is None:
    logging.info("Running Preprocessing with options: {}".format(opt))


for sub, task_list in opt["Subjects"].items():
    if config.env_var is not None:
        if int(sub[1:]) != int(config.env_var):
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

