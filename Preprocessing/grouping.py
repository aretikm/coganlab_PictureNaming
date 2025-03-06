# Preprocessing Pipeline
# Preprocessing handler

# imports
import logging # FIGURE OUT LOGGING
logging.basicConfig(filename="preproc.log", level=logging.INFO)

import utils.preproc_helpers as ph
import utils.grouping_helpers as gh
import os
from itertools import product
from ieeg.io import get_data

HOME = os.path.expanduser("~")
LAB_root = os.path.join(HOME, "Box", "CoganLab")

# get layout
layout = get_data("PictureNaming", root=LAB_root)
print(layout)


BAD_PATIENTS = ['D0075', 'D0076', 'D0081', 'D0082', 'D0090', 'D0092', 'D0103', 'D115'] #check excel
logging.info("Removing patients from analysis: {}".format(BAD_PATIENTS))


DONE_PATIENTS = []
logging.info("Done Individually: {}".format(DONE_PATIENTS))
subjects = layout.get(return_type="id", target="subject")
subjects = [s for s in subjects if s not in BAD_PATIENTS]
subjects = [s for s in subjects if s not in DONE_PATIENTS]

# IF ONLY RUNNING SINGLE PATIENT
# subjects = ['D0103']
################ ITEMS TO RUN ##################
# option to do all subjects or just one subject
# option for type of processing to do
opt = {}
opt["Subjects"] = {}
for sub in subjects:
    opt["Subjects"][sub] = ['']


opt["Debug"] = 0 # debug = 1 will run script without try and except blocks to diagnose errors
opt["General"] = 0 # General = 1 will not split epochs by modality. General = 0 will split epochs by modality (vis, aud, text)

############# MAKE THIS WORK BETTER, MAYBE CMD LINE OPT? ####################
if opt["General"]:
    epochs = ('StartCue', 'Stimulus/image', 'Stimulus/text', 'Stimulus/sound', 'GoCue/ListenSpeak', 'Response')

else:
    #Potentially don't need to map gocue to all
    epochs = tuple(e for e in ["StartCue"] + list(map("/".join, product(["Stimulus", "GoCue/ListenSpeak", "Response"], ["image", "sound", "text"]))))


logging.info("Running Grouping with options: {}".format(opt))


# #######################EVERYTHING UP TO THIS POINT COULD PROBABLY BE KEPT SOMEWHERE ELSE########################

for sub, task_list in opt["Subjects"].items():
    print("RUNNING PATIENT {}".format(sub))
    for sub_task in task_list:
        if sub_task == "group_sub_chans":
            try:
                sig_data = gh.get_sig_chans(layout, subjects, epochs)
            except Exception as e:
                if opt["Debug"]:
                    raise e
                else:
                    logging.error(f"\n\n\nSub: {sub}, Task: {sub_task}\n\tError: {e}")
                    continue

