# Script groups patient data and runs
#  
import logging # FIGURE OUT LOGGING
logging.basicConfig(filename="grouping.log", level=logging.INFO)

import utils.grouping_helpers as gh
import os
from itertools import product
from ieeg.io import get_data

logging.info("imports done")



# HOME = os.path.expanduser("~")
# LAB_root = os.path.join(HOME, "Box", "CoganLab")

# # get layout
# layout = get_data("PictureNaming", root=LAB_root)
# print(layout)

# BAD_PATIENTS = ['D0075', 'D0076', 'D0081', 'D0082', 'D0090', 'D0092', 'D0103', 'D115'] #check excel
# print("Removing patients from analysis: {}".format(BAD_PATIENTS))


# DONE_PATIENTS = []
# print("Done Individually: {}".format(DONE_PATIENTS))
# subjects = layout.get(return_type="id", target="subject")
# subjects = [s for s in subjects if s not in BAD_PATIENTS]
# subjects = [s for s in subjects if s not in DONE_PATIENTS]

# # IF ONLY RUNNING SINGLE PATIENT
# subjects = ['D0096']
# ################ ITEMS TO RUN ##################
# # option to do all subjects or just one subject
# # option for type of processing to do
# opt = {}
# opt["Subjects"] = {}

# for sub in subjects:
#     opt["Subjects"][sub] = ['gamma']

# opt["Debug"] = 1 # debug = 1 will run script without try and except blocks to diagnose errors
# opt["General"] = 0 # General = 1 will not split epochs by modality. General = 0 will split epochs by modality (vis, aud, text)
# print(opt)

# not_done = [] # REMOVE THIS ONCE LOGGING IS FIXED

# if opt["General"]:
#     epochs = ('StartCue', 'Stimulus/image', 'Stimulus/text', 'Stimulus/sound', 'GoCue/ListenSpeak', 'Response')

# else:
#     #Potentially don't need to map gocue to all
#     epochs = tuple(e for e in ["StartCue"] + list(map("/".join, product(["Stimulus", "GoCue/ListenSpeak", "Response"], ["image", "sound", "text"]))))

# #######################EVERYTHING UP TO THIS POINT COULD PROBABLY BE KEPT SOMEWHERE ELSE########################

# for sub, task_list in opt["Subjects"].items():
#     print("RUNNING PATIENT {}".format(sub))
#     for sub_task in task_list:
#         if sub_task = "group_sub_chans":
            