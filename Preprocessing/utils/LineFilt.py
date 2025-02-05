from bids import BIDSLayout  # pybids
import ieeg  # https://ieeg-pipelines.readthedocs.io/en/latest/references/ieeg.html
from ieeg.viz.ensemble import figure_compare
import re  # regex
import os
from ieeg.io import get_data, raw_from_layout, save_derivative
import mne
from ieeg.mt_filter import line_filter



print("Done importing")

# paths
HOME = os.path.expanduser("~")
LAB_root = os.path.join(HOME, "Box", "CoganLab")
PN_path = os.path.join(LAB_root, "BIDS-1.3_PictureNaming", "BIDS")

print("PN path: {}".format(PN_path))

# layout is a lightweight container for all files in a BIDS directory
layout = BIDSLayout(PN_path)
print(layout)

# gets all subject ids in layout container
subjects = layout.get(return_type="id", target="subject")
subjects = ['D0102']
not_done = []


for sub in subjects:
    if '75' in sub:
        continue
    try:
        print("___________Starting on sub {}________".format(sub))
        raw = raw_from_layout(layout, subject=sub, extension='.edf', preload=True)

        line_filter(raw, mt_bandwidth=10., n_jobs=-3, copy=False, verbose=10,
            filter_length='700ms', freqs=[60], notch_widths=20)
        line_filter(raw, mt_bandwidth=10., n_jobs=-3, copy=False, verbose=10,
            filter_length='700ms', freqs=None,
            notch_widths=20)


        # Check if derivatives folder exists and create if not
        if not os.path.exists(os.path.join(PN_path, "derivatives")):
            os.mkdir(os.path.join(PN_path, "derivatives"))
            os.mkdir(os.path.join(PN_path, "derivatives", "clean"))
        elif not os.path.exists(os.path.join(PN_path, "derivatives", "clean")):
            os.mkdir(os.path.join(PN_path, "derivatives", "clean"))

        # save the data
        save_derivative(raw, layout, "clean", True)
    except:
        print("Skipping patient {}".format(sub))
        not_done.append(sub)

print("_____________________SUBJECTS NOT COMPLETED________________")
print(not_done)