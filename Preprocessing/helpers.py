import os
import sys
from bids import BIDSLayout  # pybids


def get_bids_layout():
    '''Gets a BIDS layout

    Does all the layout stuff and returns the layout
    '''
    HOME = os.path.expanduser("~")
    LAB_root = os.path.join(HOME, "Box", "CoganLab")
    PN_path = os.path.join(LAB_root, "BIDS-1.3_PictureNaming", "BIDS")

    # print("PN path: {}".format(PN_path))

    # layout is a lightweight container for all files in a BIDS directory
    layout = BIDSLayout(PN_path)
    print(layout)

    # gets all subject ids in layout container
    subjects = layout.get(return_type="id", target="subject")
    return layout