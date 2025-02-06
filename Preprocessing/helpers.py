import os
import sys
from bids import BIDSLayout  # pybids


def get_bids_layout(task_name, task_v):
    '''Gets a BIDS layout

    Does all the layout stuff and returns the layout
    Args:
        task_name (str): for example, 'PictureNaming'
        task_v (float or str): for example, 1.3, BIDS task version 
    '''
    HOME = os.path.expanduser("~")
    LAB_root = os.path.join(HOME, "Box", "CoganLab")
    PN_path = os.path.join(LAB_root, ("BIDS-" + str(task_v) + "_" + task_name), "BIDS")

    # print("PN path: {}".format(PN_path))
    # layout is a lightweight container for all files in a BIDS directory
    layout = BIDSLayout(PN_path)
    print(layout)
    return layout


if __name__ == "__main__":
    # test get_bids_layout
    layout = get_bids_layout('PictureNaming', 1.3)
    subjects = layout.get(return_type="id", target="subject")
    print(subjects)