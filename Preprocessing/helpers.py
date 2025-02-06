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


def line_filter_wrapper(layout, sub):
    ''' Perform line filtering

    Function takes a BIDS layout and subject ID
    and returns True if line filtering was successful

    Currently, line filtering done on 60 hz line noise and
    also looks at (?) all freqs

    Args:
        layout: BIDSLayout
        sub (str): subject to do
    '''
    from ieeg.io import raw_from_layout, save_derivative
    from ieeg.mt_filter import line_filter
    print("Line Filtering Subject: {}".format(sub))
    raw = raw_from_layout(layout, subject=sub, extension='.edf', preload=True)

    line_filter(raw, mt_bandwidth=10., n_jobs=-3, copy=False, verbose=10,
        filter_length='700ms', freqs=[60], notch_widths=20)
    line_filter(raw, mt_bandwidth=10., n_jobs=-3, copy=False, verbose=10,
        filter_length='700ms', freqs=None,
        notch_widths=20)

    PN_path = layout.root

    # Check if derivatives folder exists and create if not
    if not os.path.exists(os.path.join(PN_path, "derivatives")):
        os.mkdir(os.path.join(PN_path, "derivatives"))
        os.mkdir(os.path.join(PN_path, "derivatives", "clean"))
    elif not os.path.exists(os.path.join(PN_path, "derivatives", "clean")):
        os.mkdir(os.path.join(PN_path, "derivatives", "clean"))

    # save the data
    save_derivative(raw, layout, "clean", True)
    return True


if __name__ == "__main__":
    # test get_bids_layout
    layout = get_bids_layout('PictureNaming', 1.3)
    subjects = layout.get(return_type="id", target="subject")
    print(subjects)