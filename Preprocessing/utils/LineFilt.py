import ieeg  # https://ieeg-pipelines.readthedocs.io/en/latest/references/ieeg.html
import os
from ieeg.io import raw_from_layout, save_derivative
from ieeg.mt_filter import line_filter
import Preprocessing.utils.preproc_helpers as preproc_helpers


def line_filter_wrapper(layout, sub):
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


if __name__ == "__main__":
    layout = preproc_helpers.get_bids_layout("PictureNaming", 1.3)
    subjects = layout.get(return_type="id", target="subject")
    
    subjects = ['D0102']
    for sub in subjects:
        line_filter_wrapper(layout, sub)
    

