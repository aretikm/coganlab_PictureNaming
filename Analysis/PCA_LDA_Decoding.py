import logging  # FIGURE OUT LOGGING
import os
configure=True
if configure:
    from sys import platform
    import sys
    if platform == 'linux':
        directory ='/hpc/home/akm87/scripts/coganlab_PictureNaming/Preprocessing/utils/'
    else:
        directory ='C:\\Users\\akm87.DHE\\Documents\\github\\coganlab_PictureNaming\\Preprocessing\\utils\\'
    sys.path.append(directory)

    logs_dir = os.path.join(os.path.dirname(__file__), "logs")
    os.makedirs(logs_dir, exist_ok=True)
    log_path = os.path.join(logs_dir, "pca_lda_decoding.log")
    lev = logging.INFO

    # Remove all handlers associated with the root logger object
    for handler in logging.root.handlers[:]:
        logging.root.removeHandler(handler)

    # Set mode='w' to overwrite the log file each time (reset)
    file_handler = logging.FileHandler(log_path, mode='w')
    file_handler.setLevel(lev)
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    file_handler.setFormatter(formatter)
    logging.getLogger().addHandler(file_handler)
    logging.getLogger().setLevel(lev)

    import group as group
    import config as config
    import preproc_helpers as ph
    import pickle
    from ieeg.calc.mat import LabeledArray
    
    import os

    import mne
    mne.viz.set_3d_backend('pyvistaqt')
    debug = False

    from itertools import product

def load_and_reformat_data(layout, sub, ep, base_epoch: str = 'start'):
    from ieeg.io import get_data
    good = ph.load_data_wrapper(layout, sub, deriv="clean", car=True, mark_chans=False)
    epochs = ph.zip_epochs(ep)
    out = ph.extract_gamma(good, epochs, sub)
    for key, item in out.items():
        rescale(item, out[base_epoch], mode='zscore', copy=False)





def run_decoding(sub):
    layout = get_data("PictureNaming", root=config.LAB_root)
    ep = ('StartCue', 'Stimulus/image', 'Stimulus/text', 'Stimulus/sound', 'GoCue/ListenSpeak', 'Response')

    out = load_and_reformat_data(layout, sub, ep)




if __name__ == '__main__':
    run_decoding('D0096')