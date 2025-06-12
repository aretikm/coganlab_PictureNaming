import logging  # FIGURE OUT LOGGING
import os
configure=True
if configure:
    from sys import platform

    if platform == 'linux':
        directory ='/hpc/home/akm87/scripts/coganlab_PictureNaming/Preprocessing/utils/'
    else:
        directory ='C:\\Users\\akm87.DHE\\Documents\\github\\coganlab_PictureNaming\\Preprocessing\\utils\\'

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

    import utils.group as group
    import utils.config as config
    import utils.preproc_helpers as ph
    from utils.plotters import *
    import pickle
    from ieeg.calc.mat import LabeledArray
    from ieeg.io import get_data
    import os

    import mne
    mne.viz.set_3d_backend('pyvistaqt')
    debug = False

    from itertools import product

