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
    from ieeg.decoding.decoders import PcaLdaClassification
    from ieeg.calc.mat import LabeledArray
    from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix
    from ieeg.calc.oversample import MinimumNaNSplit
    from ieeg.calc.fast import mixup
    from ieeg.navigate import channel_outlier_marker, trial_ieeg, outliers_to_nan
    from ieeg.calc.scaling import rescale
    from ieeg.timefreq.utils import crop_pad
    from ieeg.timefreq import gamma
    from ieeg.mt_filter import line_filter
    import mne
    import numpy as np
    import matplotlib.pyplot as plt


def load_and_reformat_data(layout, sub, ep, base_epoch: str = 'start'):
    from ieeg.calc.scaling import rescale
    from ieeg.calc.mat import LabeledArray
    good = ph.load_data_wrapper(layout, sub, deriv="clean", car=True, mark_chans=False)
    epochs = ph.zip_epochs(ep)
    gam = ph.extract_gamma(good, epochs, sub)
    out=[]
    for key, item in gam.items():
        rescale(item, gam[base_epoch], mode='zscore', copy=False)
        out.append(LabeledArray.from_signal(item))

    return out


def flatten_features(arr: np.ndarray, obs_axs: int = -2) -> np.ndarray:
    obs_axs = arr.ndim + obs_axs if obs_axs < 0 else obs_axs
    if obs_axs != 0:
        out = arr.swapaxes(0, obs_axs)
    else:
        out = arr.copy()
    return out.reshape(out.shape[0], -1)


def classes_from_labels(labels: np.ndarray, delim: str = '-', which: int = 0,
                        crop: slice = slice(None)) -> tuple[dict, np.ndarray]:
    label_classes = []
    for lab in labels:
        if 'apple' in lab:
            label_classes.append('apple')
        elif 'umbrella' in lab:
            label_classes.append('umbrella')
        elif 'star' in lab:
            label_classes.append('star')
        elif 'duck' in lab:
            label_classes.append('duck')

    class_ids = np.array([k.split(delim)[which][crop] for k in label_classes])
    classes = {k: i for i, k in enumerate(np.unique(class_ids))}
    return classes, np.array([classes[k] for k in class_ids])


class Decoder(PcaLdaClassification, MinimumNaNSplit):

    def __init__(self, categories: dict, *args,
                 n_splits: int = 5,
                 n_repeats: int = 10,
                 oversample: bool = True,
                 max_features: int = float("inf"),
                 **kwargs):
        PcaLdaClassification.__init__(self, *args, **kwargs)
        MinimumNaNSplit.__init__(self, n_splits, n_repeats)
        if not oversample:
            self.oversample = lambda x, func, axis: x
        self.categories = categories
        self.max_features = max_features

    def cv_cm(self, x_data: np.ndarray, labels: np.ndarray,
              normalize: str = None, obs_axs: int = -2):
        n_cats = len(set(labels))
        mats = np.zeros((self.n_repeats, self.n_splits, n_cats, n_cats))
        obs_axs = x_data.ndim + obs_axs if obs_axs < 0 else obs_axs
        idx = [slice(None) for _ in range(x_data.ndim)]
        for f, (train_idx, test_idx) in enumerate(self.split(x_data.swapaxes(
                0, obs_axs), labels)):
            x_train = np.take(x_data, train_idx, obs_axs)
            x_test = np.take(x_data, test_idx, obs_axs)
            y_train = labels[train_idx]
            y_test = labels[test_idx]
            for i in set(labels):
                # fill in train data nans with random combinations of
                # existing train data trials (mixup)
                idx[obs_axs] = y_train == i
                x_train[tuple(idx)] = self.oversample(x_train[tuple(idx)],
                                                      axis=obs_axs,
                                                      func=mixup)

            # fill in test data nans with noise from distribution
            is_nan = np.isnan(x_test)
            x_test[is_nan] = np.random.normal(0, 1, np.sum(is_nan))

            # feature selection
            train_in = flatten_features(x_train, obs_axs)
            test_in = flatten_features(x_test, obs_axs)
            if train_in.shape[1] > self.max_features:
                tidx = np.random.choice(train_in.shape[1], self.max_features,
                                        replace=False)
                train_in = train_in[:, tidx]
                test_in = test_in[:, tidx]

            # fit model and score results
            self.fit(train_in, y_train)
            pred = self.predict(test_in)
            rep, fold = divmod(f, self.n_splits)
            mats[rep, fold] = confusion_matrix(y_test, pred)

        # average the repetitions, sum the folds
        matk = np.sum(mats, axis=1)
        if normalize == 'true':
            divisor = np.sum(matk, axis=-1, keepdims=True)
        elif normalize == 'pred':
            divisor = np.sum(matk, axis=-2, keepdims=True)
        elif normalize == 'all':
            divisor = self.n_repeats
        else:
            divisor = 1
        return matk / divisor



def run_decoding(layout, sub):
    ep = ('StartCue', 'Stimulus/image/ListenSpeak', 'Stimulus/text/ListenSpeak', 'Stimulus/sound/ListenSpeak', 'GoCue/ListenSpeak', 'Response')
    epochs, t, names = zip(*(ph.zip_epochs(ep)))
    out = load_and_reformat_data(layout, sub, ep)

    logging.info('starting decoding')

    out_dir = os.path.join(layout.root, "derivatives", "decoding", "single_cond")
    os.makedirs(out_dir, exist_ok=True)
    for i, o in enumerate(out):
        cond = names[i]
        logging.info(f"Running decoding for {sub}: {cond}")
        if 'Start' in o.labels[0][0]: # Don't want to decode start cue
            continue
        
        cats, labels = classes_from_labels(o.labels[0])
        decoder = Decoder(cats, 0.80, oversample=True, n_splits=5, n_repeats=100)
        cm = decoder.cv_cm(o.__array__().swapaxes(0, 1), labels, normalize='true')
        cm = np.mean(cm, axis=0)

        fig, ax = plt.subplots()
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=cats.keys())
        disp.plot(ax=ax)
        ax.set_title(f"{sub}\n Condition: {cond}")

        fig.savefig(os.path.join(out_dir, f"{sub}_{cond}_v_{cond}.png"), bbox_inches='tight')
        plt.close(fig)
        logging.info(f"Finished decoding and plotting for {sub}: {cond}")



if __name__ == '__main__':
    from ieeg.io import get_data
    layout = get_data("PictureNaming", root=config.LAB_root)
    run_decoding(layout, 'D0096')