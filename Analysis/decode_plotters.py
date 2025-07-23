import logging  # FIGURE OUT LOGGING
import os
def setup_logging(debug):
    logs_dir = os.path.join(os.path.dirname(__file__), "logs")
    os.makedirs(logs_dir, exist_ok=True)
    log_path = os.path.join(logs_dir, "pca_lda_decoding.log")
    lev = logging.DEBUG if debug else logging.INFO
    # Remove all handlers associated with the root logger object
    for handler in logging.root.handlers[:]:
        logging.root.removeHandler(handler)

    file_handler = logging.FileHandler(log_path)
    file_handler.setLevel(lev)
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    file_handler.setFormatter(formatter)
    logging.getLogger().addHandler(file_handler)
    logging.getLogger().setLevel(lev)
setup_logging(0)
import pickle
from ieeg.arrays.label import LabeledArray
from ieeg.io import get_data

from sys import platform
import sys
if platform == 'linux':
    directory ='/hpc/home/akm87/scripts/coganlab_PictureNaming/Preprocessing/utils/'
elif platform == 'darwin':
    directory = '/Users/areti/Documents/Duke/CoganLab/coganlab_PictureNaming/Preprocessing/utils/'
else:
    directory ='C:\\Users\\akm87.DHE\\Documents\\github\\coganlab_PictureNaming\\Preprocessing\\utils\\'
sys.path.append(directory)
import config as config


def load_results(layout, algo, decode_type):
    ''' Loads dictionaries of results and returns as a dictionary of dictionaries (results)
    '''
    cm_dir = os.path.join(layout.root, 'derivatives', 'decoding', algo, decode_type, 'cm')
    results={}
    for fname in os.listdir(cm_dir):
        if fname.endswith('.pkl'):
            parts = fname.replace('.pkl', '').split('-')

            cond_key = parts[0]   # e.g. 'stim_sound_LS'
            elec_key = parts[1]   # e.g. 'sound_SM'

            with open(os.path.join(cm_dir, fname), 'rb') as f:
                cm = pickle.load(f)

            if cond_key not in results:
                results[cond_key] = {}

            results[cond_key][elec_key] = cm['cm']

    results['categories'] = cm['categories']
    if decode_type == 'sliding_window':
        results['window'] = cm['window']
    return results


def load_results_variance(layout, algo, decode_type):
    ''' Loads dictionaries of results and returns as a dictionary of dictionaries (results)
    '''
    cm_dir = os.path.join(layout.root, 'derivatives', 'decoding', algo, decode_type, 'cm')
    results={}
    for fname in os.listdir(cm_dir):
        if fname.endswith('.pkl'):
            parts = fname.replace('.pkl', '').split('-')
            cond_key = parts[0]   # e.g. 'stim_sound_LS'
            elec_key = parts[1]   # e.g. 'sound_SM'
            try:
                variance = float(parts[2])
            except ValueError:
                continue
            # print(f"Cond: {cond_key}, Elecs: {elec_key}, Variance Explained: {variance}")


            with open(os.path.join(cm_dir, fname), 'rb') as f:
                cm = pickle.load(f)

            if cond_key not in results:
                results[cond_key] = {}
            if elec_key not in results[cond_key]:
                results[cond_key][elec_key] = {}

            results[cond_key][elec_key][variance] = cm['cm']

    results['categories'] = cm['categories']
    if decode_type == 'sliding_window':
        results['window'] = cm['window']
    return results


def filter_sliding_window_accuracies(results_dict):
    import numpy as np
    for cond, elec_dict in results_dict.items():
        if cond == 'categories' or cond == 'window':
            continue
        print(f"\nCondition: {cond}")
        for elecs, var_dict in elec_dict.items():
            print(f"  Electrodes: {elecs}")
            max_acc = -1
            best_var = None
            best_cm = None
            for var, cm_list in sorted(var_dict.items()):
                acc_list = [np.trace(cm) / np.sum(cm) for cm in cm_list]
                max_window_acc = max(acc_list)
                if max_window_acc > max_acc:
                    max_acc = max_window_acc
                    best_var = var
                    best_cm = cm_list
                # print(f"    Variance {var:.2f}: Max Accuracy = {max_window_acc:.3f}")
            results_dict[cond][elecs] = {best_var: best_cm}
            print(f"  --> Best Variance: {best_var:.2f} with Max Accuracy = {max_acc:.3f}\n")


def filter_single_cond_accuracies(results_dict):
    import numpy as np
    for cond, elec_dict in results_dict.items():
        if cond == 'categories':
            continue
        print(f"\nCondition: {cond}")
        for elecs, var_dict in elec_dict.items():
            max_acc = -1
            best_var = None
            best_cm = None
            print(f"  Electrodes: {elecs}")
            for var, cm in sorted(var_dict.items()):
                acc = np.trace(cm) / np.sum(cm)
                if acc > max_acc:
                    max_acc = acc
                    best_var = var
                    best_cm = cm
                # print(f"    Variance {var:.2f}: Accuracy = {acc:.3f}")
            results_dict[cond][elecs] = {best_var: best_cm}
            print(f"  --> Best Variance: {best_var:.2f} with Accuracy = {max_acc:.3f}\n")


def plot_window_group(results, cond_elec_pairs, window, plot_dir, fig_title, var=None, title=None, subtitle=None, figsize=(10, 6),
                      linewidth=3, alpha=0.2, legend_loc='upper right', col_to_use=None, ylim=(0.2, 1)):
    '''Plot decoding traces with SEM for multiple (condition, electrode) pairs.
    
    Args:
        results: dict
            Nested dict: results[cond_key][elec_key] = list of confusion matrix traces (per subject)
        cond_elec_pairs: list of tuples
            List of (cond_key, elec_key, color to use) tuples to plot.
        window: int
            Sliding window size (in timepoints or ms).
        title: str
            Title for the figure.
        subtitle: str
            Subtitle for additional context.
        colors: list
            List of colors for each trace.
        figsize: tuple
            Figure size.
        linewidth: float
            Thickness of the mean trace lines.
        alpha: float
            Alpha for SEM shading.
        legend_loc: str
            Location of the legend.
    '''
    import matplotlib.pyplot as plt
    import numpy as np
    from Decode import get_times
    from group import get_color
    fig, ax = plt.subplots(figsize=figsize)

    if var < 1:
        var = int(var * 100)
    
    for i, (cond_key, elec_key, color) in enumerate(cond_elec_pairs):
        if var is None:
            v = None
        elif type(var) is list:
            v = var[i]
        else:
            v = var

        if type(results) == dict and v is not None:
            acc = [np.trace(t)/np.sum(t) for t in results[cond_key][elec_key][v]]
        elif type(results) == dict and v is None:
            acc = [np.trace(t)/np.sum(t) for t in results[cond_key][elec_key]]
        elif type(results) == np.ndarray:
            acc = [np.trace(t)/np.sum(t) for t in results]

        tbounds = get_times(cond_key)
        fs = 100

        n_windows = len(acc)
        
        samples = int((tbounds[1] - tbounds[0]) * fs)
        start_indices = np.arange(samples - window + 2)
        center = start_indices + window // 2
        center = center[:n_windows]
        plot_times = tbounds[0] + center / fs

        if col_to_use is None:
            label = f'Event: {cond_key}, Electrodes: {elec_key}'
        elif 'elec' in col_to_use:
            label = f"Electrodes: {elec_key}"
        elif 'both' in col_to_use:
            label = f'Event: {cond_key}, Electrodes: {elec_key}'
        else:
            label = f"Event: {cond_key}"
        ax.plot(plot_times, acc, label=label, color=get_color(color), linewidth=linewidth)
        
    ax.axhline(0.25, color='grey', linestyle='--', linewidth=1.5)
    ax.text(x=0.94, y=0.24, s='Chance', va='center', ha='left', weight='bold', color='grey')
    ax.axvline(0, color='k', linestyle='-', linewidth=2)
    ax.text(x=0, y=0.14, s='Stimulus\nOnset', va='center', ha='left', color='k', fontstyle='italic', fontsize=7)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Decoding Accuracy")
    if title is None:
        title = "Decoding Accuracy"
    else:
        title = f"Decoding Accuracy | {title}"

    # if var is None:
    #     title += f'\nWindow Size: {window}, Variance Explained: 80%'
    # elif type(var) is list:
    #     title += f'\nWindow Size: {window}, using variance explained that yields max accuracies'
    # else:
    #     title += f'\nWindow Size: {window}, Variance Explained: {var}%'

    if var is None:
        win_title = f'Window Size: {window}, Variance Explained: 80%'
    elif type(var) is list:
        win_title = f'Window Size: {window}, using variance explained that yields max accuracies'
    else:
        win_title = f'Window Size: {window}, Variance Explained: {var}%'

    ax.set_title(title, fontsize=14, weight='bold')
    ax.set_title(win_title, fontsize=10, loc='left')
    if subtitle:
        ax.set_title(subtitle, fontsize=10, loc='right')
    ax.legend(loc=legend_loc)
    ax.set_ylim(ylim)
    ax.grid(True)
    plt.tight_layout()

    var_dir = os.path.join(plot_dir, f"{var}")
    os.makedirs(var_dir, exist_ok=True)
    
    fig.savefig(os.path.join(var_dir, fig_title), bbox_inches='tight')
    plt.close(fig)


def plot_cm(cm, cond, elecs, cats, var, plot_dir):
    from sklearn.metrics import ConfusionMatrixDisplay
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots()
    if var < 1:
        var = int(var * 100)
        
    try:
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=cats.keys())
    except AttributeError:
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=cats)
    disp.plot(ax=ax)
    ax.set_title(f"Condition: {cond}, Elecs: {elecs}, Variance Explained: {var}%")
    var_dir = os.path.join(plot_dir, f"{var}")
    os.makedirs(var_dir, exist_ok=True)
    fname = os.path.join(var_dir, f"{cond}-elecs_{elecs}.png")
    fig.savefig(fname, dpi=300, bbox_inches='tight')
    
    plt.close(fig)


def run_pairs(layout, results, algo, post_fix = '', window=10):
    plot_dir = os.path.join(layout.root, 'derivatives', 'decoding', algo, 'group')
    os.makedirs(plot_dir, exist_ok=True)

    cond_elec_pairs = [
        ('stim_sound'+ post_fix, 'stim_sound'+ post_fix, 'sound'),
        ('stim_image'+ post_fix, 'stim_image'+ post_fix, 'image'),
        ('stim_text'+ post_fix, 'stim_text'+ post_fix, 'text')
    ]
    plot_window_group(results, cond_elec_pairs, window, plot_dir, fig_title='stim_AIT.png', col_to_use='both')


    cond_elec_pairs = [
        ('stim_sound' + post_fix, 'stim_sound'+ post_fix, 'stim'),
        ('stim_sound'+ post_fix, 'sound_SM_AIT', 'SM'),
        ('stim_sound'+ post_fix, 'SM_common_AIT', 'sensorimotor')
    ]
    plot_window_group(results, cond_elec_pairs, window, plot_dir, fig_title='stim_sound-common_uniq.png', title='Event: stim_sound_LS', col_to_use='elec')

    cond_elec_pairs = [
        ('stim_sound'+ post_fix, 'stim_sound'+ post_fix, 'stim'),
        ('stim_sound'+ post_fix, 'sound_SM', 'both')
    ]
    plot_window_group(results, cond_elec_pairs, window, plot_dir, fig_title='stim_sound-SM.png', title='Event: stim_sound_LS', col_to_use='elec')

    cond_elec_pairs = [
        ('stim_image'+ post_fix, 'stim_image'+ post_fix, 'stim'),
        ('stim_image'+ post_fix, 'image_SM_AIT', 'SM'),
        ('stim_image'+ post_fix, 'SM_common_AIT', 'sensorimotor')
    ]
    plot_window_group(results, cond_elec_pairs, window, plot_dir, fig_title='stim_image-common_uniq.png', title='Event: stim_image_LS', col_to_use='elec')
    
    cond_elec_pairs = [
        ('stim_image'+ post_fix, 'stim_image'+ post_fix, 'stim'),
        ('stim_image'+ post_fix, 'image_SM', 'both')
    ]
    plot_window_group(results, cond_elec_pairs, window, plot_dir, fig_title='stim_image-SM.png', title='Event: stim_image_LS', col_to_use='elec')

    cond_elec_pairs = [
        ('stim_text'+ post_fix, 'stim_text'+ post_fix, 'stim'),
        ('stim_text'+ post_fix, 'text_SM_AIT', 'SM'),
        ('stim_text'+ post_fix, 'SM_common_AIT', 'sensorimotor')
    ]
    plot_window_group(results, cond_elec_pairs, window, plot_dir, fig_title='stim_text-common_uniq.png', title='Event: stim_text_LS', col_to_use='elec')

    cond_elec_pairs = [
        ('stim_text'+ post_fix, 'stim_text'+ post_fix, 'stim'),
        ('stim_text'+ post_fix, 'text_SM', 'both')
    ]
    plot_window_group(results, cond_elec_pairs, window, plot_dir, fig_title='stim_text-SM.png', title='Event: stim_text_LS', col_to_use='elec')


def plot_best_variances_sliding_window(layout, results, algo, post_fix = '', window=10):
    plot_dir = os.path.join(layout.root, 'derivatives', 'decoding', algo, 'sliding_window', 'best_variances')
    os.makedirs(plot_dir, exist_ok=True)

    sound = int(list(results['stim_sound_LS']['stim_sound_LS'].keys())[0])
    plot_window_group(results, [('stim_sound_LS', 'stim_sound_LS', 'sound')], window, plot_dir, fig_title=f'stim_sound_LS-{var}.png', var=var)

    image = int(list(results['stim_image_LS']['stim_image_LS'].keys())[0])
    plot_window_group(results, [('stim_image_LS', 'stim_image_LS', 'image')], window, plot_dir, fig_title=f'stim_image_LS-{var}.png', var=var)

    text = int(list(results['stim_text_LS']['stim_text_LS'].keys())[0])
    plot_window_group(results, [('stim_text_LS', 'stim_text_LS', 'text')], window, plot_dir, fig_title=f'stim_text_LS-{var}.png', var=var)

    combos = [
        ('stim_sound_LS', 'stim_sound_LS', 'sound'),
        ('stim_image_LS', 'stim_image_LS', 'image'),
        ('stim_text_LS', 'stim_text_LS', 'text')
    ]
    var = [sound, image, text]
    plot_dir = os.path.join(layout.root, 'derivatives', 'decoding', algo, 'group')
    os.makedirs(plot_dir, exist_ok=True)
    plot_window_group(results, combos, window, plot_dir, fig_title=f'stim_AIT-best_var.png', var=var, col_to_use='both')
 

def plot_best_variances_single_cond(layout, results, algo):
    plot_dir = os.path.join(layout.root, 'derivatives', 'decoding', algo, 'single_cond', 'best_variances')
    os.makedirs(plot_dir, exist_ok=True)
    for cond_key in results.keys():
        if cond_key =='categories':
            continue
        for elec_key in results[cond_key].keys():
            var = int(list(results[cond_key][elec_key].keys())[0])
            cm = results[cond_key][elec_key][var]
            plot_cm(cm, cond_key, elec_key, results['categories'], var, plot_dir)
            


def main():
    ## TO DO: add number of electrodes to titles of figures - use from sig_indices
    layout = get_data("PictureNaming", root=config.LAB_root)
    
    algo = 'PCA_LDA'

    results = load_results_variance(layout, algo, 'sliding_window')
    filter_sliding_window_accuracies(results)
    
    results = load_results_variance(layout, algo, 'single_cond')
    filter_single_cond_accuracies(results)

    results = load_results(layout, algo, 'sliding_window')
    run_pairs(layout, results, algo, post_fix = '_LS', window=10)

    results = load_results_variance(layout, algo, 'sliding_window')
    filter_sliding_window_accuracies(results)
    
    results = load_results_variance(layout, algo, 'sliding_window')
    filter_sliding_window_accuracies(results)
    results = load_results(layout, algo, 'single_cond')


if __name__ == '__main__':
    main()