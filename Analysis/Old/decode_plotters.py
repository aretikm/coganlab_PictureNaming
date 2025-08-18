import logging  # FIGURE OUT LOGGING
import os
def setup_logging(debug):
    logs_dir = os.path.join(os.path.dirname(__file__), "logs")
    os.makedirs(logs_dir, exist_ok=True)
    log_path = os.path.join(logs_dir, "decoding.log")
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
from Decode import get_tuples_to_decode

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
import group as group


def load_results(root, algo, decode_type):
    ''' Loads dictionaries of results and returns as a dictionary of dictionaries (results)
    '''
    cm_dir = os.path.join(root, 'derivatives', 'decoding', algo, decode_type, 'cm')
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

    #results['categories'] = cm['categories']
    if decode_type == 'sliding_window':
        results['window'] = cm['window']
    return results


def load_results_variance(root, algo, decode_type):
    ''' Loads dictionaries of results and returns as a dictionary of dictionaries (results)
    '''
    cm_dir = os.path.join(root, 'derivatives', 'decoding', algo, decode_type, 'cm')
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


def load_significance_masks(root, algo):
    ''' Just loads in boolean mask, not the pvals
    '''
    import numpy as np
    stats_dir = os.path.join(root, 'derivatives', 'decoding', algo, 'stats')
    stats = {}
    for fname in os.listdir(stats_dir):
        if fname.endswith('.npy'):
            parts = fname.replace('.npy', '').split('-')
            cond_key = parts[0]
            elec_key = parts[1]
            variance = int(parts[2])
            stat_type = parts[3]
            # print(f"Cond: {cond_key}, Elecs: {elec_key}, Variance Explained: {variance}, Stat type: {stat_type}")

            dat = np.load(os.path.join(stats_dir, fname))
            
            if stat_type == 'mask':
                if (cond_key, elec_key) not in stats:
                    stats[(cond_key, elec_key)] = {}
                
                stats[(cond_key, elec_key)] = dat
            # if stat_type == 'mask':
            #     stats[cond_key][elec_key]['mask'] = dat
            # elif stat_type == 'pval':
            #     stats[cond_key][elec_key]['pval'] = dat
    return stats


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
            logging.info(f"  --> Best Variance: {best_var:.2f} with Max Accuracy = {max_acc:.3f}\n")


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
                avg_cm = cm.mean(axis=0)
                acc = np.trace(avg_cm) / np.sum(avg_cm)
                if acc > max_acc:
                    max_acc = acc
                    best_var = var
                    best_cm = cm
                # print(f"    Variance {var:.2f}: Accuracy = {acc:.3f}")
            results_dict[cond][elecs] = {best_var: best_cm}
            print(f"  --> Best Variance: {best_var:.2f} with Accuracy = {max_acc:.3f}\n")


def plot_window_group(results, cond_elec_pairs, window, plot_dir, fig_title, var=None, title=None, subtitle=None, figsize=(10, 6),
                      linewidth=3, alpha=0.2, legend_loc='upper right', col_to_use=None, ylim=(0.2, 1), significance_masks=None):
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
        significance_masks: dict
            Optional. Mapping of (cond_key, elec_key) -> boolean arrays (e.g. from time_perm_cluster).
            Draws significance bars under accuracy traces.
    '''
    import matplotlib.pyplot as plt
    import numpy as np
    from Decode import get_times
    from group import get_color
    fig, ax = plt.subplots(figsize=figsize)

    # if var is not None and var < 1:
    #     var = int(var * 100)
    
    for i, (cond_key, elec_key, color) in enumerate(cond_elec_pairs):
        if var is None:
            v = None
        elif type(var) is list:
            v = var[i]
        else:
            v = var


        # LATER TRY REFORMATTING SO THAT KEYS ARE TUPLES
        if type(results) == dict and v is not None:
            cm = results[cond_key][elec_key][v]
        elif type(results) == dict and v is None:
            cm = results[cond_key][elec_key]
        elif type(results) == np.ndarray:
            cm = results

        diags = np.einsum('trii->tr', cm)  # shape = (timepoints, repeats)
        totals = np.einsum('trij->tr', cm)

        acc = diags / totals  # shape = (timepoints, repeats)
        acc_mean = np.mean(acc, axis=1)  # shape = (timepoints,)
        acc_sem = np.std(acc, axis=1) / np.sqrt(acc.shape[1])

        tbounds = get_times(cond_key)
        fs = 100

        n_windows = len(acc_mean)
        
        samples = int((tbounds[1] - tbounds[0]) * fs)
        start_indices = np.arange(samples - window + 2)
        center = start_indices + window // 2
        center = center[:n_windows]
        plot_times = tbounds[0] + center / fs

        if col_to_use is None:
            label = f'Event: {cond_key}'
        elif 'elec' in col_to_use:
            label = f"Electrodes: {elec_key}"
        elif 'both' in col_to_use:
            label = f'Event: {cond_key}, Electrodes: {elec_key}'
        else:
            label = f"Event: {cond_key}"
        ax.plot(plot_times, acc_mean, label=label, color=get_color(color), linewidth=linewidth)
        ax.fill_between(plot_times, acc_mean - acc_sem, acc_mean + acc_sem, color=get_color(color), alpha=alpha)

        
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

    if var is None:
        win_title = f'Window Size: {window}, using best variance'
    elif type(var) is list:
        win_title = f'Window Size: {window}'
        subtitle = f"Using best variances explained"
    else:
        win_title = f'Window Size: {window}, Variance Explained: {var}%'

    ax.set_title(title, fontsize=14, weight='bold')
    ax.set_title(win_title, fontsize=10, loc='left')
    if subtitle:
        ax.set_title(subtitle, fontsize=10, loc='right')

    # plotting significance bars if passed in
    if significance_masks:
        ymin, ymax = ax.get_ylim()
        if ymax > 0.8:
            bar_base_y = ymax - 0.02 * (ymax - ymin)  # small offset above top
        else:
            bar_base_y = ymax + 0.1 * (ymax - ymin)
        #bar_base_y = 1 - 0.02
        bar_height = 0.01 #* (ymax - ymin)        # scale height to y-range
        for i, (cond_key, elec_key, color) in enumerate(cond_elec_pairs):
            mask = significance_masks.get((cond_key, elec_key), None)
            if mask is None:
                continue

            # Match timepoints
            n_mask = len(mask)
            plot_mask_times = plot_times[:n_mask]

            # Y-position offset
            y = bar_base_y - i * bar_height * 1.5
            ax.fill_between(plot_mask_times, y, y + bar_height,
                            where=mask.astype(bool),
                            color=get_color(color), alpha=0.4, linewidth=0)
    ax.set_ylim(ymin, y + bar_height * 1.5)
    ax.legend(loc=legend_loc)
    ax.set_ylim(ylim)
    ax.grid(True)
    plt.tight_layout()

    # var_dir = os.path.join(plot_dir, f"{var}")
    # os.makedirs(var_dir, exist_ok=True)
    
    fig.savefig(os.path.join(plot_dir, fig_title), bbox_inches='tight')
    plt.close(fig)


def plot_cm(cm, cond, elecs, cats, var, plot_dir):
    from sklearn.metrics import ConfusionMatrixDisplay
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots()
    if var < 1:
        var = int(var * 100)
    
    avg_cm = cm.mean(axis=0) # double check axis here
        
    try:
        disp = ConfusionMatrixDisplay(confusion_matrix=avg_cm, display_labels=cats.keys())
    except AttributeError:
        disp = ConfusionMatrixDisplay(confusion_matrix=avg_cm, display_labels=cats)
    disp.plot(ax=ax)
    ax.set_title(f"Condition: {cond}, Elecs: {elecs}, Variance Explained: {var}%")
    # var_dir = os.path.join(plot_dir, f"{var}")
    # os.makedirs(var_dir, exist_ok=True)
    fname = os.path.join(plot_dir, f"{cond}-{elecs}-{var}.png")
    fig.savefig(fname, dpi=300, bbox_inches='tight')
    
    plt.close(fig)


def run_pairs(root, results, stats, algo, post_fix = '', window=10):
    plot_dir = os.path.join(root, 'derivatives', 'decoding', algo, 'group')
    os.makedirs(plot_dir, exist_ok=True)
    combos, best_vars = get_tuples_to_decode(percent=True)
    sound, image, text = best_vars[0], best_vars[1], best_vars[2]
    ################## AIT ###############
    cond_elec_pairs = [
        ('stim_sound'+ post_fix, 'stim_sound'+ post_fix, 'sound'),
        ('stim_image'+ post_fix, 'stim_image'+ post_fix, 'image'),
        ('stim_text'+ post_fix, 'stim_text'+ post_fix, 'text')
    ]
    plot_window_group(results=results,
                      cond_elec_pairs=cond_elec_pairs,
                      window=window,
                      plot_dir=plot_dir,
                      fig_title='stim_AIT.png',
                      var=best_vars,
                      col_to_use=None,
                      legend_loc='upper left',
                      significance_masks=stats)
    
    ################### SM COMMONS #####################
    cond_elec_pairs = [
        ('stim_sound'+ post_fix, 'SM_common_AIT', 'sound'),
        ('stim_image'+ post_fix, 'SM_common_AIT', 'image'),
        ('stim_text'+ post_fix, 'SM_common_AIT', 'text')
    ]
    plot_window_group(results=results,
                      cond_elec_pairs=cond_elec_pairs,
                      window=window,
                      plot_dir=plot_dir,
                      fig_title='SM_common_AIT.png',
                      var=best_vars,
                      col_to_use=None,
                      legend_loc='upper left',
                      significance_masks=stats)

    ################## EVENT SPECIFIC ###############
    cond_elec_pairs = [
        ('stim_sound' + post_fix, 'stim_sound'+ post_fix, 'both'),
        ('stim_sound'+ post_fix, 'sound_SM_AIT', 'SM'),
        ('stim_sound'+ post_fix, 'SM_common_AIT', 'sensorimotor'),
        ('stim_sound' + post_fix, 'sensory_sound', 'stim')
    ]
    plot_window_group(results=results,
                      cond_elec_pairs=cond_elec_pairs,
                      window=window,
                      plot_dir=plot_dir,
                      fig_title='stim_sound-common_uniq.png',
                      var=sound,
                      title='Event: stim_sound_LS', 
                      col_to_use='elec',
                      legend_loc='upper left',
                      significance_masks=stats)

    cond_elec_pairs = [
        ('stim_sound'+ post_fix, 'stim_sound'+ post_fix, 'both'),
        ('stim_sound'+ post_fix, 'sound_SM', 'sensorimotor'),
        ('stim_sound' + post_fix, 'sensory_sound', 'stim')
    ]
    plot_window_group(results=results,
                      cond_elec_pairs=cond_elec_pairs,
                      window=window,
                      plot_dir=plot_dir,
                      fig_title='stim_sound-SM.png',
                      title='Event: stim_sound_LS', 
                      var=sound,
                      col_to_use='elec',
                      legend_loc='upper left',
                      significance_masks=stats)

    cond_elec_pairs = [
        ('stim_image'+ post_fix, 'stim_image'+ post_fix, 'both'),
        ('stim_image'+ post_fix, 'image_SM_AIT', 'SM'),
        ('stim_image'+ post_fix, 'SM_common_AIT', 'sensorimotor'),
        ('stim_image' + post_fix, 'sensory_image', 'stim')
    ]
    plot_window_group(results=results,
                      cond_elec_pairs=cond_elec_pairs,
                      window=window,
                      plot_dir=plot_dir,
                      fig_title='stim_image-common_uniq.png',
                      title='Event: stim_image_LS', 
                      var=image,
                      col_to_use='elec',
                      legend_loc='upper left',
                      significance_masks=stats)
    
    cond_elec_pairs = [
        ('stim_image'+ post_fix, 'stim_image'+ post_fix, 'both'),
        ('stim_image'+ post_fix, 'image_SM', 'sensorimotor'),
        ('stim_image' + post_fix, 'sensory_image', 'stim')
    ]
    plot_window_group(results=results,
                      cond_elec_pairs=cond_elec_pairs,
                      window=window,
                      plot_dir=plot_dir,
                      fig_title='stim_image-SM.png',
                      title='Event: stim_image_LS', 
                      var=image,
                      col_to_use='elec',
                      legend_loc='upper left',
                      significance_masks=stats)

    cond_elec_pairs = [
        ('stim_text'+ post_fix, 'stim_text'+ post_fix, 'both'),
        ('stim_text'+ post_fix, 'text_SM_AIT', 'SM'),
        ('stim_text'+ post_fix, 'SM_common_AIT', 'sensorimotor'),
        ('stim_text' + post_fix, 'sensory_text', 'stim')
    ]
    plot_window_group(results=results,
                      cond_elec_pairs=cond_elec_pairs,
                      window=window,
                      plot_dir=plot_dir,
                      fig_title='stim_text-common_uniq.png',
                      title='Event: stim_text_LS', 
                      var=text,
                      col_to_use='elec',
                      legend_loc='upper left',
                      significance_masks=stats)

    cond_elec_pairs = [
        ('stim_text'+ post_fix, 'stim_text'+ post_fix, 'both'),
        ('stim_text'+ post_fix, 'text_SM', 'sensorimotor'),
        ('stim_text' + post_fix, 'sensory_text', 'stim')
    ]
    plot_window_group(results=results,
                      cond_elec_pairs=cond_elec_pairs,
                      window=window,
                      plot_dir=plot_dir,
                      fig_title='stim_text-SM.png',
                      title='Event: stim_text_LS', 
                      var=text,
                      col_to_use='elec',
                      legend_loc='upper left',
                      significance_masks=stats)
    plot_window_group(results, cond_elec_pairs, window, plot_dir, fig_title='stim_text-SM.png', title='Event: stim_text_LS', col_to_use='elec')


def plot_best_variances_sliding_window(root, results, algo, post_fix = '', window=10):
    plot_dir = os.path.join(root, 'derivatives', 'decoding', algo, 'sliding_window', 'best_variances')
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
    plot_dir = os.path.join(root, 'derivatives', 'decoding', algo, 'group')
    os.makedirs(plot_dir, exist_ok=True)
    plot_window_group(results, combos, window, plot_dir, fig_title=f'stim_AIT-best_var.png', var=var, col_to_use='both')


def plot_best_variances_single_cond(root, results, algo):
    plot_dir = os.path.join(root, 'derivatives', 'decoding', algo, 'single_cond', 'best_variances')
    os.makedirs(plot_dir, exist_ok=True)
    for cond_key in results.keys():
        if cond_key =='categories':
            continue
        for elec_key in results[cond_key].keys():
            var = int(list(results[cond_key][elec_key].keys())[0])
            cm = results[cond_key][elec_key][var]
            plot_cm(cm, cond_key, elec_key, results['categories'], var, plot_dir)
            

def plot_all_indiv_sliding_window(root, results, stats, algo, window=10):
    plot_dir = os.path.join(root, 'derivatives', 'decoding', algo, 'sliding_window')
    os.makedirs(plot_dir, exist_ok=True)
    combos, best_vars = get_tuples_to_decode(percent=True)

    for cond, elec, var in combos:
        if cond == elec:
            color = cond.split('_')[1]
            col_to_use = None
        elif 'SM' in elec:
            color = 'sensorimotor'
            col_to_use = 'elec'
        elif 'occipital' in elec:
            color='image'
            col_to_use='elec'
        elif 'sensory' in elec:
            color=elec.split('_')[1]
            col_to_use = 'elec'
        plot_window_group(
                results=results,
                cond_elec_pairs=[(cond, elec, color)],
                window=window,
                plot_dir=plot_dir,
                fig_title=f"{cond}-{elec}.png",
                var=var,
                legend_loc='upper left',
                significance_masks=stats,
                col_to_use=col_to_use
            )


def plot_all_indiv_single_cond(root, results, algo):
    plot_dir = os.path.join(root, 'derivatives', 'decoding', algo, 'single_cond')
    os.makedirs(plot_dir, exist_ok=True)
    combos, best_vars = get_tuples_to_decode(percent=True, single_cond=True)
    cats = results['categories']
    for cond, elec, var in combos:
        cm = results[cond][elec][var]
        plot_cm(cm, cond, elec, cats, var, plot_dir)


def load_algorithm_results(root, algo):
    import os
    import pickle
    import numpy as np
    from glob import glob
    from sklearn.metrics import balanced_accuracy_score, confusion_matrix
    base_dir = os.path.join(root, 'derivatives', 'decoding')
    results = {}
    algo_dir = os.path.join(base_dir, algo, "single_cond")
    use_best_variance = "tdca" in algo.lower() or "pca" in algo.lower()
    accepted_conds = ['stim_sound_LS', 'stim_image_LS', 'stim_text_LS']

    if use_best_variance:
        best_var_dir = os.path.join(algo_dir, "best_variances")
        cm_dir = os.path.join(algo_dir, "cm")

        if not os.path.exists(best_var_dir) or not os.path.exists(cm_dir):
            return results  # Empty

        for png_path in glob(os.path.join(best_var_dir, "*.*")):
            cond = os.path.splitext(os.path.basename(png_path))[0]
            base_cond = cond.split('-')[0]

            if algo == 'PCA_LDA':
                cm_path = os.path.join(cm_dir, cond + ".pkl")
            else:
                cm_path = os.path.join(cm_dir, cond + "-cm.pkl")


            if not os.path.exists(cm_path):
                print(f"Missing CM: {cm_path}")
                continue

            with open(cm_path, "rb") as f:
                cm = pickle.load(f)['cm']
            cm_mean = np.mean(cm, axis=0)
            acc = np.trace(cm_mean) / np.sum(cm_mean)
            results[base_cond] = (algo, acc)  # keep label as algo

    else:
        cm_dir = os.path.join(algo_dir, "cm")
        if not os.path.exists(cm_dir):
            return results

        for cm_path in glob(os.path.join(cm_dir, "*-cm.pkl")):
            fname = os.path.basename(cm_path)
            cond = fname.split("-cm.pkl")[0]
            base_cond = cond.split('-')[0]
            postfix = '-'.join(cond.split('-')[2:])
            label = f"{algo}-{postfix}" if postfix else algo

            if base_cond not in accepted_conds:
                continue

            with open(cm_path, "rb") as f:
                cm = pickle.load(f)

            acc = np.mean(cm['accs_all'])
            
            results[base_cond + '::' + label] = (label, acc)  # make label unique

    return results


def test_algos(root):
    import os
    import matplotlib.pyplot as plt
    import numpy as np
    from datetime import datetime

    # Base decoding directory
    base_dir = os.path.join(root, 'derivatives', 'decoding')

    # Collect results: {condition: {algorithm: accuracy}}
    results = {}

    # Find all algorithms (folders inside decoding/)
    algorithms = sorted([
        name for name in os.listdir(base_dir)
        if os.path.isdir(os.path.join(base_dir, name)) and 'OLD' not in name and 'rbf' not in name and 'poly' not in name and 'sigmoid' not in name
    ])

    # Iterate over algorithms
    for algo in algorithms:
       print(algo)
       algo_results = load_algorithm_results(root, algo)
       for key, (label, acc) in algo_results.items():
           if '::' in key:
               cond, label = key.split("::")
           else:
                cond = key
           results.setdefault(cond, {})[label] = acc

    # Sort condition names for consistent x-axis order
    conditions = sorted(results.keys())
    all_algos = sorted(set(algo for cond in results.values() for algo in cond.keys()))
    n_conds = len(conditions)
    n_algos = len(all_algos)

    # X locations for condition groups
    x = np.arange(n_conds)
    bar_width = 0.5 / n_algos  # total width of each group is 0.8

    # Set color map
    colors = plt.get_cmap("Pastel2").colors  # or use 'Set3', 'Dark2', etc.

    # Plot setup
    fig, ax = plt.subplots(figsize=(12, 6))

    # Determine the max accuracy per condition
    max_per_condition = {
        cond: max(results[cond].values()) for cond in conditions
    }

    for i, algo in enumerate(all_algos):
        accs = [results[cond].get(algo, 0) for cond in conditions]
        offset = i * bar_width - (n_algos - 1) / 2 * bar_width
        bars = ax.bar(x + offset, accs, width=bar_width,
                    color=colors[i % len(colors)], label=algo)

        for j, bar in enumerate(bars):
            cond = conditions[j]
            acc = accs[j]
            is_max = np.isclose(acc, max_per_condition[cond])  # Avoid float precision issues

            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.01,
                f"{acc*100:.1f}%",
                ha='center',
                va='bottom',
                fontsize=9 if is_max else 6,
                fontweight='bold' if is_max else 'normal',
                color='black',
                rotation=0
            )
    ax.axhline(0.25, color='k', linestyle='--', linewidth=1)
    ax.text(x=len(conditions) - 0.6, y=0.25, s='Chance', color='k', va='center', ha='left', fontsize=10, style='italic')

    cond_names = ['image', 'sound', 'text']

    # Formatting
    ax.set_xticks(x)
    ax.set_xticklabels(cond_names, fontsize=11, fontweight='bold', rotation=0)  # 0° is horizontal
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0.2, 1.02)
    ax.set_title("Decoding Accuracy by Algorithm and Condition")
    #ax.legend(title="Algorithm", bbox_to_anchor=(1.05, 1), loc="upper left")
    ax.legend(title="Algorithm", loc="upper right")
    ax.grid(True)
    plt.tight_layout()
    # plt.show()
    
    time_now = datetime.now()
    formatted_time = time_now.strftime("%m_%d_%Y_%H_%M_%S")

    fname = os.path.join(base_dir, 'Algos', f"algorithm_comparison_{formatted_time}.png")
    fig.savefig(fname, dpi=300, bbox_inches='tight')


def main():
    # layout = get_data("PictureNaming", root=config.LAB_root)
    root = '/Users/areti/Desktop/Box/CoganLab/BIDS-1.3_PictureNaming/BIDS'
    #root = '/hpc/home/akm87/workspace/BIDS-1.3_PictureNaming/BIDS'
    test_algos(root)
    
    algo = 'SVM'
    # results = load_results_variance(root, algo, 'sliding_window')
    # stats = load_significance_masks(root, algo)
    # run_pairs(root, results, stats, algo, post_fix = '_LS', window=10)

    # results = load_results_variance(root, algo, 'single_cond')
    # filter_single_cond_accuracies(results)
    # plot_best_variances_single_cond(root, results, algo)

    # results = load_results_variance(root, algo, 'sliding_window')
    # filter_sliding_window_accuracies(results)
    
    # results = load_results_variance(root, algo, 'single_cond')
    # filter_single_cond_accuracies(results)

    # results = load_results(root, algo, 'sliding_window')
    # run_pairs(root, results, algo, post_fix = '_LS', window=10)

    # results = load_results_variance(root, algo, 'sliding_window')
    # filter_sliding_window_accuracies(results)
    
    # results = load_results_variance(root, algo, 'sliding_window')
    # filter_sliding_window_accuracies(results)
    # results = load_results(root, algo, 'single_cond')


if __name__ == '__main__':
    main()