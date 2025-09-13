import logging

import os
import argparse
from itertools import product

import utils.preproc_helpers as ph
import utils.config as config
from ieeg.io import get_data
import traceback

def parse_args():
    parser = argparse.ArgumentParser(description="Preprocessing pipeline for PictureNaming")
    parser.add_argument('--subjects', nargs='+', help='List of subjects to run (e.g., D0080 D0081)', default=None)
    parser.add_argument('--tasks', type=str, help='Comma-separated list of tasks (options: line, wavelet, multitaper, gamma)')
    parser.add_argument('--debug', type=int, choices=[0, 1], default=0)
    parser.add_argument('--general', type=int, default=0)
    parser.add_argument('--plot', type=int, choices=[0, 1], default=0)
    parser.add_argument('--mark_chans', type=int, choices=[0, 1], default=0)
    return parser.parse_args()


def setup_logging(debug):
    logs_dir = os.path.join(os.path.dirname(__file__), "logs")
    os.makedirs(logs_dir, exist_ok=True)
    log_path = os.path.join(logs_dir, "preproc.log")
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


def get_subject_list(layout, allowed_subjects=None):
    all_subjects = layout.get(return_type="id", target="subject")
    subjects = [s for s in all_subjects if s not in config.BAD_PATIENTS]
    if allowed_subjects:
        subjects = [s for s in subjects if s in allowed_subjects]
    return subjects


def get_epoch_config(general_mode):
    if general_mode == 0:
        return ('StartCue', 'Stimulus/image', 'Stimulus/text', 'Stimulus/sound', 'GoCue/ListenSpeak', 'Response')
    
    elif general_mode == 1: # SPLIT STIM, NOT RESPONSE
        epochs = tuple(
            ["StartCue", "Response"] +
            list(map("/".join, product(['Stimulus/image', 'Stimulus/text', 'Stimulus/sound'],
                                       ['ListenSpeak', 'JustListen'])))
        )
        return epochs
    
    elif general_mode == 2: # SPLIT RESPONSE
        epochs = tuple(["StartCue", 'Response/image/ListenSpeak', 'Response/text/ListenSpeak', 'Response/sound/ListenSpeak', 'Response/visual/ListenSpeak'])
        return epochs
    
    elif general_mode == 3: # VISUAL - COMBINING IMAGE AND TEXT
        return ('StartCue', 'Stimulus/visual/ListenSpeak')
    
    elif general_mode == 4: # ALL
        epochs = tuple(
            ["StartCue", "Response", "GoCue"] +
            list(map("/".join, product(['Stimulus/image', 'Stimulus/text', 'Stimulus/sound', 'Stimulus/visual'], ['ListenSpeak', 'JustListen']))) + 
            list(map("/".join, product(['Response/image', 'Response/text', 'Response/sound', 'Response/visual'], ['ListenSpeak'])))
        )
        return epochs
    elif general_mode == 5: #just response, sound, and vis- for  muscle chan
        return ("StartCue", 'Stimulus/image','Stimulus/sound', 'Response')
    
    elif general_mode==6:
        return ("StartCue", "Response") #, "GoCue")


def run_preprocessing(layout, subjects, task_list, epochs, debug, plot_in, mark):
    for sub in subjects:
        if config.env_var is not None and int(sub[1:]) != int(config.env_var):
            continue

        logging.info(f"RUNNING PATIENT {sub}")

        for sub_task in task_list:
            logging.info(f"RUNNING TASK {sub_task}")

            if sub == 'Test':
                ph.test_logger()
                continue

            try:
                if sub_task == 'line':
                    ph.line_filter_wrapper(layout, sub, deriv_folder='cleanWMusc')
                    continue
                
                if sub_task != 'gamma_parallel':
                    good = ph.load_data_wrapper(layout, sub, deriv="cleanWMusc", car=True, mark_chans=mark)

                if sub_task == 'wavelet':
                    ph.run_wavelet_spec(layout, sub, good, epochs, plot=plot_in)

                elif sub_task == 'multitaper':
                    ph.run_multitaper_spec(layout, sub, good, epochs, plot=plot_in)

                elif sub_task == 'gamma':
                    ph.run_gamma_perm(layout, sub, good, epochs)
                
                elif sub_task == 'extract_gamma':
                    ph.extract_gamma(layout, good, epochs, sub)
                
                elif sub_task == 'gamma_parallel':
                    ph.run_gamma_perm_parallel(layout, sub)
                
                elif sub_task == 'gamma_sound':
                    ph.run_gamma_perm(layout, sub, good, epochs, base_epoch='stim_sound_LS', base_time=(0, 0.5))
                
                elif sub_task == 'gamma_image':
                    ph.run_gamma_perm(layout, sub, good, epochs, base_epoch='stim_image_LS', base_time=(0, 0.5))
                    
                elif sub_task == 'gamma_text':    
                    ph.run_gamma_perm(layout, sub, good, epochs, base_epoch='stim_text_LS', base_time=(0, 0.5))

                elif sub_task == 'plot_spec':
                    ph.plot_specs(layout, sub, good, epochs)

                else:
                    msg = f"Unknown task specified: {sub_task}"
                    logging.warning(msg)
                    if debug:
                        raise ValueError(msg)
                logging.info(f"SUB {sub} TASK {sub_task} DONE")

            except Exception as e:
                tb = traceback.format_exc()
                logging.error(f"\n\n\nSub: {sub}, Task: {sub_task}\n\tError: {e}\n\tTraceback:\n{tb}")
                if debug:
                    raise e
                else:
                    continue


def main():
    args = parse_args()
    setup_logging(args.debug)

    layout = get_data("PictureNaming", root=config.LAB_root)

    subjects = get_subject_list(layout, args.subjects)
    task_list = args.tasks.split(',')

    opt = {
        "Debug": args.debug,
        "General": args.general,
        "Plot": args.plot,
        "Subjects": {sub: task_list for sub in subjects},
        "Mark_chans": args.mark_chans
    }

    if config.env_var is None:
        logging.info(f"Running Preprocessing with options: {opt}")

    epochs = get_epoch_config(opt["General"])

    run_preprocessing(layout, subjects, task_list, epochs, opt["Debug"], opt["Plot"], opt['Mark_chans'])


if __name__ == "__main__":
    main()