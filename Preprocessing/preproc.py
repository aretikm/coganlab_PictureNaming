import logging

import os
import argparse
from itertools import product

import utils.preproc_helpers as ph
import utils.config as config
from ieeg.io import get_data
import traceback
import sys


def parse_args():
    parser = argparse.ArgumentParser(description="Preprocessing pipeline for PictureNaming")
    parser.add_argument('--subject', type=str, required=True)
    parser.add_argument('--tasks', nargs='+',required=True,help='List of tasks to run (options: line, wavelet, multitaper, gamma, gamma_parallel)')    
    parser.add_argument('--debug', type=int, choices=[0, 1], default=0)
    parser.add_argument('--epochs', type=int, default=0)
    parser.add_argument('--plot', type=int, choices=[0, 1], default=0)
    parser.add_argument('--mark_chans', type=int, choices=[0, 1], default=0)
    parser.add_argument('--njobs', type=int, default=-1)
    return parser.parse_args()


def setup_logging(debug):
    level = logging.DEBUG if debug else logging.INFO

    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S',
        stream=sys.stdout,
    )
    logger = logging.getLogger(__name__)


def get_subject_list(layout, allowed_subjects=None):
    all_subjects = layout.get(return_type="id", target="subject")
    subjects = [s for s in all_subjects if s not in config.BAD_PATIENTS]
    if allowed_subjects:
        subjects = [s for s in subjects if s in allowed_subjects]
    return subjects


def convert_sub_id(sub):
    if not sub.startswith('D'):
        raise ValueError(f"Subject ID must start with 'D': {sub}")
    
    num_part = sub[1:]  # strip the 'D'
    if not num_part.isdigit():
        raise ValueError(f"Subject ID must have digits after 'D': {sub}")
    
    return f"D{int(num_part):04d}"

def get_epoch_config(epoch_mode):
    if epoch_mode == 0:
        return ('Cue', 'StartCue', 'Stimulus/image', 'Stimulus/text', 'Stimulus/sound',
                'StimulusOffset/image', 'StimulusOffset/text', 'StimulusOffset/sound',
                'GoCue/ListenSpeak', 'Response')

    elif epoch_mode == 1:  # SPLIT STIM, NOT RESPONSE
        epochs = tuple(
            ["Cue", "StartCue", "Response"] +
            list(map("/".join, product(
                ['Stimulus/image', 'Stimulus/text', 'Stimulus/sound',
                 'StimulusOffset/image', 'StimulusOffset/text', 'StimulusOffset/sound'],
                ['ListenSpeak', 'JustListen']
            )))
        )
        return epochs

    elif epoch_mode == 2:  # SPLIT RESPONSE
        epochs = tuple(["Cue", 'StartCue',
                         'Response/image/ListenSpeak', 'Response/text/ListenSpeak',
                         'Response/sound/ListenSpeak', 'Response/visual/ListenSpeak'])
        return epochs

    elif epoch_mode == 3:  # VISUAL - COMBINING IMAGE AND TEXT
        return ('Cue', 'StartCue',
                'Stimulus/visual/ListenSpeak', 'StimulusOffset/visual/ListenSpeak')

    elif epoch_mode == 4:  # ALL
        epochs = tuple(
            ["Cue", 'StartCue', "Response", "GoCue"] +
            list(map("/".join, product(
                ['Stimulus/image', 'Stimulus/text', 'Stimulus/sound', 'Stimulus/visual',
                 'StimulusOffset/image', 'StimulusOffset/text', 'StimulusOffset/sound', 'StimulusOffset/visual'],
                ['ListenSpeak', 'JustListen']
            ))) +
            list(map("/".join, product(
                ['Response/image', 'Response/text', 'Response/sound', 'Response/visual'],
                ['ListenSpeak']
            ))) +
            list(map("/".join, product(
                ['GoCue/image', 'GoCue/text', 'GoCue/sound', 'GoCue/visual'],
                ['ListenSpeak']
            )))
        )
        return epochs

    elif epoch_mode == 5:  # just response, sound, and vis - for muscle chan
        return ("Cue", 'Stimulus/image', 'Stimulus/sound', 'Response')

    elif epoch_mode == 6:
        return ("Cue", "Response")


TASKS_NEED_DATA = {'wavelet', 'multitaper', 'gamma', 'extract_gamma', 'add_start', 'extract_gamma_continuous', 'extract_gamma_stimoffset', 'gamma_perm_parallel_stimoffset'}
TASKS_NEED_LAYOUT = {'line'}

TASK_DISPATCH = {
    'line': lambda layout, sub, args, epochs: ph.line_filter_wrapper(layout, sub, good=None),
    'wavelet': lambda layout, sub, args, epochs: ph.run_wavelet_spec(layout, sub, good=args.good, ep=epochs, plot=args.plot),
    'extract_gamma': lambda layout, sub, args, epochs: ph.extract_gamma(layout, good=args.good, ep=epochs, sub=sub, njobs=args.njobs),
    'extract_gamma_stimoffset': lambda layout, sub, args, epochs: ph.extract_gamma_stimoffset(layout, args.good, sub, njobs=args.njobs),
    'extract_gamma_continuous': lambda layout, sub, args, epochs: ph.extract_gamma_continuous(layout, raw=args.good, sub=sub, njobs=args.njobs),
    'multitaper': lambda layout, sub, args, epochs: ph.run_multitaper_spec(layout, sub, good=args.good, ep=epochs, plot=args.plot),
    'gamma': lambda layout, sub, args, epochs: ph.run_gamma_perm(layout, sub, good=args.good, ep=epochs),
    'gamma_parallel': lambda layout, sub, args, epochs: ph.run_gamma_perm_parallel(layout, sub),
    'gamma_perm_parallel_stimoffset': lambda layout, sub, args, epochs: ph.run_gamma_perm_parallel_stimoffset(layout, sub, njobs=args.njobs),
    'add_start': lambda layout, sub, args, epochs: ph.add_start_cue(layout, args.good, sub)
}


def run_preprocessing(args):
    sub = convert_sub_id(args.subject)
    logging.info(f"RUNNING PATIENT {sub}")
    epochs = get_epoch_config(args.epochs)
    task_list = args.tasks 
    logging.info(f"{sub}: Running tasks {task_list}")

    if sub in config.BAD_PATIENTS:
        logging.warning(f"{sub} is in BAD_PATIENTS. Skipping.")
        return

    if any(task in TASKS_NEED_LAYOUT for task in task_list):
        from bids import BIDSLayout  # pybids
        PN_path = os.path.join(config.LAB_root, 'BIDS-1.3_PictureNaming', 'BIDS')
        layout = BIDSLayout(PN_path, derivatives=False)
        args.good = None  # won't be used
        print(layout)
    elif any(task in TASKS_NEED_DATA for task in task_list):
        layout = get_data("PictureNaming", root=config.LAB_root)
        logging.info(layout)
        logging.info(f"{sub}: Loading clean data (needed for tasks: {task_list})")
        args.good = ph.load_data_wrapper(layout, sub, deriv="clean", car=True, mark_chans=args.mark_chans)
        
    else:
        root = os.path.join(config.LAB_root, 'BIDS-1.3_PictureNaming', 'BIDS')
        logging.info('Using root: ' + root)
        layout = root
        args.good = None  # won't be used      

    # Validate tasks
    invalid_tasks = set(task_list) - set(TASK_DISPATCH.keys())
    if invalid_tasks:
        raise ValueError(f"Unknown tasks: {invalid_tasks}")

    for task in task_list:
        logging.info(f"RUNNING TASK {task}")
        try:
            TASK_DISPATCH[task](layout, sub, args, epochs)
            logging.info(f"SUB {sub} TASK {task} DONE")
        except Exception:
            logging.exception(f"Error in subject {sub}, task {task}")
            if args.debug:
                raise


def main():
    args = parse_args()
    setup_logging(args.debug)
    run_preprocessing(args)

    # layout = get_data("PictureNaming", root=config.LAB_root)

    # subjects = get_subject_list(layout, args.subjects)
    # task_list = args.tasks.split(',')

    # opt = {
    #     "Debug": args.debug,
    #     "General": args.general,
    #     "Plot": args.plot,
    #     "Subjects": {sub: task_list for sub in subjects},
    #     "Mark_chans": args.mark_chans
    # }

    # if config.env_var is None:
    #     logging.info(f"Running Preprocessing with options: {opt}")

    # epochs = get_epoch_config(opt["General"])

    # run_preprocessing(layout, subjects, task_list, epochs, opt["Debug"], opt["Plot"], opt['Mark_chans'])


if __name__ == "__main__":
    main()