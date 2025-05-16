import logging
logger = logging.getLogger(__name__)


BAD_PATIENTS = ['D0075', 'D0076', 'D0080', 'D0082', 'D0085', 'D0091', 'D0092', 'D0097', 'D0100', 'D0103', 'D0115',#check excel
                'D0081', 'D0090', 'D0119', 'D0121', 'D0122', 'D0123', 'D0125'] # patients not preprocessed yet


from sys import platform
import os

HOME = os.path.expanduser("~")

if platform == 'linux':
    LAB_root = os.path.join(HOME, "workspace")
    # add evironment variable here
    try:
        env_var: str = os.environ['SLURM_ARRAY_TASK_ID']
        logging.info("Running through slurm, env_var={}".format(env_var))
    except KeyError:
        env_var=None
else:
    LAB_root = os.path.join(HOME, "Box", "CoganLab")
    env_var = None
    logging.info("Running locally")

