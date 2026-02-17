import logging
logger = logging.getLogger(__name__)


BAD_PATIENTS = ['D0075', 'D0076', 'D0080', 'D0082', 'D0091', 'D0097', 'D0103', 'D0115', 'D0117', 'D0120', 'D0124']


from sys import platform
import os

HOME = os.path.expanduser("~")

if platform == 'linux':
    LAB_root = os.path.join(HOME, "workspace")
    logging.info('Running on Linux')
    # # add evironment variable here
    # env_var = None
    # try:
    #     env_var: str = os.environ['SLURM_ARRAY_TASK_ID']
    #     logging.info("Running through slurm, env_var={}".format(env_var))
    # except KeyError:
    #     env_var=None
elif platform == 'darwin':
    LAB_root = os.path.join(HOME, "Desktop", "Box", "CoganLab")
    # env_var = None
    logging.info("Running on Mac")
else:
    LAB_root = os.path.join(HOME, "Box", "CoganLab")
    # env_var = None
    logging.info("Running on Windows")

