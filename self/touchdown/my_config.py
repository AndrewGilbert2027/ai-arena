import os
LOG_COMMS_DIR = os.getcwd() + '/log_comms/'

# make_env script (current syntax assumes that the environment is multi-agent)
from make_env import make_env
temp = make_env()
OBS_SPACES = temp.observation_spaces
ACT_SPACES = temp.action_spaces
del temp

