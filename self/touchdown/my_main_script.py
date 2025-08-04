from arena5.core.stems import *
from arena5.core.utils import mpi_print
from arena5.core.policy_record import *
import my_config as cfg
from make_env import make_env

arena = make_stem(make_env,
                  cfg.LOG_COMMS_DIR, cfg.OBS_SPACES, cfg.ACT_SPACES)

policy_types = {1:"ppo", 2:"random"}

match_list = [[1,2]]

arena.kickoff(match_list, policy_types,
              15000, render=False, scale=True)