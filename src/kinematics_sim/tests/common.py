import os

from kinematics_sim.tests import RESULTS_PATH


def create_results_dir() -> None:
    if not os.path.exists(RESULTS_PATH):
        os.mkdir(RESULTS_PATH)
