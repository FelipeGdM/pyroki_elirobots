from pathlib import Path
from typing import cast

import jax.numpy as jnp
import numpy as np
import pyroki as pk

from kinematics_sim.simple_bench_env import SimpleBenchEnv
from kinematics_sim.tests import RESULTS_PATH
from kinematics_sim.tests.common import create_results_dir
from kinematics_sim.utils.render import write_image
from kinematics_sim.utils.types_definition import GrabbedBlocksRecordType, WorldState
from kinematics_sim.utils.utils import load_urdf

TEST_NAME = Path(__file__).stem

NUM_ROBOTS = 1
NUM_JOINTS = 8
NUM_BLOCKS = 1


def run_test():

    create_results_dir()

    robot_urdf = load_urdf()

    robot = pk.Robot.from_urdf(robot_urdf)

    ee_index = robot.links.names.index("claw_tcp_link")

    ee_fk = robot.forward_kinematics(jnp.zeros((NUM_ROBOTS, NUM_JOINTS)))[:, ee_index, :]

    print(f"{ee_fk=}")

    env = SimpleBenchEnv(robot_urdf, render_mode="rgb_array", block_count=1)

    world_state = (
        WorldState.build_new(
            NUM_ROBOTS,
            NUM_JOINTS,
            NUM_BLOCKS,
        )
        .replace(
            blocks=jnp.array([[1.0, 0.0, 0.0, 0.0, ee_fk[0, 4], ee_fk[0, 5], ee_fk[0, 6]]]),
        )
        .replace(
            grabbed_blocks=GrabbedBlocksRecordType.build_new(1).replace(block_id=jnp.array([0])),
        )
    )

    # action = jnp.ones((8,)) * 0.1
    action = jnp.zeros(8).at[1].set(-0.5)

    _ = env.reset()

    env.world_state = world_state

    img0 = cast(np.ndarray, env.render())

    obs, rew, term, trunc, info = env.step(action)

    img1 = cast(np.ndarray, env.render())

    write_image(img0, RESULTS_PATH / f"{TEST_NAME}_output0.png")
    write_image(img1, RESULTS_PATH / f"{TEST_NAME}_output1.png")


if __name__ == "__main__":
    run_test()
