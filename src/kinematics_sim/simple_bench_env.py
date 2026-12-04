from typing import Any, SupportsFloat, override

import gymnasium as gym
import jax
import jax.numpy as jnp
import numpy as np
import pyroki as pk
import yourdfpy
from flax import struct
from gymnasium.core import ActType, ObsType
from jax._src.basearray import Array
from jaxtyping import Float32, Int32
from pyroki._robot import Robot
from typeguard import check_type

RobotState = Float32[jax.Array, "num_joints"]

# @struct.dataclass
# class RobotState:
#     joints: Float32[jax.Array, ...]


@struct.dataclass
class BlockState:
    id: jnp.int16
    pos: Float32[jax.Array, 3]
    quat: Float32[jax.Array, 4]


@struct.dataclass
class WorldState:
    robots: Float32[jax.Array, "num_robots num_joints"]
    blocks: Float32[jax.Array, "num_blocks 7"]


@jax.jit
def _compute_new_world_state(
    world_state: WorldState,
    action: Float32[jax.Array, "..."],
    joints_limits: Float32[jax.Array, "..."] | float,
) -> WorldState:
    robot_state = world_state.robots + joints_limits * action

    return WorldState(robots=robot_state, blocks=world_state.blocks)


class SimpleBenchEnv(gym.Env):
    metadata: dict[str, Any] = {  # noqa: RUF012
        "render_modes": ["human", "rgb_array"],
        "render_fps": 4,
    }

    def __init__(
        self,
        robot_urdf: yourdfpy.URDF,
        block_size: float = 40e-3,
        block_count: int = 3,
    ) -> None:

        self._robot: Robot = pk.Robot.from_urdf(robot_urdf)

        self._robot_state: jax.Array = jnp.zeros(self._robot.joints.num_actuated_joints)

        self._block_count: int = block_count

        self._block_size: float = block_size

        self._blocks_state: jax.Array = jnp.zeros((7, block_count))

        # Define what the agent can observe
        # Dict space gives us structured, human-readable observations
        self.observation_space: gym.spaces.Space[dict[str, gym.spaces.Space[Any]]] = (
            gym.spaces.Dict(
                spaces={
                    "agent": gym.spaces.Box(
                        -2 * jnp.pi,
                        2 * jnp.pi,
                        shape=(self._robot.joints.num_actuated_joints,),
                        dtype=np.float32,
                    ),
                    "blocks": gym.spaces.Box(
                        -1,
                        1,
                        shape=(3, self._block_count),
                        dtype=np.float32,
                    ),
                }
            )
        )

        self.action_space: gym.spaces.Space[Any] = gym.spaces.Box(
            -1,
            1,
            shape=(self._robot.joints.num_actuated_joints,),
            dtype=np.float32,
        )

    def _get_world_state(self):
        return {
            "agent": self._robot_state,
            "blocks": self._blocks_state,
        }

    def _get_world_info(self):
        return {"block_size": self._block_size}

    @override
    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ):

        # We need the following line to seed self.np_random
        _ = super().reset(seed=seed)

        self._robot_state = jnp.zeros_like(self._robot_state)
        self._blocks_state = jnp.zeros_like(self._blocks_state)

        obs = self._get_world_state()
        info = self._get_world_info()

        return obs, info

    @override
    def step(
        self, action: ActType
    ) -> tuple[ObsType, SupportsFloat, bool, bool, dict[str, Any]]:

        check_type(
            action, Float32[jax.Array, f"{self._robot.joints.num_actuated_joints}"]
        )

        #########################################################
        # Physics step
        #########################################################

        #########################################################
        # Compute RL data
        #########################################################

        terminated = False
        reward: SupportsFloat = 1.0 if terminated else 0.0
        obs: Any = self._get_world_state()
        info: dict[str, Any] = self._get_world_info()

        return obs, reward, terminated, False, info


if __name__ == "__main__":
    # env = SimpleBenchEnv(load_urdf())

    world_state = WorldState(robots=jnp.zeros((8,)), blocks=jnp.zeros((1, 7)))
    action = jnp.ones((8,)) * 0.1
    # new_state = SimpleBenchEnv._compute_new_world_state(
    new_state = _compute_new_world_state(world_state, action, joints_limits=1.0)
    print(new_state)
