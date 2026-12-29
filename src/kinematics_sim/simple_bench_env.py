import pyglet

# Render offscreen without a display server; must be set before any
# ``pyglet.window`` import (which ``trimesh.viewer.windowed`` triggers).
pyglet.options["headless"] = True

from pathlib import Path
from typing import Any, Literal, SupportsFloat, cast, override

import gymnasium as gym
import jax
import jax.numpy as jnp
import jaxlie
import numpy as np
import pyroki as pk
import trimesh
import yourdfpy
from flax import serialization
from gymnasium.core import ActType, ObsType
from jax._src.basearray import Array
from jaxtyping import Float32, Int32
from pyroki._robot import Robot
from trimesh.viewer.windowed import SceneViewer
from typeguard import check_type
from yourdfpy.urdf import URDF

from kinematics_sim.utils.render import build_scene, decode_png, draw, sync_robot, write_image
from kinematics_sim.utils.types_definition import (
    # BlocksStateType,
    # GrabbedBlocksRecordType,
    # RobotsStateType,
    NO_BLOCK,
    WorldState,
)
from kinematics_sim.utils.utils import block_name_from_id, load_urdf, pose_matrix

# IMAGE_SIZE = (680, 400)

IMAGE_SIZE = (640, 480)


# RobotState = Float32[jax.Array, "num_joints"]


# ObsType = dict[Literal["robots", "blocks"], Any]

# @struct.dataclass
# class RobotState:
#     joints: Float32[jax.Array, ...]

# @struct.dataclass
# class BlockState:
#     id: jnp.int16
#     pos: Float32[jax.Array, 3]
#     quat: Float32[jax.Array, 4]


@jax.jit
def _compute_new_world_state(
    robot: pk.Robot,
    world_state: WorldState,
    action: Float32[jax.Array, "..."],
    joints_limits: Float32[jax.Array, "..."] | float = 1,
) -> WorldState:

    ###############################################################################################################
    # Compute robots' state
    ###############################################################################################################

    robot_state = world_state.robots + joints_limits * action

    ###############################################################################################################
    # Compute blocks' state
    ###############################################################################################################

    # End-effector pose of every robot in pyroki's [w, x, y, z, tx, ty, tz] order.
    ee_index = robot.links.names.index("claw_tcp_link")
    ee_fk = robot.forward_kinematics(robot_state)[:, ee_index, :]
    ee_se3 = jaxlie.SE3.from_rotation_and_translation(jaxlie.SO3(ee_fk[:, :4]), ee_fk[:, 4:])

    # WorldState SE3 poses are stored as [w, x, y, z, tx, ty, tz] (pyroki order).
    base = world_state.grabbed_blocks.base_transform
    base_se3 = jaxlie.SE3.from_rotation_and_translation(jaxlie.SO3(base[:, :4]), base[:, 4:])

    # The blocks' pose is attached to the robot's ende effector, so its new pose is the composition of the its pose
    # in the end effector's reference and the pose of the end effector itself
    block_se3 = ee_se3 @ base_se3
    new_blocks = jnp.concatenate([block_se3.rotation().wxyz, block_se3.translation()], axis=-1)

    blocks = world_state.blocks
    block_ids = world_state.grabbed_blocks.block_id
    # Route NO_BLOCK updates out of bounds so ``mode="drop"`` ignores them.
    index = jnp.where(block_ids != NO_BLOCK, block_ids, blocks.shape[0])
    blocks = blocks.at[index].set(new_blocks, mode="drop")

    return world_state.replace(robots=robot_state, blocks=blocks)


class SimpleBenchEnv(gym.Env):
    metadata: dict[str, Any] = {  # noqa: RUF012
        "render_modes": ["human", "rgb_array"],
        "render_fps": 4,
    }

    def __init__(
        self,
        robot_urdf: yourdfpy.URDF,
        render_mode: str | None = None,
        joint_limits: float = 1,
        block_size: float = 40e-3,
        block_count: int = 3,
    ) -> None:

        self._robot_urdf: URDF = robot_urdf

        self._robot: Robot = pk.Robot.from_urdf(robot_urdf)

        self._block_count: int = block_count

        self._block_size: float = block_size

        self._world_state: WorldState = WorldState.build_new(
            1,
            self._robot.joints.num_actuated_joints,
            self._block_count,
        )

        print(f"{self._robot.joints.num_actuated_joints=}")

        # Define what the agent can observe
        # Dict space gives us structured, human-readable observations
        self.observation_space: gym.spaces.Space[dict[str, gym.spaces.Space[Any]]] = gym.spaces.Dict(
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

        self.action_space: gym.spaces.Space[Any] = gym.spaces.Box(
            -1,
            1,
            shape=(self._robot.joints.num_actuated_joints,),
            dtype=np.float32,
        )

        assert render_mode is None or render_mode in self.metadata["render_modes"]
        self.render_mode: str | None = render_mode

        self.scene: None | trimesh.Scene = None
        self.scene_viewer: None | SceneViewer = None

        if self.render_mode == "rgb_array":
            base_transform = pose_matrix(np.asarray(self.world_state.robots_base_link[0], dtype=np.float32))

            self.scene = build_scene(
                self._robot_urdf,
                base_transform,
                self._block_count,
                self._block_size,
                IMAGE_SIZE,
            )
            self.scene_viewer = SceneViewer(
                self.scene,
                start_loop=False,
                visible=False,
                resolution=IMAGE_SIZE,
                record=True,
            )

    @property
    def world_state(self) -> WorldState:
        return self._world_state

    @world_state.setter
    def world_state(self, new_value: WorldState):
        """Updates the internal state of the world

        This function should not be called directly, the intended way of updating the world is
        calling step()

        Args:
            new_value (WorldState): The desired new world state
        """
        self._world_state = new_value

    @property
    def world_obs(self):
        return serialization.to_state_dict(self.world_state)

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

        self.world_state = self.world_state.reset()

        obs = self.world_obs
        info = self._get_world_info()

        # After creating the pyglet window, the first render warms the cache
        # and returns a black screen
        if self.render_mode == "rgb_array":
            _ = self.render()

        return obs, info

    @override
    def step(self, action: ActType) -> tuple[ObsType, SupportsFloat, bool, bool, dict[str, Any]]:

        check_type(action, Float32[jax.Array, f"{self._robot.joints.num_actuated_joints}"])

        ###############################################################################################################
        # Physics step
        ###############################################################################################################

        # 1. Check if grabbed state changed (claw movement)

        # 2. Check if released blocks are in valid positions

        # 3. Update objects positions
        self.world_state = _compute_new_world_state(self._robot, self.world_state, action)

        # 4. Check collisions

        ###############################################################################################################
        # Compute RL data
        ###############################################################################################################

        terminated = False
        reward: SupportsFloat = 1.0 if terminated else 0.0
        obs: Any = self.world_obs
        info: dict[str, Any] = self._get_world_info()

        return obs, reward, terminated, False, info

    @override
    def render(self):
        if self.render_mode != "rgb_array" or type(self.scene) != trimesh.Scene:
            return

        ###############################################################################################################
        # Update robots positions
        ###############################################################################################################

        self._robot_urdf.update_cfg(self.world_state.robots[0].tolist())

        base_transform = pose_matrix(np.asarray(self.world_state.robots_base_link[0], dtype=np.float32))
        sync_robot(self.scene, self._robot_urdf, base_transform)

        ###############################################################################################################
        # Update blocks positions
        ###############################################################################################################

        for block_id in range(self._block_count):
            block_name = block_name_from_id(block_id)

            block_se3 = np.array(self.world_state.blocks[block_id], dtype=np.float32)

            self.scene.graph[block_name] = pose_matrix(block_se3)

        ###############################################################################################################
        # Draw!
        ###############################################################################################################

        draw(self.scene_viewer)

        recordings = cast(list[bytes], self.scene.metadata["recording"])

        data = decode_png(recordings[-1])

        recordings.clear()

        return data


if __name__ == "__main__":
    # env = SimpleBenchEnv(load_urdf())

    # world_state = WorldState.build_new(1, 8, 1)
    # # new_state = SimpleBenchEnv._compute_new_world_state(
    # new_state = _compute_new_world_state(world_state, action, joints_limits=1.0)
    # print(new_state)

    robot_urdf = load_urdf()

    env = SimpleBenchEnv(robot_urdf, render_mode="rgb_array", block_count=1)

    # action = jnp.ones((8,)) * 0.1
    action = jnp.zeros(7).at[1].set(-1)

    _ = env.reset()

    # img = cast(np.ndarray, env.render())
    # img = cast(np.ndarray, env.render())
    img0 = cast(np.ndarray, env.render())

    obs, rew, term, trunc, info = env.step(action)

    img1 = cast(np.ndarray, env.render())

    write_image(img0, Path("./output0.png"))
    write_image(img1, Path("./output1.png"))
