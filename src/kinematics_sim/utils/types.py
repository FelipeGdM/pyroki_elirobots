import jax
import jax.numpy as jnp
import numpy as np
import numpy.typing as npt
from flax import struct
from jaxtyping import Float32, Int32

SE3_SIZE = 7
NO_BLOCK = -1

"""
SE3 poses are stored as [tx, ty, tz, w, x, y, z]
"""

RobotsStateType = Float32[jax.Array, "num_robots num_joints"]
RobotsBaseLinkPosType = Float32[jax.Array, f"num_robots {SE3_SIZE}"]
BlocksStateType = Float32[jax.Array, f"num_blocks {SE3_SIZE}"]
GrabbedBlocksRecordType = Int32[jax.Array, "num_robots"]

RGBImage = npt.NDArray[np.uint8]  # shape (H, W, 3)


@struct.dataclass
class WorldState:
    robots: RobotsStateType
    robots_base_link: RobotsBaseLinkPosType
    blocks: BlocksStateType
    grabbed_blocks: GrabbedBlocksRecordType

    @staticmethod
    def build_new(num_robots: int, num_joints: int, num_blocks: int):
        return WorldState(
            robots=jnp.zeros(shape=(num_robots, num_joints)),
            robots_base_link=jnp.zeros(shape=(num_robots, SE3_SIZE)).at[:, 7].set(1),
            blocks=jnp.zeros(shape=(num_blocks, SE3_SIZE)).at[:, 7].set(1),
            grabbed_blocks=jnp.full(
                shape=(num_robots,),
                fill_value=NO_BLOCK,
                dtype=jnp.int32,  # pyright: ignore[reportAny]
            ),
        )

    def reset(self):
        num_robots = self.robots.shape[0]
        num_joints = self.robots.shape[1]
        num_blocks = self.blocks.shape[0]
        return WorldState.build_new(num_robots, num_joints, num_blocks)

    # @jax.jit
    @staticmethod
    def partial_update(
        data: WorldState,
        *,
        robots: RobotsStateType | None = None,
        robots_base_link: RobotsBaseLinkPosType | None = None,
        blocks: BlocksStateType | None = None,
        grabbed_blocks: GrabbedBlocksRecordType | None = None,
    ):
        return WorldState(
            robots=robots if robots is not None else data.robots,
            robots_base_link=robots_base_link if robots_base_link is not None else data.robots_base_link,
            blocks=blocks if blocks is not None else data.blocks,
            grabbed_blocks=grabbed_blocks if grabbed_blocks is not None else data.grabbed_blocks,
        )
