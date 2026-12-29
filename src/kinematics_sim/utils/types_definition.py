import jax
import jax.numpy as jnp
import numpy as np
import numpy.typing as npt
from beartype import beartype
from flax import struct
from jaxtyping import Float32, Int32

SO3_SIZE = 4
SE3_SIZE = SO3_SIZE + 3
NO_BLOCK = -1

"""
SE3 poses are stored as [w, x, y, z, tx, ty, tz, ] as pyroki
"""

RobotsStateType = Float32[jax.Array, "num_robots num_joints"]
RobotsBaseLinkPosType = Float32[jax.Array, f"num_robots {SE3_SIZE}"]
BlocksStateType = Float32[jax.Array, f"num_blocks {SE3_SIZE}"]
# GrabbedBlocksRecordType = Int32[jax.Array, "num_robots"]

RGBImage = npt.NDArray[np.uint8]  # shape (H, W, 3)


@beartype
class GrabbedBlocksRecordType(struct.PyTreeNode):
    block_id: Int32[jax.Array, "num_robots"]  # noqa: F821
    base_transform: Float32[jax.Array, f"num_robots {SE3_SIZE}"]

    # @jax.jit
    @staticmethod
    @beartype
    def build_new(num_robots: int) -> GrabbedBlocksRecordType:
        return GrabbedBlocksRecordType(
            block_id=jnp.full(shape=(num_robots,), fill_value=-1, dtype=jnp.int32),  # pyright: ignore[reportAny]
            base_transform=jnp.zeros(shape=(num_robots, SE3_SIZE)).at[:, 0].set(1),
        )


@beartype
class WorldState(struct.PyTreeNode):
    robots: RobotsStateType
    robots_base_link: RobotsBaseLinkPosType
    blocks: BlocksStateType
    grabbed_blocks: GrabbedBlocksRecordType

    # @jax.jit
    @staticmethod
    @beartype
    def build_new(num_robots: int, num_joints: int, num_blocks: int) -> WorldState:
        return WorldState(
            robots=jnp.zeros(shape=(num_robots, num_joints)),
            robots_base_link=jnp.zeros(shape=(num_robots, SE3_SIZE)).at[:, 0].set(1),
            blocks=jnp.zeros(shape=(num_blocks, SE3_SIZE)).at[:, 0].set(1),
            grabbed_blocks=GrabbedBlocksRecordType.build_new(num_robots),
        )

    # @jax.jit
    @beartype
    def reset(self) -> WorldState:
        num_robots = self.robots.shape[0]
        num_joints = self.robots.shape[1]
        num_blocks = self.blocks.shape[0]
        return WorldState.build_new(num_robots, num_joints, num_blocks)
