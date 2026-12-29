import os
from collections.abc import Callable
from typing import cast

import numpy as np
import trimesh.transformations as tf
import yourdfpy

from kinematics_sim.assets import ASSETS_PATH

URDF_PATH = ASSETS_PATH / "ec63" / "ec63_description.urdf"


def block_name_from_id(id: int) -> str:
    return f"block{id:02}"


def pose_matrix(se3: np.ndarray) -> np.ndarray:
    """Build a 4x4 matrix from a ``[w, x, y, z, tx, ty, tz]`` pose."""
    matrix = np.asarray(cast(np.ndarray, tf.quaternion_matrix(se3[:4])), dtype=np.float32)
    matrix[:3, 3] = se3[4:]
    return matrix


def _create_mesh_handler(mesh_dir: str) -> Callable[[str], str]:
    def handler(fname: str) -> str:
        if os.path.isabs(fname):
            return fname
        return os.path.join(mesh_dir, fname)

    return handler


def load_urdf() -> yourdfpy.URDF:
    """Load the robot URDF, resolving relative mesh paths to its directory."""
    mesh_dir = str(URDF_PATH.parent)
    urdf = yourdfpy.URDF.load(URDF_PATH, filename_handler=_create_mesh_handler(mesh_dir))
    joint1 = urdf.joint_map["joint1"]
    if joint1.limit is None:
        joint1.limit = yourdfpy.Limit(lower=-6.2832, upper=6.2832, effort=1e10, velocity=3.3161)
    return urdf
