import os
import time
from pathlib import Path

import numpy as np
import pyroki as pk
import viser
import yourdfpy
from viser.extras import ViserUrdf

URDF_PATH = Path(__file__).parent / "assets" / "ec63" / "ec63_description.urdf"



def create_fhandler(mesh_dir: str):

    def fhandler(fname: str):
        if os.path.isabs(fname):
            return fname
        else:
            return os.path.join(mesh_dir, fname)

    return fhandler

def load_urdf() -> yourdfpy.URDF:
    mesh_dir = str(URDF_PATH.parent)
    urdf = yourdfpy.URDF.load(
        URDF_PATH,
        filename_handler=create_fhandler(mesh_dir)        ,
    )
    joint1 = urdf.joint_map["joint1"]
    if joint1.limit is None:
        joint1.limit = yourdfpy.Limit(lower=-6.2832, upper=6.2832, effort=1e10, velocity=3.3161)
    return urdf


def main() -> None:
    urdf = load_urdf()
    robot = pk.Robot.from_urdf(urdf)

    server = viser.ViserServer()
    _ = server.scene.add_grid("/ground", width=2, height=2)
    urdf_vis = ViserUrdf(server, urdf, root_node_name="/base")
    urdf_vis.update_cfg(np.zeros(robot.joints.num_actuated_joints))

    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()