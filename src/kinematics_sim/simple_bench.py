import time

import numpy as np
import PIL.Image
import pyroki as pk
import trimesh
import viser
from trimesh.visual.material import SimpleMaterial
from trimesh.visual.texture import TextureVisuals
from viser.extras import ViserUrdf

from kinematics_sim.robot_viewer import load_urdf
from kinematics_sim.utils.solve_ik import solve_ik

CUBE_SIZE = 0.04


def make_striped_image() -> PIL.Image.Image:
    img = PIL.Image.new("RGB", (32, 32))
    pixels = np.array(img)
    pixels[:16, :] = (0, 0, 255)  # superior -> blue
    pixels[16:, :] = (255, 0, 0)  # inferior -> red

    return PIL.Image.fromarray(pixels)


def make_textured_cube() -> trimesh.Trimesh:
    h = CUBE_SIZE / 2
    x, y, z = np.eye(3)
    faces_axes = [
        (x, y, z),
        (-x, -y, z),
        (y, -x, z),
        (-y, x, z),
        (z, x, y),
        (-z, x, -y),
    ]
    side_uv = [(0.05, 0.05), (0.95, 0.05), (0.95, 0.95), (0.05, 0.95)]
    top_uv = [(0.55, 0.55), (0.95, 0.55), (0.95, 0.95), (0.55, 0.95)]
    bottom_uv = [(0.55, 0.05), (0.95, 0.05), (0.95, 0.45), (0.55, 0.45)]
    face_uvs = [side_uv, side_uv, side_uv, side_uv, top_uv, bottom_uv]

    verts: list[np.ndarray] = []
    tris: list[list[int]] = []
    uvs: list[tuple[float, float]] = []
    for (n, u, v), corners in zip(faces_axes, face_uvs):
        base = len(verts)
        verts += [
            n * h - u * h - v * h,
            n * h + u * h - v * h,
            n * h + u * h + v * h,
            n * h - u * h + v * h,
        ]
        tris += [[base, base + 1, base + 2], [base, base + 2, base + 3]]
        uvs += corners

    return trimesh.Trimesh(
        vertices=np.array(verts),
        faces=np.array(tris),
        visual=TextureVisuals(
            uv=np.array(uvs, dtype=np.float32),
            material=SimpleMaterial(image=make_striped_image()),
        ),
        process=False,
    )


def main() -> None:
    urdf = load_urdf()
    robot = pk.Robot.from_urdf(urdf)

    server = viser.ViserServer()
    _ = server.scene.add_grid("/ground", width=2, height=2)
    urdf_vis = ViserUrdf(server, urdf, root_node_name="/robot")

    joints = solve_ik(
        robot,
        "claw_tcp_link",
        np.array((0, 1, 0, 0)),
        np.array((500e-3, 0.0, 200e-3)),
    )

    urdf_vis.update_cfg(joints)

    print(f"Joints {robot.joints.num_actuated_joints}")
    print(f"Joints IK {joints.shape}")

    # print(robot.joint_var_cls(0).)

    _ = server.scene.add_transform_controls(
        "/cube", position=(1.0, 0.0, CUBE_SIZE / 2), scale=0.25
    )

    _ = server.scene.add_mesh_trimesh(
        "/cube/mesh",
        mesh=make_textured_cube(),
        cast_shadow=False,
        receive_shadow=False,
    )

    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
