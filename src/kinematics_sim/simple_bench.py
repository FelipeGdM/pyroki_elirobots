import time
from typing import Any

import numpy as np
import PIL.Image
import pyroki as pk
import trimesh
import viser
from numpy import dtype, ndarray
from numpy._typing._shape import _AnyShape
from trimesh.visual.material import SimpleMaterial
from trimesh.visual.texture import TextureVisuals
from viser.extras import ViserUrdf
from viser.transforms import SE3, SO3

from kinematics_sim.robot_viewer import load_urdf
from kinematics_sim.utils.solve_ik import solve_ik, solve_ik_reg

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

    # seed_position = np.array([0, -np.pi / 2, 0, 0, 0, 0, 0, 0])
    seed_position = np.array([0, 0, 0, 0, 0, 0, 0, 0]).astype(np.float32)

    urdf_vis.update_cfg(seed_position)

    # _ = server.scene.add_transform_controls(
    #     "/cube",
    #     position=(1.0, 0.0, CUBE_SIZE / 2),
    #     scale=0.1,
    # )

    cube_pos = np.array((500e-3, 0.0, CUBE_SIZE / 2))
    cube = server.scene.add_frame("/cube", position=cube_pos, show_axes=False)
    _ = server.scene.add_mesh_trimesh(
        "/cube/mesh",
        mesh=make_textured_cube(),
        cast_shadow=False,
        receive_shadow=False,
    )

    joints = seed_position

    # basedpyright cannot narrow np.ndarray (from seed_position) to jax Array
    fk = robot.forward_kinematics(joints)  # pyright: ignore[reportArgumentType]
    ee_pose = fk[robot.links.names.index("claw_tcp_link")]
    print(f"EE position: {ee_pose[4:]}, orientation (quat): {ee_pose[:4]}")

    try:
        cube_rel: SE3 | None = None
        while True:
            for i in range(200):
                # joints = solve_ik(
                # joints: ndarray[_AnyShape, dtype[Any]] = solve_ik_reg(
                #     robot,
                #     "claw_tcp_link",
                #     np.array((0, 1, 0, 0)),
                #     np.array((i * 1e-3 + 200e-3, 0.0, 200e-3)),
                #     seed_position,
                #     2.0,
                # )

                joints = solve_ik(
                    robot,
                    "claw_tcp_link",
                    np.array((0, 1 / np.sqrt(2), 1 / np.sqrt(2), 0)),
                    np.array((i * 1e-3 + 400e-3, 0.0, CUBE_SIZE / 2)),
                    joints,
                )

                urdf_vis.update_cfg(joints)

                # basedpyright cannot narrow np.ndarray (from solve_ik) to jax Array
                fk = robot.forward_kinematics(joints)  # pyright: ignore[reportArgumentType]
                ee = fk[robot.links.names.index("claw_tcp_link")]

                t_tcp = SE3.from_rotation_and_translation(
                    SO3(np.asarray(ee[:4])), np.asarray(ee[4:])
                )
                if cube_rel is None and np.linalg.norm(ee[4:] - cube_pos) < 1e-3:
                    t_cube = SE3.from_rotation_and_translation(
                        SO3(np.asarray(cube.wxyz)), np.asarray(cube.position)
                    )
                    cube_rel = SE3.multiply(t_tcp.inverse(), t_cube)
                    print("Cube grabbed")
                if cube_rel is not None:
                    t_new = SE3.multiply(t_tcp, cube_rel)
                    cube.wxyz = t_new.rotation().wxyz
                    cube.position = t_new.translation()

                time.sleep(0.1)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
