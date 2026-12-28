"""Render a bench scene locally and save the result as a video file.

This script drives the end effector with IK toward a moving target, simulates
grabbing a cubic block, and renders every step offscreen with a single reused
:class:`trimesh.viewer.windowed.SceneViewer` (a :mod:`pyglet` OpenGL context).
This avoids recreating the window/context per frame, unlike
``trimesh.Scene.save_image``. The frames are encoded into an ``mp4`` next to
this file.
"""

from __future__ import annotations

import io
import os
from collections.abc import Callable
from pathlib import Path
from typing import cast

import pyglet

# Render offscreen without a display server; must be set before any
# ``pyglet.window`` import (which ``trimesh.viewer.windowed`` triggers).
pyglet.options["headless"] = True

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import PIL.Image
import pyroki as pk
import trimesh
import trimesh.transformations as tf
import yourdfpy
from matplotlib import animation
from trimesh.viewer.windowed import SceneViewer
from trimesh.visual.color import ColorVisuals

from kinematics_sim.utils.solve_ik import solve_ik

URDF_PATH = Path(__file__).parent / "assets" / "ec63" / "ec63_description.urdf"
VIDEO_PATH = Path(__file__).with_suffix(".mp4")

CUBE_SIZE = 0.04
IMAGE_SIZE = (640, 480)
FPS = 10
NUM_STEPS = 200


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


def _pose_matrix(se3: np.ndarray) -> np.ndarray:
    """Build a 4x4 matrix from a ``[w, x, y, z, tx, ty, tz]`` pose."""
    matrix = np.asarray(cast(np.ndarray, tf.quaternion_matrix(se3[:4])), dtype=np.float64)
    matrix[:3, 3] = se3[4:]
    return matrix


def _se3_matrix(quat_wxyz: np.ndarray, pos: np.ndarray) -> np.ndarray:
    return _pose_matrix(np.concatenate([quat_wxyz, pos]).astype(np.float64))


def _matrix_to_se3(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    quat = np.asarray(cast(np.ndarray, tf.quaternion_from_matrix(matrix)), dtype=np.float64)
    return quat, np.asarray(matrix[:3, 3], dtype=np.float64)


def _flat_face_colors(mesh: trimesh.Trimesh, rgba: tuple[int, int, int, int]) -> np.ndarray:
    """One RGBA color repeated for every face of ``mesh``."""
    return np.tile(np.array(rgba, dtype=np.uint8), (len(mesh.faces), 1))


def _add_robot(scene: trimesh.Scene, urdf: yourdfpy.URDF) -> None:
    """Add the URDF robot's geometry nodes to ``scene`` at their current poses."""
    robot_graph = urdf.scene.graph
    for node in cast(list[str], robot_graph.nodes_geometry):
        transform, geom_name = robot_graph.get(node)
        geometry = cast(trimesh.Trimesh, urdf.scene.geometry[cast(str, geom_name)])
        _ = scene.add_geometry(geometry, node_name=node, geom_name=cast(str, geom_name), transform=transform)


def _build_scene(urdf: yourdfpy.URDF) -> trimesh.Scene:
    """Build a fresh scene with the robot, a ground plane and a block."""
    scene = trimesh.Scene()
    _add_robot(scene, urdf)

    ground = trimesh.creation.box(extents=[1.6, 1.4, 0.005])
    ground.apply_translation([0.25, 0.0, -0.011])
    ground.visual = ColorVisuals(face_colors=_flat_face_colors(ground, (225, 228, 232, 255)))
    _ = scene.add_geometry(ground, node_name="ground")

    block = trimesh.creation.box(extents=[CUBE_SIZE] * 3)
    block.visual = ColorVisuals(face_colors=_flat_face_colors(block, (245, 130, 32, 255)))
    _ = scene.add_geometry(block, node_name="block")

    _ = scene.set_camera(
        angles=[0.5, 0.0, 0.5],
        distance=0.9,
        center=[0.3, 0.0, 0.1],
        resolution=IMAGE_SIZE,
        fov=(55.0, 45.0),
    )
    return scene


def _sync_robot(scene: trimesh.Scene, urdf: yourdfpy.URDF) -> None:
    """Copy the URDF's updated forward-kinematics transforms into ``scene``."""
    robot_graph = urdf.scene.graph
    for node in cast(list[str], robot_graph.nodes_geometry):
        transform, _ = robot_graph.get(node)
        scene.graph[node] = transform


def _draw(viewer: SceneViewer) -> None:
    """Draw one frame and (because ``record=True``) append it to the recording."""
    _ = pyglet.clock.tick()
    viewer.switch_to()
    viewer.dispatch_events()
    viewer.dispatch_event("on_draw")
    viewer.flip()


def _decode_png(data: bytes) -> np.ndarray:
    """Decode a PNG buffer (as stored by the recording) into an RGB array."""
    return np.asarray(PIL.Image.open(io.BytesIO(data)).convert("RGB"), dtype=np.uint8)


def _write_video(frames: list[np.ndarray], path: Path, fps: int) -> None:
    if not frames:
        raise ValueError("No frames to encode")
    height, width = IMAGE_SIZE[1], IMAGE_SIZE[0]

    figure = plt.figure(figsize=(width / 100.0, height / 100.0), dpi=100)
    _ = figure.subplots_adjust(left=0, right=1, top=1, bottom=0, wspace=0, hspace=0)
    axis = figure.add_axes((0.0, 0.0, 1.0, 1.0))
    _ = axis.axis("off")
    image = axis.imshow(frames[0])

    writer = animation.FFMpegWriter(fps=fps)
    with writer.saving(figure, str(path), dpi=100):
        for frame in frames:
            image.set_data(frame)
            writer.grab_frame()
    plt.close(figure)


def main() -> None:
    urdf = load_urdf()
    robot = pk.Robot.from_urdf(urdf)

    num_joints = robot.joints.num_actuated_joints
    scene = _build_scene(urdf)

    # One window/GL context reused for the whole video; ``record=True`` makes
    # every ``flip()`` append that frame's PNG to ``scene.metadata["recording"]``.
    viewer = SceneViewer(scene, start_loop=False, visible=False, resolution=IMAGE_SIZE, record=True)

    seed_position = np.zeros(num_joints, dtype=np.float64)
    joints = seed_position

    target_wxyz = np.array((0.0, 1.0 / np.sqrt(2.0), 1.0 / np.sqrt(2.0), 0.0))

    cube_quat = np.array((1.0, 0.0, 0.0, 0.0))
    cube_pos = np.array((500e-3, 0.0, CUBE_SIZE / 2.0))

    cube_rel: np.ndarray | None = None

    # First draws only warm up the GL context (mirrors trimesh's render_scene);
    # they land in the recording too and are dropped below.
    for _ in range(2):
        _draw(viewer)

    for i in range(NUM_STEPS):
        target_pos = np.array((i * 1e-3 + 400e-3, 0.0, CUBE_SIZE / 2.0))

        joints = solve_ik(robot, "claw_tcp_link", target_wxyz, target_pos, joints)

        # basedpyright cannot narrow np.ndarray (from solve_ik) to a jax Array
        fk = robot.forward_kinematics(joints)  # pyright: ignore[reportArgumentType]
        ee = fk[robot.links.names.index("claw_tcp_link")]
        ee_quat = np.asarray(ee[:4], dtype=np.float64)
        ee_pos = np.asarray(ee[4:], dtype=np.float64)
        t_tcp = _se3_matrix(ee_quat, ee_pos)

        if cube_rel is None and np.linalg.norm(ee_pos - cube_pos) < 1e-3:
            t_cube = _se3_matrix(cube_quat, cube_pos)
            cube_rel = np.linalg.inv(t_tcp) @ t_cube
            print("Cube grabbed")

        if cube_rel is not None:
            cube_quat, cube_pos = _matrix_to_se3(t_tcp @ cube_rel)

        urdf.update_cfg(joints)
        _sync_robot(scene, urdf)
        block_se3 = np.concatenate([cube_quat, cube_pos]).astype(np.float64)
        scene.graph["block"] = _pose_matrix(block_se3)
        _draw(viewer)

    recordings = cast(list[bytes], scene.metadata["recording"])
    viewer.close()

    frames = [_decode_png(png) for png in recordings[2:]]
    _write_video(frames, VIDEO_PATH, FPS)
    print(f"Video written to {VIDEO_PATH}")


if __name__ == "__main__":
    main()
