import io
from pathlib import Path
from typing import cast

import matplotlib.pyplot as plt
import numpy as np
import PIL.Image
import pyglet
import trimesh
import yourdfpy
from matplotlib import animation
from trimesh.viewer.windowed import SceneViewer
from trimesh.visual.color import ColorVisuals

# from kinematics_sim.utils.types import (
#     # BlocksStateType,
#     # GrabbedBlocksRecordType,
#     RGBImage,
#     # RobotsStateType,
#     WorldState,
# )
from kinematics_sim.utils.utils import block_name_from_id


def _flat_face_colors(mesh: trimesh.Trimesh, rgba: tuple[int, int, int, int]) -> np.ndarray:
    """One RGBA color repeated for every face of ``mesh``."""
    return np.tile(np.array(rgba, dtype=np.uint8), (len(mesh.faces), 1))


def _add_robot(scene: trimesh.Scene, urdf: yourdfpy.URDF, base_transform: np.ndarray) -> None:
    """Add the URDF robot's geometry nodes to ``scene`` placed at ``base_transform``."""
    robot_graph = urdf.scene.graph
    for node in cast(list[str], robot_graph.nodes_geometry):
        transform, geom_name = robot_graph.get(node)
        geometry = cast(trimesh.Trimesh, urdf.scene.geometry[cast(str, geom_name)])
        _ = scene.add_geometry(
            geometry,
            node_name=node,
            geom_name=cast(str, geom_name),
            transform=base_transform @ transform,
        )


def sync_robot(scene: trimesh.Scene, urdf: yourdfpy.URDF, base_transform: np.ndarray) -> None:
    """Copy the URDF's updated forward-kinematics transforms into ``scene``."""
    robot_graph = urdf.scene.graph
    for node in cast(list[str], robot_graph.nodes_geometry):
        transform, _ = robot_graph.get(node)
        scene.graph[node] = base_transform @ transform


def build_scene(
    urdf: yourdfpy.URDF,
    base_transform: np.ndarray,
    cube_count: int,
    cube_size: float,
    image_size: tuple[int, int],
) -> trimesh.Scene:
    """Build a fresh scene with the robot, a ground plane and a block."""
    scene = trimesh.Scene()
    _add_robot(scene, urdf, base_transform)

    ground = trimesh.creation.box(extents=[1.6, 1.4, 0.005])
    ground.apply_translation([0.25, 0.0, -0.011])
    ground.visual = ColorVisuals(face_colors=_flat_face_colors(ground, (225, 228, 232, 255)))
    _ = scene.add_geometry(ground, node_name="ground")

    for id in range(cube_count):
        block = trimesh.creation.box(extents=[cube_size] * 3)
        block.visual = ColorVisuals(face_colors=_flat_face_colors(block, (245, 130, 32, 255)))
        _ = scene.add_geometry(block, node_name=block_name_from_id(id))

    _ = scene.set_camera(
        angles=[0.5, 0.0, 0.5],
        distance=0.9,
        center=[0.3, 0.0, 0.1],
        resolution=image_size,
        fov=(55.0, 45.0),
    )
    return scene


def draw(viewer: SceneViewer) -> None:
    """Draw one frame and (because ``record=True``) append it to the recording."""
    _ = pyglet.clock.tick()
    viewer.switch_to()
    viewer.dispatch_events()
    viewer.dispatch_event("on_draw")
    viewer.flip()


def decode_png(data: bytes) -> np.ndarray:
    """Decode a PNG buffer (as stored by the recording) into an RGB array."""
    return np.asarray(PIL.Image.open(io.BytesIO(data)).convert("RGB"), dtype=np.uint8)


def write_video(frames: list[np.ndarray], image_size: tuple[int, int], path: Path, fps: int) -> None:
    if not frames:
        raise ValueError("No frames to encode")
    height, width = image_size[1], image_size[0]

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


def write_image(frame: np.ndarray, path: Path) -> None:
    """Write a single RGB frame to ``path`` (format chosen by the file suffix)."""
    PIL.Image.fromarray(frame).save(path)
