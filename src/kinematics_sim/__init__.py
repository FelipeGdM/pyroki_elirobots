import pyglet

# Render offscreen without a display server; must be set before any
# ``pyglet.window`` import (which ``trimesh.viewer.windowed`` triggers).
pyglet.options["headless"] = True


def main() -> None:
    print("Hello from kinematics-sim!")
