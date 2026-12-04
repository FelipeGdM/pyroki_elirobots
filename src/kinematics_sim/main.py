import matplotlib.pyplot as plt
import numpy as np
import pyroki as pk

from kinematics_sim.robot_viewer import load_urdf
from kinematics_sim.utils.solve_ik import solve_ik_reg, solve_ik_two_steps

target_position_list = [np.array((i * 1e-3 + 200e-3, 0.0, 200e-3)) for i in range(400)]

target_wxyz = np.array((0, 1, 0, 0))

upward_position = np.zeros((8,))
upward_position[1] = -np.pi / 2


urdf = load_urdf()
robot = pk.Robot.from_urdf(urdf)

joints_two_steps = np.array(
    [
        solve_ik_two_steps(
            robot,
            "claw_tcp_link",
            target_wxyz,
            target_position,
            upward_position,
            10.0,
        )
        for target_position in target_position_list
    ]
)

joints_reg = np.array(
    [
        solve_ik_reg(
            robot,
            "claw_tcp_link",
            target_wxyz,
            target_position,
            upward_position,
            1.0,
        )
        for target_position in target_position_list
    ]
)

_ = plt.subplot(211)
_ = plt.plot(joints_two_steps, label=["J1", "J2", "J3", "J4", "J5", "J6", "J7", "J8"])
_ = plt.title("Two step procedure")
_ = plt.legend()

_ = plt.subplot(212)
_ = plt.plot(joints_reg, label=["J1", "J2", "J3", "J4", "J5", "J6", "J7", "J8"])
_ = plt.title("Regularization")
_ = plt.legend()

plt.tight_layout()
plt.show()
