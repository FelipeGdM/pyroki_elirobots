"""
Solves the basic IK problem.

Taken from pyroki_snippets
"""

from typing import Any

import jax
import jax.numpy as jnp
import jax_dataclasses as jdc
import jaxlie
import jaxls
import numpy as onp
import pyroki as pk
from numpy import dtype, ndarray

AnyShape = tuple[Any, ...]


def solve_ik(
    robot: pk.Robot,
    target_link_name: str,
    target_wxyz: onp.ndarray,
    target_position: onp.ndarray,
    initial_cfg: onp.ndarray | None = None,
) -> onp.ndarray:
    """
    Solves the basic IK problem for a robot.

    Args:
        robot: PyRoKi Robot.
        target_link_name: String name of the link to be controlled.
        target_wxyz: onp.ndarray. Target orientation.
        target_position: onp.ndarray. Target position.
        initial_cfg: onp.ndarray | None. Initial joint configuration used as
            the solver's starting point. This selects the IK solution closest
            to it among local minima. Defaults to zeros.

    Returns:
        cfg: onp.ndarray. Shape: (robot.joint.actuated_count,).
    """
    assert target_position.shape == (3,) and target_wxyz.shape == (4,)
    if initial_cfg is not None:
        assert initial_cfg.shape == (robot.joints.num_actuated_joints,)
    target_link_index = robot.links.names.index(target_link_name)
    cfg = _solve_ik_jax(
        robot,
        jnp.array(target_link_index),
        jnp.array(target_wxyz),
        jnp.array(target_position),
        None if initial_cfg is None else jnp.array(initial_cfg),
    )
    assert cfg.shape == (robot.joints.num_actuated_joints,)
    return onp.array(cfg)


@jdc.jit
def _solve_ik_jax(
    robot: pk.Robot,
    target_link_index: jax.Array,
    target_wxyz: jax.Array,
    target_position: jax.Array,
    initial_cfg: jax.Array | None = None,
) -> jax.Array:
    joint_var = robot.joint_var_cls(0)
    variables = [joint_var]
    costs = [
        pk.costs.pose_cost_analytic_jac(
            robot,
            joint_var,
            jaxlie.SE3.from_rotation_and_translation(
                jaxlie.SO3(target_wxyz), target_position
            ),
            target_link_index,
            pos_weight=50.0,
            ori_weight=10.0,
        ),
        pk.costs.limit_constraint(
            robot,
            joint_var,
        ),
    ]
    initial_vals = (
        jaxls.VarValues.make([joint_var.with_value(initial_cfg)])
        if initial_cfg is not None
        else None
    )
    sol = (
        jaxls.LeastSquaresProblem(costs=costs, variables=variables)
        .analyze()
        .solve(
            initial_vals=initial_vals,
            verbose=False,
            linear_solver="dense_cholesky",
            trust_region=jaxls.TrustRegionConfig(lambda_initial=1.0),
        )
    )
    return sol[joint_var]


def solve_ik_reg(
    robot: pk.Robot,
    target_link_name: str,
    target_wxyz: onp.ndarray,
    target_position: onp.ndarray,
    rest_cfg: onp.ndarray,
    reg_weight: float = 1.0,
) -> onp.ndarray:
    """
    Solves IK with a joint-space regularization cost biasing the solution
    toward a reference configuration.

    Adds `pk.costs.rest_cost` to the standard pose and limit costs, so the
    converged solution is pulled toward `rest_cfg`. Also seeds the solver at
    `rest_cfg`.

    Args:
        robot: PyRoKi Robot.
        target_link_name: String name of the link to be controlled.
        target_wxyz: onp.ndarray. Target orientation.
        target_position: onp.ndarray. Target position.
        rest_cfg: onp.ndarray. Reference joint configuration to bias toward.
        reg_weight: float. Strength of the regularization cost.

    Returns:
        cfg: onp.ndarray. Shape: (robot.joints.num_actuated_joints,).
    """
    assert target_position.shape == (3,) and target_wxyz.shape == (4,)
    assert rest_cfg.shape == (robot.joints.num_actuated_joints,)
    target_link_index = robot.links.names.index(target_link_name)
    cfg = _solve_ik_reg(
        robot,
        jnp.array(target_link_index),
        jnp.array(target_wxyz),
        jnp.array(target_position),
        jnp.array(rest_cfg),
        reg_weight,
    )
    assert cfg.shape == (robot.joints.num_actuated_joints,)
    return onp.array(cfg)


@jdc.jit
def _solve_ik_reg(
    robot: pk.Robot,
    target_link_index: jax.Array,
    target_wxyz: jax.Array,
    target_position: jax.Array,
    rest_cfg: jax.Array,
    reg_weight: float = 1.0,
) -> jax.Array:
    joint_var = robot.joint_var_cls(0)
    variables = [joint_var]
    costs = [
        pk.costs.pose_cost_analytic_jac(
            robot,
            joint_var,
            jaxlie.SE3.from_rotation_and_translation(
                jaxlie.SO3(target_wxyz), target_position
            ),
            target_link_index,
            pos_weight=50.0,
            ori_weight=10.0,
        ),
        pk.costs.rest_cost(
            joint_var,
            rest_pose=rest_cfg,
            weight=reg_weight,
        ),
        pk.costs.limit_constraint(
            robot,
            joint_var,
        ),
    ]
    sol = (
        jaxls.LeastSquaresProblem(costs=costs, variables=variables)
        .analyze()
        .solve(
            initial_vals=jaxls.VarValues.make([joint_var.with_value(rest_cfg)]),
            verbose=False,
            linear_solver="dense_cholesky",
            trust_region=jaxls.TrustRegionConfig(lambda_initial=1.0),
        )
    )
    return sol[joint_var]


def solve_ik_two_steps(
    robot: pk.Robot,
    target_link_name: str,
    target_wxyz: onp.ndarray,
    target_position: onp.ndarray,
    rest_cfg: onp.ndarray,
    reg_weight: float = 1.0,
) -> ndarray[AnyShape, dtype[Any]]:

    reg_joints = solve_ik_reg(
        robot,
        target_link_name,
        target_wxyz,
        target_position,
        rest_cfg,
        reg_weight,
    )

    return solve_ik(
        robot,
        target_link_name,
        target_wxyz,
        target_position,
        reg_joints,
    )
