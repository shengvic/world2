"""SceneProgram → MuJoCo MJCF (deterministic text, so its sha identifies the sim world)."""

from __future__ import annotations

from xml.sax.saxutils import quoteattr

import numpy as np

from world2.common.se3 import quat_from_yaw
from world2.proxy.program import RobotSpec, SceneObject, SceneProgram

DIFFDRIVE_SIZE = (0.5, 0.4, 0.3)  # full extents of the builtin robot chassis
HEAD_RADIUS = 0.06  # m: the builtin robot's head cylinder (no collision)
HEAD_HALF_HEIGHT = 0.05
HEAD_RISE = 0.05  # m: head centre above the chassis top


def _f(x: float) -> str:
    return f"{float(x):.6g}"


def _vec(v: np.ndarray | list[float]) -> str:
    return " ".join(_f(x) for x in v)


def _rgba(color: list[float]) -> str:
    return _vec([*color[:3], 1.0])


def _object_xml(o: SceneObject) -> str:
    size = np.asarray(o.bbox_size()) / 2
    geom = f'type="box" size="{_vec(size)}" rgba="{_rgba(o.color)}" friction="{_vec(o.friction)}"'
    pos, quat = _vec(o.pose.pos), _vec(o.pose.quat)
    if o.mobility == "static":
        return f'    <geom name="obj_{o.id}" {geom} pos="{pos}" quat="{quat}"/>\n'
    lines = [f'    <body name="obj_{o.id}" pos="{pos}" quat="{quat}">']
    if o.mobility == "dynamic":
        lines.append(f'      <freejoint name="obj_{o.id}_joint"/>')
    else:
        assert o.joint is not None
        rng = o.joint.range
        lines.append(
            f'      <joint name="obj_{o.id}_joint" type="{o.joint.type}" axis="{_vec(o.joint.axis)}" '
            f'range="{_f(rng[0])} {_f(rng[1])}" limited="true" damping="{_f(o.joint.damping)}"/>'
        )
    lines.append(f'      <geom name="obj_{o.id}_geom" {geom} mass="{_f(o.mass)}"/>')
    lines.append("    </body>")
    return "\n".join(lines) + "\n"


def robot_xml(robot: RobotSpec) -> str:
    """Builtin differential-drive base as a mocap body (kinematic, pushes objects through contact)."""
    if not robot.model.startswith("builtin:"):
        raise ValueError(f"robot model {robot.model!r} is attached with sim.robots, not compiled inline")
    sx, sy, sz = DIFFDRIVE_SIZE
    lines = [
        f'    <body name="robot" mocap="true" pos="{_vec(robot.pose.pos)}" quat="{_vec(robot.pose.quat)}">',
        f'      <geom name="robot_base" type="box" size="{_f(sx / 2)} {_f(sy / 2)} {_f(sz / 2)}" '
        f'pos="0 0 {_f(sz / 2)}" '
        'rgba="0.2 0.2 0.25 1" friction="1 0.005 0.0001"/>',
        f'      <geom name="robot_head" type="cylinder" size="{_f(HEAD_RADIUS)} {_f(HEAD_HALF_HEIGHT)}" '
        f'pos="0.15 0 {_f(sz + HEAD_RISE)}" '
        'rgba="0.9 0.3 0.2 1" contype="0" conaffinity="0"/>',
        f'      <site name="robot_cam" pos="0.2 0 {_f(robot.camera_height)}" quat="1 0 0 0" size="0.01"/>',
        "    </body>",
    ]
    return "\n".join(lines) + "\n"


def builtin_body_top(robot: RobotSpec | None) -> float | None:
    """Height (m) of the top of the builtin robot's body (chassis plus head), from the constants
    ``robot_xml`` uses; ``None`` for any other robot model (its geometry is not known here)."""
    if robot is None or robot.model != "builtin:diffdrive":
        return None
    return DIFFDRIVE_SIZE[2] + HEAD_RISE + HEAD_HALF_HEIGHT


def compile_mjcf(
    program: SceneProgram,
    robot: RobotSpec | None = None,
    timestep: float = 0.002,
    offscreen: tuple[int, int] = (640, 480),
) -> str:
    parts: list[str] = ['<mujoco model="world2">\n']
    parts.append('  <compiler angle="radian" autolimits="true"/>\n')
    parts.append(f'  <option timestep="{_f(timestep)}" gravity="0 0 -9.81" integrator="implicitfast"/>\n')
    parts.append(f'  <visual><global offwidth="{offscreen[0]}" offheight="{offscreen[1]}"/></visual>\n')
    parts.append('  <default>\n    <geom condim="3" solref="0.01 1" solimp="0.95 0.99 0.001"/>\n  </default>\n')
    parts.append("  <worldbody>\n")
    parts.append('    <light name="sun" directional="true" pos="0 0 4" dir="0 0 -1" diffuse="0.8 0.8 0.8"/>\n')
    floor = '<geom name="floor" type="plane" size="0 0 1" pos="0 0 0" rgba="0.5 0.5 0.5 1" friction="1 0.005 0.0001"/>'
    parts.append(f"    {floor}\n")
    for i, w in enumerate(program.room.walls):
        p0, p1 = np.asarray(w.p0), np.asarray(w.p1)
        d = p1 - p0
        length = float(np.linalg.norm(d))
        yaw = float(np.arctan2(d[1], d[0]))
        centre = [(p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2, w.height / 2]
        size = f"{_f(length / 2)} {_f(w.thickness / 2)} {_f(w.height / 2)}"
        parts.append(
            f'    <geom name="wall_{i}" type="box" size="{size}" pos="{_vec(centre)}" '
            f'quat="{_vec(quat_from_yaw(yaw))}" '
            'rgba="0.75 0.75 0.78 1"/>\n'
        )
    for o in program.objects:
        parts.append(_object_xml(o))
    if robot is not None and robot.model.startswith("builtin:"):
        parts.append(robot_xml(robot))
    parts.append("  </worldbody>\n")
    parts.append(f"  <!-- program:{quoteattr(program.name)} objects:{len(program.objects)} -->\n")
    parts.append("</mujoco>\n")
    return "".join(parts)
