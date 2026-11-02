"""MuJoCo world built from a SceneProgram: poses, settling, pushes, determinism hashes."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import mujoco
import numpy as np

from world2.common.se3 import quat_from_yaw, yaw_from_quat
from world2.proxy.compile_mjcf import compile_mjcf
from world2.proxy.program import RobotSpec, SceneProgram


@dataclass
class SettleReport:
    seconds: float
    max_penetration: float
    max_speed: float
    moved: dict[int, float]  # object id → displacement during settling


class World:
    def __init__(self, program: SceneProgram, xml: str, robot: RobotSpec | None) -> None:
        self.program = program
        self.xml = xml
        self.robot_spec = robot
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.data = mujoco.MjData(self.model)
        self.obj_body: dict[int, int] = {}
        self.obj_qposadr: dict[int, int] = {}
        self.obj_dofadr: dict[int, int] = {}
        for o in program.objects:
            if o.mobility == "static":
                continue
            bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, f"obj_{o.id}")
            jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"obj_{o.id}_joint")
            self.obj_body[o.id] = bid
            self.obj_qposadr[o.id] = int(self.model.jnt_qposadr[jid])
            self.obj_dofadr[o.id] = int(self.model.jnt_dofadr[jid])
        self.robot_body = -1
        self.robot_mocap = -1
        if robot is not None and robot.model.startswith("builtin:"):
            self.robot_body = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "robot")
            self.robot_mocap = int(self.model.body_mocapid[self.robot_body])
        mujoco.mj_forward(self.model, self.data)

    @classmethod
    def from_program(cls, program: SceneProgram, robot: RobotSpec | None = None, timestep: float = 0.002) -> World:
        if robot is None and program.robots:
            robot = program.robots[0]
        return cls(program, compile_mjcf(program, robot, timestep), robot)

    # ---- time ------------------------------------------------------------------------------
    @property
    def dt(self) -> float:
        return float(self.model.opt.timestep)

    @property
    def time(self) -> float:
        return float(self.data.time)

    def step(self, n: int = 1) -> None:
        for _ in range(n):
            mujoco.mj_step(self.model, self.data)

    def advance(self, seconds: float) -> None:
        self.step(max(1, int(round(seconds / self.dt))))

    # ---- objects ---------------------------------------------------------------------------
    def object_pose(self, object_id: int) -> tuple[np.ndarray, np.ndarray]:
        o = self.program.object_by_id(object_id)
        if object_id not in self.obj_body:
            return np.asarray(o.pose.pos), np.asarray(o.pose.quat)
        bid = self.obj_body[object_id]
        return self.data.xpos[bid].copy(), self.data.xquat[bid].copy()

    def set_object_pose(self, object_id: int, pos: np.ndarray, quat: np.ndarray) -> None:
        adr = self.obj_qposadr[object_id]
        o = self.program.object_by_id(object_id)
        if o.mobility == "dynamic":
            self.data.qpos[adr : adr + 3] = pos
            self.data.qpos[adr + 3 : adr + 7] = quat
            d = self.obj_dofadr[object_id]
            self.data.qvel[d : d + 6] = 0.0
        mujoco.mj_forward(self.model, self.data)

    def set_object_velocity(self, object_id: int, linear: np.ndarray, angular: np.ndarray | None = None) -> None:
        d = self.obj_dofadr[object_id]
        o = self.program.object_by_id(object_id)
        if o.mobility == "dynamic":
            self.data.qvel[d : d + 3] = linear
            self.data.qvel[d + 3 : d + 6] = 0.0 if angular is None else angular
        elif o.mobility == "articulated":
            self.data.qvel[d] = float(np.asarray(linear).reshape(-1)[0])

    def set_joint(self, object_id: int, value: float) -> None:
        o = self.program.object_by_id(object_id)
        if o.mobility != "articulated":
            raise ValueError("set_joint needs an articulated object")
        self.data.qpos[self.obj_qposadr[object_id]] = value
        mujoco.mj_forward(self.model, self.data)

    def push(self, object_id: int, impulse: np.ndarray) -> None:
        """Instant change of momentum (N·s) applied at the centre of mass."""
        mass = float(self.model.body_mass[self.obj_body[object_id]])
        d = self.obj_dofadr[object_id]
        self.data.qvel[d : d + 3] += np.asarray(impulse, dtype=np.float64) / max(mass, 1e-6)

    def all_object_poses(self) -> np.ndarray:
        out = np.zeros((len(self.program.objects), 7))
        for i, o in enumerate(self.program.objects):
            pos, quat = self.object_pose(o.id)
            out[i, :3] = pos
            out[i, 3:] = quat
        return out

    # ---- robot -----------------------------------------------------------------------------
    def robot_pose(self) -> tuple[np.ndarray, float]:
        if self.robot_mocap < 0:
            raise RuntimeError("no builtin robot in this world")
        pos = self.data.mocap_pos[self.robot_mocap].copy()
        yaw = yaw_from_quat(self.data.mocap_quat[self.robot_mocap])
        return pos, yaw

    def set_robot_pose(self, pos: np.ndarray, yaw: float) -> None:
        self.data.mocap_pos[self.robot_mocap] = pos
        self.data.mocap_quat[self.robot_mocap] = quat_from_yaw(yaw)

    def robot_pose7(self) -> np.ndarray:
        if self.robot_mocap < 0:
            return np.array([0, 0, 0, 1, 0, 0, 0.0])
        pos, yaw = self.robot_pose()
        return np.concatenate([pos, quat_from_yaw(yaw)])

    # ---- diagnostics -----------------------------------------------------------------------
    def max_penetration(self) -> float:
        worst = 0.0
        for i in range(self.data.ncon):
            dist = float(self.data.contact[i].dist)
            if dist < 0:
                worst = max(worst, -dist)
        return worst

    def max_speed(self) -> float:
        best = 0.0
        for oid, d in self.obj_dofadr.items():
            o = self.program.object_by_id(oid)
            v = self.data.qvel[d : d + 3] if o.mobility == "dynamic" else self.data.qvel[d : d + 1]
            best = max(best, float(np.linalg.norm(v)))
        return best

    def settle(self, seconds: float = 2.0) -> SettleReport:
        before = {oid: self.object_pose(oid)[0] for oid in self.obj_body}
        self.advance(seconds)
        moved = {oid: float(np.linalg.norm(self.object_pose(oid)[0] - before[oid])) for oid in self.obj_body}
        return SettleReport(seconds, self.max_penetration(), self.max_speed(), moved)

    def state_hash(self, decimals: int = 6) -> str:
        q = np.round(self.data.qpos, decimals).tobytes() + np.round(self.data.qvel, decimals).tobytes()
        return hashlib.sha256(q).hexdigest()

    def reset(self) -> None:
        mujoco.mj_resetData(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)
