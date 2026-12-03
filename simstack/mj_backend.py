"""MuJoCo backend for the same 3-DOF arm, generated from ArmParams (single source of truth).

The MJCF keeps the engine's coordinates: motion in the x-y plane, gravity along -y, hinge axes along z.
MjArmSim exposes the same interface as ArmSim (reset / step_control / observe), so task, sysid and eval
code runs on either backend unchanged.
"""
from __future__ import annotations

import mujoco
import numpy as np

from .arm import CTRL_DT, PHYS_DT, SUBSTEPS, ArmParams, G, motor_gain_b


def build_mjcf(p: ArmParams, coulomb: bool = True) -> str:
    L, m = p.L, np.asarray(p.m)
    joints = ("shoulder", "elbow", "wrist")

    def body(i):
        if i == 3:
            return ""
        Izz = m[i] * L[i] ** 2 / 12.0
        tiny = max(Izz * 1e-3, 1e-7)        # out-of-plane inertia: irrelevant for planar motion, must be > 0
        pos = "0 0 0" if i == 0 else f"{L[i - 1]} 0 0"
        fl = float(np.asarray(p.coulomb)[i]) if coulomb else 0.0
        return f"""
      <body name="link{i}" pos="{pos}">
        <joint name="{joints[i]}" type="hinge" axis="0 0 1" armature="{np.asarray(p.armature)[i]}"
               damping="{np.asarray(p.viscous)[i]}" frictionloss="{fl}"/>
        <inertial pos="{L[i] / 2} 0 0" mass="{m[i]}" diaginertia="{tiny} {Izz} {Izz}"/>
        <geom type="capsule" fromto="0 0 0 {L[i]} 0 0" size="0.02" contype="0" conaffinity="0" mass="0"/>
        {body(i + 1)}
      </body>"""

    acts = "\n".join(
        f'    <position name="servo_{j}" joint="{j}" kp="{p.kp[i]}" kv="{p.kd[i]}" '
        f'forcelimited="true" forcerange="{-p.tau_max[i]} {p.tau_max[i]}"/>'
        for i, j in enumerate(joints))
    return f"""<mujoco model="planar3dof">
  <compiler angle="radian" autolimits="true"/>
  <size memory="256K"/>
  <option timestep="{PHYS_DT}" gravity="0 {-G} 0" integrator="Euler">
    <flag contact="disable"/>
  </option>
  <worldbody>{body(0)}
  </worldbody>
  <actuator>
{acts}
  </actuator>
</mujoco>
"""


class MjArmSim:
    """Batch of independent MuJoCo arms with the ArmSim interface (latency, motor gain, encoder noise)."""

    MAX_LAT = 40

    def __init__(self, params: ArmParams, batch: int, seed: int = 0, coulomb: bool = True):
        if np.ndim(params.m) > 1:
            raise ValueError("MjArmSim takes one shared parameter set")
        self.p, self.B = params, batch
        self.model = mujoco.MjModel.from_xml_string(build_mjcf(params, coulomb))
        self.data = [mujoco.MjData(self.model) for _ in range(batch)]
        self.rng = np.random.default_rng(seed)
        self.lat = np.broadcast_to(np.asarray(params.latency_steps, dtype=int), (batch,)).copy()
        # motor-gain error = weaker servos: scale both gains and the torque limit
        g = float(np.asarray(motor_gain_b(params)).ravel()[0])
        self.model.actuator_gainprm[:, 0] *= g
        self.model.actuator_biasprm[:, 1:3] *= g
        self.model.actuator_forcerange *= g

    @property
    def q(self):
        return np.stack([d.qpos.copy() for d in self.data])

    @property
    def qd(self):
        return np.stack([d.qvel.copy() for d in self.data])

    def reset(self, q0, qd0=None):
        q0 = np.asarray(q0, dtype=np.float64).reshape(self.B, 3)
        for b, d in enumerate(self.data):
            mujoco.mj_resetData(self.model, d)
            d.qpos[:] = q0[b]
            if qd0 is not None:
                d.qvel[:] = qd0[b]
            mujoco.mj_forward(self.model, d)
        # before any command, servos hold the start pose with gravity compensation (as ArmSim does)
        hold = q0 + self.gravity() / (self.model.actuator_gainprm[:, 0][None])
        self.hist = np.repeat(hold[None], self.MAX_LAT + 1, axis=0)
        return self.observe()

    def gravity(self):
        """Gravity torque per arm, read from MuJoCo with zero velocity."""
        out = []
        for d in self.data:
            v = d.qvel.copy(); d.qvel[:] = 0
            mujoco.mj_forward(self.model, d)
            out.append(d.qfrc_bias.copy())
            d.qvel[:] = v
            mujoco.mj_forward(self.model, d)
        return np.stack(out)

    def observe(self):
        q, qd = self.q, self.qd
        n = self.p.obs_noise
        if n > 0:
            q = q + self.rng.normal(0, n, q.shape)
            qd = qd + self.rng.normal(0, 10 * n, qd.shape)
        return q, qd

    def step_control(self, target, record: bool = False):
        trace = []
        for _ in range(SUBSTEPS):
            self.hist = np.roll(self.hist, 1, axis=0)
            self.hist[0] = target
            applied = self.hist[self.lat, np.arange(self.B)]
            for b, d in enumerate(self.data):
                d.ctrl[:] = applied[b]
                mujoco.mj_step(self.model, d)
            if record:
                trace.append(self.q)
        obs = self.observe()
        return (obs, np.stack(trace, 1)) if record else obs


def mj_mass_and_bias(p: ArmParams, q, qd):
    """MuJoCo's M(q) (without armature) and bias forces C(q,qd)qd + g(q), for checking our engine."""
    model = mujoco.MjModel.from_xml_string(build_mjcf(p, coulomb=False))
    model.dof_armature[:] = 0.0
    model.dof_damping[:] = 0.0
    d = mujoco.MjData(model)
    Ms, bs = [], []
    for qi, qdi in zip(q, qd):
        d.qpos[:], d.qvel[:] = qi, qdi
        mujoco.mj_forward(model, d)
        M = np.zeros((3, 3))
        mujoco.mj_fullM(model, d, M)          # MuJoCo >= 3.x signature (m, d, dst)
        Ms.append(M); bs.append(d.qfrc_bias.copy())
    return np.stack(Ms), np.stack(bs)
