"""A MuJoCo 'real' arm with physics the custom engine CANNOT represent (unmodelled dynamics).

Used as a harder stand-in for hardware than the same-model-class twin in arm.py:
  * flexible gearboxes: each joint is motor rotor -> torsional spring/damper -> link (series elasticity)
  * cable bundle: position-dependent spring torque on the shoulder
  * off-centre gripper payload at the tip (shifts the last link's COM sideways)
  * hard-constraint Coulomb friction (MuJoCo frictionloss) instead of a smooth tanh
  * implicit-fast integrator
plus the twin's latency, weak motors and encoder noise.

The servo loop runs on the OUTPUT (link-side) encoder, like hobby/SO-101 servos, so gear flex shows up as
lag and resonance rather than an invisible static offset. Interface matches ArmSim / RealArm.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import mujoco
import numpy as np

from .arm import G, PHYS_DT, SUBSTEPS, real_twin_params


@dataclass
class UnmodelledEffects:
    gear_stiffness: np.ndarray = field(default_factory=lambda: np.array([450.0, 300.0, 80.0]))   # Nm/rad
    # v2: realistic gearbox damping. v1 used [1.0, 0.6, 0.12], which left the output-encoder servo in a
    # non-collocated limit cycle (1.8 deg wrist wobble while holding still) - a robot nobody would ship.
    gear_damping: np.ndarray = field(default_factory=lambda: np.array([4.0, 2.5, 0.5]))          # Nm s/rad
    cable_k: float = 1.2              # Nm/rad, shoulder cable bundle
    cable_ref: float = 1.0            # rad, shoulder angle where the cable is relaxed
    payload_mass: float = 0.15        # kg
    payload_offset: tuple = (0.02, -0.025)   # m, from the last link's tip, in the link frame


def build_real_mjcf(eff: UnmodelledEffects) -> str:
    p = real_twin_params()
    L, m = p.L, p.m
    names = ("shoulder", "elbow", "wrist")

    def chain(i):
        if i == 3:
            return ""
        Izz = m[i] * L[i] ** 2 / 12.0
        pos = "0 0 0" if i == 0 else f"{L[i - 1]} 0 0"
        payload = ""
        if i == 2:
            px, py = L[2] + eff.payload_offset[0], eff.payload_offset[1]
            I = 0.4 * eff.payload_mass * 0.02 ** 2
            payload = f"""
          <body name="payload" pos="{px} {py} 0">
            <inertial pos="0 0 0" mass="{eff.payload_mass}" diaginertia="{I} {I} {I}"/>
            <geom type="sphere" size="0.02" contype="0" conaffinity="0" mass="0" rgba="0.9 0.5 0.1 1"/>
          </body>"""
        return f"""
      <body name="rotor{i}" pos="{pos}">
        <joint name="motor_{names[i]}" type="hinge" axis="0 0 1" armature="{p.armature[i]}"
               damping="{p.viscous[i]}" frictionloss="{p.coulomb[i]}"/>
        <inertial pos="0 0 0" mass="1e-4" diaginertia="1e-8 1e-8 1e-8"/>
        <body name="link{i}">
          <joint name="flex_{names[i]}" type="hinge" axis="0 0 1" stiffness="{eff.gear_stiffness[i]}"
                 damping="{eff.gear_damping[i]}" springref="0"/>
          <inertial pos="{L[i] / 2} 0 0" mass="{m[i]}" diaginertia="{max(Izz * 1e-3, 1e-7)} {Izz} {Izz}"/>
          <geom type="capsule" fromto="0 0 0 {L[i]} 0 0" size="0.02" contype="0" conaffinity="0" mass="0"/>{payload}
          {chain(i + 1)}
        </body>
      </body>"""

    acts = "\n".join(f'    <motor name="m_{n}" joint="motor_{n}" gear="1"/>' for n in names)
    return f"""<mujoco model="planar3dof_real">
  <compiler angle="radian" autolimits="true"/>
  <size memory="256K"/>
  <option timestep="{PHYS_DT}" gravity="0 {-G} 0" integrator="implicitfast">
    <flag contact="disable"/>
  </option>
  <worldbody>{chain(0)}
  </worldbody>
  <actuator>
{acts}
  </actuator>
</mujoco>
"""


class MjRealArm:
    """Black-box 'physical' arm in MuJoCo. Callers see only commands in, noisy output-encoder angles out."""

    MAX_LAT = 40
    SETTLE_S = 0.3

    def __init__(self, batch: int, seed: int = 0, effects: UnmodelledEffects | None = None):
        self.p = real_twin_params()
        self.eff = effects or UnmodelledEffects()
        self.B = batch
        self.model = mujoco.MjModel.from_xml_string(build_real_mjcf(self.eff))
        self.data = [mujoco.MjData(self.model) for _ in range(batch)]
        self.rng = np.random.default_rng(seed)
        self.lat = int(self.p.latency_steps)
        self.mdof = np.array([0, 2, 4])     # motor dofs; flex dofs are +1

    # ------------------------------------------------------------------ state
    def _read(self):
        qp = np.stack([d.qpos for d in self.data])
        qv = np.stack([d.qvel for d in self.data])
        return qp[:, 0::2] + qp[:, 1::2], qv[:, 0::2] + qv[:, 1::2]     # output angle = motor + gear deflection

    @property
    def q(self):
        return self._read()[0]

    @property
    def qd(self):
        return self._read()[1]

    def observe(self):
        q, qd = self._read()
        n = self.p.obs_noise
        return q + self.rng.normal(0, n, q.shape), qd + self.rng.normal(0, 10 * n, qd.shape)

    # ------------------------------------------------------------------ physics
    def _servo_and_step(self, target):
        q, qd = self._read()
        tau = np.clip(self.p.kp * (target - q) - self.p.kd * qd, -self.p.tau_max, self.p.tau_max) * self.p.motor_gain
        cable = -self.eff.cable_k * (q[:, 0] - self.eff.cable_ref)       # acts base -> link0: both shoulder dofs
        for b, d in enumerate(self.data):
            d.ctrl[:] = tau[b]
            d.qfrc_applied[0] = cable[b]
            d.qfrc_applied[1] = cable[b]
            mujoco.mj_step(self.model, d)

    def reset(self, q0, qd0=None):
        q0 = np.asarray(q0, dtype=np.float64).reshape(self.B, 3)
        grav = np.zeros((self.B, 3))
        for b, d in enumerate(self.data):
            mujoco.mj_resetData(self.model, d)
            d.qpos[0::2] = q0[b]
            mujoco.mj_forward(self.model, d)
            grav[b] = d.qfrc_bias[self.mdof]            # gravity torque about each joint (zero velocity)
        grav[:, 0] -= -self.eff.cable_k * (q0[:, 0] - self.eff.cable_ref)
        # the servo firmware holds the start pose; let the arm settle as a real robot would before a trial
        hold = q0 + grav / (self.p.kp * self.p.motor_gain)
        for _ in range(int(self.SETTLE_S / PHYS_DT)):
            self._servo_and_step(hold)
        self.hist = np.repeat(hold[None], self.MAX_LAT + 1, axis=0)
        return self.observe()

    def step_control(self, target, record: bool = False):
        trace = []
        for _ in range(SUBSTEPS):
            self.hist = np.roll(self.hist, 1, axis=0)
            self.hist[0] = target
            self._servo_and_step(self.hist[self.lat])
            if record:
                trace.append(self.q)
        obs = self.observe()
        if record:
            tr = np.stack(trace, 1)
            return obs, tr + self.rng.normal(0, self.p.obs_noise, tr.shape)
        return obs
