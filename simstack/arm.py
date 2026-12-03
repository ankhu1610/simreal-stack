"""Batched rigid-body simulator for a 3-DOF planar arm in the vertical plane.

Physics backend for the stack. It exposes the same small interface a MuJoCo backend would
(reset / step_control / observe), so it can be swapped later.

Every physical parameter may be a scalar, a (3,) array (shared) or a (B, 3) array
(one value per batch element). Per-element parameters let system identification
simulate many parameter candidates in one batched rollout.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

G = 9.81
N_JOINTS = 3
PHYS_DT = 0.002          # 500 Hz physics
CTRL_DT = 0.02           # 50 Hz control
SUBSTEPS = int(round(CTRL_DT / PHYS_DT))


def _a(x):
    return np.array(x, dtype=np.float64)


@dataclass
class ArmParams:
    L: np.ndarray = field(default_factory=lambda: _a([0.30, 0.25, 0.15]))        # link lengths [m]
    m: np.ndarray = field(default_factory=lambda: _a([1.2, 0.8, 0.4]))           # link masses [kg]
    armature: np.ndarray = field(default_factory=lambda: _a([0.02, 0.015, 0.008]))  # reflected rotor inertia
    viscous: np.ndarray = field(default_factory=lambda: _a([0.10, 0.08, 0.02]))  # [Nm s/rad]
    coulomb: np.ndarray = field(default_factory=lambda: _a([0.20, 0.15, 0.05]))  # [Nm]
    kp: np.ndarray = field(default_factory=lambda: _a([150.0, 100.0, 30.0]))     # servo P gain
    kd: np.ndarray = field(default_factory=lambda: _a([6.0, 4.0, 1.0]))          # servo D gain
    tau_max: np.ndarray = field(default_factory=lambda: _a([15.0, 10.0, 4.0]))   # torque limit [Nm]
    motor_gain: np.ndarray | float = 1.0      # torque-constant error multiplier
    latency_steps: np.ndarray | int = 0       # actuation latency in physics steps
    obs_noise: float = 0.0                    # encoder noise std [rad]
    # ---- optional structure (off by default). Each may be shared or per batch element (for sysid batches).
    payload_mass: np.ndarray | float = 0.0    # point mass at the tip [kg]                     scalar or (B,)
    payload_offset: np.ndarray = field(default_factory=lambda: _a([0.0, 0.0]))  # from tip, link frame (2,) or (B,2)
    cable_k: np.ndarray | float = 0.0         # shoulder cable spring [Nm/rad]                   scalar or (B,)
    cable_ref: np.ndarray | float = 0.0       # shoulder angle where the cable is relaxed [rad]  scalar or (B,)
    gear_k: np.ndarray | None = None          # gearbox stiffness [Nm/rad]; None = rigid gears   (3,) or (B,3)
    gear_c: np.ndarray | None = None          # gearbox damping [Nm s/rad]                       (3,) or (B,3)

    def copy(self, **kw) -> "ArmParams":
        return replace(self, **kw)


def nominal_params() -> ArmParams:
    """The robot as described on the datasheet."""
    return ArmParams()


def real_twin_params() -> ArmParams:
    """HIDDEN ground truth of the 'physical' arm. Only RealArm may read this.

    Differences vs. datasheet: cables + gripper payload (mass), worn gearboxes (friction),
    heavier rotors, weaker motors, 20 ms bus latency, encoder noise.
    """
    p = nominal_params()
    return p.copy(
        m=p.m * _a([1.15, 1.12, 1.30]),
        coulomb=_a([0.55, 0.40, 0.14]),
        viscous=_a([0.30, 0.22, 0.05]),
        armature=p.armature * 1.5,
        motor_gain=0.85,
        latency_steps=10,
        obs_noise=0.002,
    )


# ----------------------------------------------------------------------------- kinematics
def fk(q: np.ndarray, L=None) -> np.ndarray:
    """End-effector pose (x, y, phi) for joint angles q (..., 3)."""
    L = nominal_params().L if L is None else L
    th = np.cumsum(q, axis=-1)
    x = (L * np.cos(th)).sum(-1)
    y = (L * np.sin(th)).sum(-1)
    return np.stack([x, y, th[..., 2]], axis=-1)


def ik(pose: np.ndarray, L=None, elbow: float = -1.0) -> np.ndarray:
    """Analytic IK for goal poses (..., 3) -> q (..., 3). Raises if unreachable."""
    L = nominal_params().L if L is None else L
    x, y, phi = pose[..., 0], pose[..., 1], pose[..., 2]
    wx, wy = x - L[2] * np.cos(phi), y - L[2] * np.sin(phi)
    c2 = (wx**2 + wy**2 - L[0] ** 2 - L[1] ** 2) / (2 * L[0] * L[1])
    if np.any(np.abs(c2) > 1):
        raise ValueError("pose unreachable")
    q2 = elbow * np.arccos(c2)
    q1 = np.arctan2(wy, wx) - np.arctan2(L[1] * np.sin(q2), L[0] + L[1] * np.cos(q2))
    q3 = phi - q1 - q2
    return np.stack([q1, q2, q3], axis=-1)


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


# ----------------------------------------------------------------------------- dynamics
def _col(p, i):
    """Column i of a parameter that is (3,) or (B,3)."""
    return p[..., i]


def mass_and_gravity(q: np.ndarray, p: ArmParams):
    """M(q) (B,3,3) without armature and gravity torque g(q) (B,3)."""
    B = q.shape[0]
    th = np.cumsum(q, axis=-1)
    s, c = np.sin(th), np.cos(th)
    L, m = p.L, p.m
    M = np.zeros((B, 3, 3))
    g = np.zeros((B, 3))
    for i in range(3):
        lc = 0.5 * L[i]
        mi = _col(m, i)
        Ii = mi * L[i] ** 2 / 12.0
        Jx = np.zeros((B, 3))
        Jy = np.zeros((B, 3))
        for k in range(i + 1):
            jx = -lc * s[:, i]
            jy = lc * c[:, i]
            for j in range(k, i):
                jx = jx - L[j] * s[:, j]
                jy = jy + L[j] * c[:, j]
            Jx[:, k], Jy[:, k] = jx, jy
        Jw = np.zeros(3)
        Jw[: i + 1] = 1.0
        mi_b = np.broadcast_to(mi, (B,))[:, None, None]
        Ii_b = np.broadcast_to(Ii, (B,))[:, None, None]
        M += mi_b * (Jx[:, :, None] * Jx[:, None, :] + Jy[:, :, None] * Jy[:, None, :])
        M += Ii_b * np.outer(Jw, Jw)[None]
        g += np.broadcast_to(mi, (B,))[:, None] * G * Jy
    mp = np.asarray(p.payload_mass, dtype=np.float64)
    if np.any(mp != 0):                      # off-centre tip payload (point mass)
        off = np.broadcast_to(np.asarray(p.payload_offset, dtype=np.float64), (B, 2))
        rx = c[:, 2] * off[:, 0] - s[:, 2] * off[:, 1]
        ry = s[:, 2] * off[:, 0] + c[:, 2] * off[:, 1]
        Jpx, Jpy = np.zeros((B, 3)), np.zeros((B, 3))
        for k in range(3):
            Jpx[:, k] = -ry - sum(L[j] * s[:, j] for j in range(k, 3))
            Jpy[:, k] = rx + sum(L[j] * c[:, j] for j in range(k, 3))
        mp_b = np.broadcast_to(mp, (B,))
        M += mp_b[:, None, None] * (Jpx[:, :, None] * Jpx[:, None, :] + Jpy[:, :, None] * Jpy[:, None, :])
        g += mp_b[:, None] * G * Jpy
    ck = np.asarray(p.cable_k, dtype=np.float64)
    if np.any(ck != 0):                      # shoulder cable spring: V = k/2 (q0 - ref)^2
        g[:, 0] += ck * (q[:, 0] - p.cable_ref)
    return M, g


def _tile_params(p: ArmParams, reps: int) -> ArmParams:
    """Repeat per-element (B,3) parameters so they match a stacked batch of reps*B."""
    def t(x, per_elem_ndim):
        x = np.asarray(x)
        return np.tile(x, (reps,) + (1,) * (x.ndim - 1)) if x.ndim == per_elem_ndim else x
    return p.copy(m=t(p.m, 2), payload_mass=t(p.payload_mass, 1), payload_offset=t(p.payload_offset, 2),
                  cable_k=t(p.cable_k, 1), cable_ref=t(p.cable_ref, 1))


def bias_forces(q, qd, p: ArmParams, eps: float = 1e-6):
    """Returns M (B,3,3), Coriolis/centrifugal h (B,3), gravity g (B,3).

    h = Mdot qd - 0.5 * d/dq (qd^T M qd), computed with central differences in one stacked batch.
    """
    B = q.shape[0]
    E = np.eye(3)
    qs = [q, q + eps * qd, q - eps * qd]
    for k in range(3):
        qs += [q + eps * E[k], q - eps * E[k]]
    Ms, gs = mass_and_gravity(np.concatenate(qs, 0), _tile_params(p, len(qs)))
    Ms = Ms.reshape(len(qs), B, 3, 3)
    M, g = Ms[0], gs[:B]
    Mdot = (Ms[1] - Ms[2]) / (2 * eps)
    h = np.einsum("bij,bj->bi", Mdot, qd)
    for k in range(3):
        dMk = (Ms[3 + 2 * k] - Ms[4 + 2 * k]) / (2 * eps)
        h[:, k] -= 0.5 * np.einsum("bi,bij,bj->b", qd, dMk, qd)
    return M, h, g


def gravity(q, p: ArmParams):
    return mass_and_gravity(q, p)[1]


def motor_gain_b(p: ArmParams):
    """Motor gain shaped to broadcast against (B,3): scalar stays scalar, (B,) becomes (B,1)."""
    g = np.asarray(p.motor_gain, dtype=np.float64)
    return g[:, None] if g.ndim == 1 else g


class ArmSim:
    """Batched arm. step_control() applies one 50 Hz joint-target command (10 physics steps).

    With params.gear_k set, each joint is a two-mass system: motor rotor (inertia = armature, with friction)
    coupled to the link through a torsional spring/damper; the servo closes the loop on the link-side encoder.
    """

    MAX_LAT = 40

    def __init__(self, params: ArmParams, batch: int, seed: int = 0):
        self.p = params
        self.B = batch
        self.rng = np.random.default_rng(seed)
        self.lat = np.broadcast_to(np.asarray(params.latency_steps, dtype=int), (batch,)).copy()
        self.q = np.zeros((batch, 3))
        self.qd = np.zeros((batch, 3))

    def reset(self, q0: np.ndarray, qd0: np.ndarray | None = None):
        self.q = np.array(q0, dtype=np.float64).reshape(self.B, 3)
        self.qd = np.zeros_like(self.q) if qd0 is None else np.array(qd0, dtype=np.float64)
        g = gravity(self.q, self.p)
        if self.p.gear_k is not None:        # motors start at static equilibrium: k (qm - q) = g
            self.qm = self.q + g / self.p.gear_k
            self.qmd = self.qd.copy()
        # command history buffer: before any command, servos hold the initial pose (with gravity comp)
        k = self.p.kp * motor_gain_b(self.p)
        hold = self.q + np.divide(g, k, out=np.zeros_like(self.q), where=k > 0)
        self.hist = np.repeat(hold[None], self.MAX_LAT + 1, axis=0)
        self.t = 0.0
        return self.observe()

    def observe(self):
        n = self.p.obs_noise
        q, qd = self.q, self.qd
        if n > 0:
            q = q + self.rng.normal(0, n, q.shape)
            qd = qd + self.rng.normal(0, 10 * n, qd.shape)
        return q.copy(), qd.copy()

    def _physics_step(self, target_now):
        p = self.p
        self.hist = np.roll(self.hist, 1, axis=0)
        self.hist[0] = target_now
        target = self.hist[self.lat, np.arange(self.B)]
        tau = np.clip(p.kp * (target - self.q) - p.kd * self.qd, -p.tau_max, p.tau_max) * motor_gain_b(p)
        M, h, g = bias_forces(self.q, self.qd, p)
        if p.gear_k is not None:
            spring = p.gear_k * (self.qm - self.q) + p.gear_c * (self.qmd - self.qd)
            qdd = np.linalg.solve(M, (spring - h - g)[..., None])[..., 0]
            fric = p.viscous * self.qmd + p.coulomb * np.tanh(self.qmd / 0.02)
            qmdd = (tau - fric - spring) / p.armature
            self.qd = self.qd + PHYS_DT * qdd
            self.q = self.q + PHYS_DT * self.qd
            self.qmd = self.qmd + PHYS_DT * qmdd
            self.qm = self.qm + PHYS_DT * self.qmd
            return
        arm = np.broadcast_to(np.asarray(p.armature), (self.B, 3))
        M = M + arm[:, :, None] * np.eye(3)[None]
        fric = p.viscous * self.qd + p.coulomb * np.tanh(self.qd / 0.02)
        qdd = np.linalg.solve(M, (tau - h - g - fric)[..., None])[..., 0]
        self.qd = self.qd + PHYS_DT * qdd          # semi-implicit Euler
        self.q = self.q + PHYS_DT * self.qd

    def step_control(self, target: np.ndarray, record: bool = False):
        """Apply a joint-position target for one control period. Optionally return the 500 Hz q trace."""
        trace = []
        for _ in range(SUBSTEPS):
            self._physics_step(target)
            if record:
                trace.append(self.q.copy())
        self.t += CTRL_DT
        obs = self.observe()
        return (obs, np.stack(trace, 1)) if record else obs


class RealArm(ArmSim):
    """The 'physical' robot: a black box. Callers cannot pass parameters in."""

    def __init__(self, batch: int, seed: int = 0):
        super().__init__(real_twin_params(), batch, seed)

    def step_control(self, target, record: bool = False):
        out = super().step_control(target, record)
        if record:                       # the 500 Hz encoder log is noisy too
            obs, trace = out
            return obs, trace + self.rng.normal(0, self.p.obs_noise, trace.shape)
        return out
