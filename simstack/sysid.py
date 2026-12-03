"""System identification of the arm from position-controlled excitation data.

Black-box protocol (the same one used on a physical servo arm):
  1. send multisine joint-target commands, log encoder positions at 500 Hz
  2. estimate actuation latency by grid search
  3. fit mass, friction, armature and motor-gain multipliers by nonlinear least squares, with all
     finite-difference Jacobian columns simulated in ONE batched rollout
  4. validate on held-out trajectories that were never used for fitting
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares

from .arm import CTRL_DT, ArmParams, ArmSim, ik, nominal_params

PARAM_NAMES = (["mass_" + j for j in ("sh", "el", "wr")] + ["coulomb_" + j for j in ("sh", "el", "wr")]
               + ["viscous_" + j for j in ("sh", "el", "wr")] + ["armature_scale"])
# Motor gain is NOT identifiable from position-controlled data: tau = gain*PD, so the dynamics only constrain
# mass/gain, friction/gain and armature/gain. We fix gain = 1 (gauge choice) and identify *effective* parameters.
N_P = len(PARAM_NAMES)
SUBSAMPLE = 5            # fit on 100 Hz samples of the 500 Hz encoder log


def excitation_commands(rng, n_traj: int, duration: float = 4.0, amp: float = 0.35):
    """Multisine joint-target commands around random reachable configurations. Returns (q0, cmds (B,T,3))."""
    T = int(duration / CTRL_DT)
    t = np.arange(T) * CTRL_DT
    centers = ik(np.stack([rng.uniform(0.28, 0.45, n_traj), rng.uniform(0.0, 0.2, n_traj),
                           np.full(n_traj, -np.pi / 2)], -1))
    cmds = np.repeat(centers[:, None], T, 1).copy()
    freqs = np.array([0.3, 0.7, 1.3, 2.1, 3.1])
    ramp = np.clip(t / 0.5, 0, 1)[None, :, None]
    for f in freqs:
        ph = rng.uniform(0, 2 * np.pi, (n_traj, 1, 3))
        a = amp / len(freqs) * rng.uniform(0.6, 1.4, (n_traj, 1, 3))
        cmds += ramp * a * np.sin(2 * np.pi * f * t[None, :, None] + ph)
    return centers, cmds


def run_commands(sim: ArmSim, q0, cmds):
    """Play a command sequence and return the 500 Hz position log (B, T*10, 3)."""
    sim.reset(q0)
    logs = [sim.step_control(cmds[:, k], record=True)[1] for k in range(cmds.shape[1])]
    return np.concatenate(logs, 1)


def theta_to_params(theta: np.ndarray, latency: np.ndarray, base: ArmParams | None = None) -> ArmParams:
    """theta (C, 11) log-multipliers -> per-element ArmParams for C candidates."""
    base = base or nominal_params()
    m = np.exp(theta)
    return base.copy(
        m=base.m * m[:, 0:3], coulomb=base.coulomb * m[:, 3:6], viscous=base.viscous * m[:, 6:9],
        armature=base.armature * m[:, 9:10], motor_gain=np.ones(len(theta)),
        latency_steps=np.asarray(latency, dtype=int), obs_noise=0.0)


# ---- extended model structure: terms suggested by the rigid model's residuals on MuJoCo-real
EXT_NAMES = PARAM_NAMES + ["payload_mass", "payload_dx", "payload_dy", "cable_k", "cable_ref",
                           "gear_k_sh", "gear_k_el", "gear_k_wr", "gear_c_sh", "gear_c_el", "gear_c_wr"]
_GEAR_K0 = np.array([500.0, 500.0, 200.0])   # prior scales (stiff gears); NOT the true values
_GEAR_C0 = np.array([1.0, 1.0, 0.2])


def theta_to_params_ext(theta: np.ndarray, latency, base: ArmParams | None = None) -> ArmParams:
    """theta (C, 21): rigid log-multipliers + payload (log mass, offset/10 cm) + cable (log k, ref rad)
    + log gear stiffness and damping multipliers."""
    p = theta_to_params(theta[:, :N_P], latency, base)
    t = theta[:, N_P:]
    return p.copy(payload_mass=0.05 * np.exp(t[:, 0]), payload_offset=0.1 * t[:, 1:3],
                  cable_k=0.3 * np.exp(t[:, 3]), cable_ref=t[:, 4],
                  gear_k=_GEAR_K0 * np.exp(t[:, 5:8]), gear_c=_GEAR_C0 * np.exp(t[:, 8:11]))


def simulate_candidates(thetas: np.ndarray, latencies, q0, cmds, ext: bool = False):
    """Simulate C parameter candidates x B trajectories in a single batch -> (C, B, T, 3)."""
    C, B = len(thetas), len(q0)
    th = np.repeat(thetas, B, 0)
    lat = np.repeat(np.broadcast_to(latencies, (C,)), B)
    sim = ArmSim((theta_to_params_ext if ext else theta_to_params)(th, lat), C * B)
    log = run_commands(sim, np.tile(q0, (C, 1)), np.tile(cmds, (C, 1, 1)))
    return log.reshape(C, B, *log.shape[1:])


class SysID:
    def __init__(self, q0, cmds, q_meas, ext: bool = False):
        self.q0, self.cmds = q0, cmds
        self.ext = ext
        self.n_p = len(EXT_NAMES) if ext else N_P
        self.names = EXT_NAMES if ext else PARAM_NAMES
        self.y = q_meas[:, ::SUBSAMPLE]
        self.latency = 0
        self._cache = None
        self.history = []

    def _batch(self, x, h=1e-3):
        thetas = np.vstack([x[None], x[None] + h * np.eye(self.n_p)])
        out = simulate_candidates(thetas, self.latency, self.q0, self.cmds, self.ext)[:, :, ::SUBSAMPLE]
        r = (out - self.y[None]).reshape(len(thetas), -1)
        J = (r[1:] - r[0]).T / h
        self._cache = (x.copy(), r[0], J)

    def fun(self, x):
        if self._cache is None or not np.array_equal(self._cache[0], x):
            self._batch(x)
        self.history.append(float(np.sqrt(np.mean(self._cache[1] ** 2))))
        return self._cache[1]

    def jac(self, x):
        if self._cache is None or not np.array_equal(self._cache[0], x):
            self._batch(x)
        return self._cache[2]

    def search_latency(self, theta, grid=range(0, 31, 2)):
        grid = np.array(list(grid))
        out = simulate_candidates(np.repeat(theta[None], len(grid), 0), grid, self.q0, self.cmds,
                                  self.ext)[:, :, ::SUBSAMPLE]
        rmse = np.sqrt(((out - self.y[None]) ** 2).reshape(len(grid), -1).mean(1))
        self.latency = int(grid[np.argmin(rmse)])
        return dict(zip(grid.tolist(), rmse.tolist()))

    def _fit_at(self, latency, theta0, nfev):
        self.latency, self._cache = int(latency), None
        res = least_squares(self.fun, theta0, jac=self.jac, bounds=(-2.0, 2.0), max_nfev=nfev,
                            ftol=1e-7, xtol=1e-7)
        return res.x, float(np.sqrt(np.mean(res.fun ** 2)))

    def fit(self, coarse=range(0, 25, 4), nfev: int = 25, refine: bool = True, theta0=None, polish: int = 60):
        """Profile likelihood over latency: refit continuous params at each latency, keep the best."""
        theta = np.zeros(self.n_p) if theta0 is None else np.asarray(theta0, dtype=float)
        profile = {}
        best = (np.inf, None, None)
        for lat in coarse:
            th, rmse = self._fit_at(lat, theta, nfev)
            profile[int(lat)] = rmse
            if rmse < best[0]:
                best = (rmse, int(lat), th)
        for lat in (range(max(0, best[1] - 3), best[1] + 4) if refine else ()):
            if lat in profile:
                continue
            th, rmse = self._fit_at(lat, best[2], nfev)
            profile[int(lat)] = rmse
            if rmse < best[0]:
                best = (rmse, int(lat), th)
        _, self.latency, theta = best
        theta, rmse = self._fit_at(self.latency, theta, polish)      # polish
        self.theta = theta
        return theta, {"latency_steps": self.latency, "fit_rmse_rad": rmse,
                       "latency_profile_rmse_rad": dict(sorted(profile.items()))}

    def params(self) -> ArmParams:
        p = (theta_to_params_ext if self.ext else theta_to_params)(self.theta[None], [self.latency])
        p = p.copy(m=p.m[0], coulomb=p.coulomb[0], viscous=p.viscous[0], armature=p.armature[0],
                   motor_gain=1.0, latency_steps=self.latency)
        if self.ext:
            p = p.copy(payload_mass=float(p.payload_mass[0]), payload_offset=p.payload_offset[0],
                       cable_k=float(p.cable_k[0]), cable_ref=float(p.cable_ref[0]),
                       gear_k=p.gear_k[0], gear_c=p.gear_c[0])
        return p

    def physical_params(self) -> dict:
        """Identified values in physical units (effective = true / motor gain)."""
        p = self.params()
        out = {"mass": p.m, "coulomb": p.coulomb, "viscous": p.viscous, "armature": p.armature}
        if self.ext:
            out.update(payload_mass=p.payload_mass, payload_offset=p.payload_offset, cable_k=p.cable_k,
                       cable_ref=p.cable_ref, gear_k=p.gear_k, gear_c=p.gear_c)
        return {k: np.round(np.asarray(v, dtype=float), 4).tolist() for k, v in out.items()}


def tracking_rmse(params: ArmParams, q0, cmds, q_meas) -> float:
    """Joint-position RMSE (deg) between a model's prediction and measured data."""
    sim = ArmSim(params.copy(obs_noise=0.0), len(q0))
    pred = run_commands(sim, q0, cmds)
    return float(np.degrees(np.sqrt(np.mean((pred - q_meas) ** 2))))
