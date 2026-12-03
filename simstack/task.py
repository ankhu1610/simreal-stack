"""Reach-and-hold task: goal sampling, scripted expert, batched rollouts and success metric."""
from __future__ import annotations

import numpy as np

from .arm import CTRL_DT, ArmParams, ArmSim, fk, gravity, ik, motor_gain_b, nominal_params, wrap

EP_STEPS = 125                 # 2.5 s at 50 Hz
HOLD_STEPS = 15                # success must hold for the final 0.3 s
POS_TOL = 0.005                # 5 mm: precision placement (e.g. a chess piece)
ANG_TOL = 0.03                 # rad
HOME_POSE = np.array([0.25, 0.30, -np.pi / 2])


def sample_goals(rng: np.random.Generator, n: int) -> np.ndarray:
    L = nominal_params().L
    out = []
    while len(out) < n:
        g = np.array([rng.uniform(0.22, 0.52), rng.uniform(-0.10, 0.25),
                      rng.uniform(-np.pi / 2 - 0.4, -np.pi / 2 + 0.4)])
        w = g[:2] - L[2] * np.array([np.cos(g[2]), np.sin(g[2])])
        if 0.10 < np.linalg.norm(w) < L[0] + L[1] - 0.03:
            out.append(g)
    return np.array(out)


def sample_starts(rng: np.random.Generator, n: int) -> np.ndarray:
    return ik(HOME_POSE)[None] + rng.normal(0, 0.08, (n, 3))


def min_jerk(s):
    s = np.clip(s, 0, 1)
    return 10 * s**3 - 15 * s**4 + 6 * s**5


class Expert:
    """Model-based scripted expert: min-jerk joint reference + gravity feed-forward from its
    *belief* about the robot (nominal or calibrated params) + joint-space P feedback."""

    def __init__(self, belief: ArmParams, k_fb: float = 1.0):
        self.p = belief
        self.k_fb = k_fb

    def plan(self, q0, goals, move_T):
        self.q0, self.qg, self.T = q0, ik(goals), move_T

    def __call__(self, q_obs, qd_obs, goals, t):
        s = min_jerk(t / self.T)[:, None]
        q_ref = self.q0 + s * (self.qg - self.q0)
        ff = gravity(q_ref, self.p) / (self.p.kp * motor_gain_b(self.p))
        return q_ref + ff + self.k_fb * (q_ref - q_obs)


def pose_error(q, goals):
    ee = fk(q)
    pos = np.linalg.norm(ee[:, :2] - goals[:, :2], axis=1)
    ang = np.abs(wrap(ee[:, 2] - goals[:, 2]))
    return pos, ang


def rollout(sim: ArmSim, policy, goals, q0, move_T=None, action_noise=0.0, rng=None,
            expert: Expert | None = None, record: bool = False):
    """Run one batched episode.

    policy(q_obs, qd_obs, goals, t) -> joint targets. If `expert` is given, its clean action is
    recorded as the label while the noisy policy action is executed (DART-style data collection).
    Returns dict with success (B,), final errors and optionally the trajectories.
    """
    B = len(goals)
    move_T = np.full(B, 1.2) if move_T is None else move_T
    q_obs, qd_obs = sim.reset(q0)
    if hasattr(policy, "plan"):
        policy.plan(q0, goals, move_T)
    if expert is not None and expert is not policy:
        expert.plan(q0, goals, move_T)
    ok_run = np.zeros(B, dtype=int)
    rec = {k: [] for k in ("t", "q", "qd", "action", "label")} if record else None
    for k in range(EP_STEPS):
        t = np.full(B, k * CTRL_DT)
        a = policy(q_obs, qd_obs, goals, t)
        label = expert(q_obs, qd_obs, goals, t) if expert is not None else a
        if action_noise > 0:      # perturb only while moving, so demos still end in a clean hold
            a = a + rng.normal(0, action_noise, a.shape) * (t < move_T)[:, None]
        if record:
            rec["t"].append(t); rec["q"].append(q_obs); rec["qd"].append(qd_obs)
            rec["action"].append(a); rec["label"].append(label)
        q_obs, qd_obs = sim.step_control(a)
        if k >= EP_STEPS - HOLD_STEPS:
            pos, ang = pose_error(sim.q, goals)        # success judged on true state, not noisy obs
            ok_run += ((pos < POS_TOL) & (ang < ANG_TOL)).astype(int)
    pos, ang = pose_error(sim.q, goals)
    out = {"success": ok_run == HOLD_STEPS, "pos_err": pos, "ang_err": ang}
    if record:
        out["traj"] = {k: np.stack(v, 1) for k, v in rec.items()}   # (B, T, ...)
    return out


class IntegralAction:
    """Wraps any policy (expert or learned) with joint-space integral action toward the goal.

    Static disturbances the model does not know (payload, cable, friction, wrong gravity model) leave a
    constant error under P-only feedback. Integrating e = IK(goal) - q once the arm is near the goal removes
    it. Anti-windup: integration is gated on time and error size, and the correction is clipped.
    """

    def __init__(self, policy, ki: float = 4.0, t_on: float = 0.9, gate: float = 0.08, clip: float = 0.06):
        self.policy, self.ki, self.t_on, self.gate, self.clip = policy, ki, t_on, gate, clip

    def plan(self, q0, goals, move_T):
        if hasattr(self.policy, "plan"):
            self.policy.plan(q0, goals, move_T)
        self.q_goal = ik(goals)
        self.I = np.zeros_like(q0)

    def __call__(self, q_obs, qd_obs, goals, t):
        a = self.policy(q_obs, qd_obs, goals, t)
        e = wrap(self.q_goal - q_obs)
        on = (t >= self.t_on)[:, None] & (np.abs(e).max(1, keepdims=True) < self.gate)
        self.I = np.clip(self.I + on * e * CTRL_DT, -self.clip / self.ki, self.clip / self.ki)
        return a + self.ki * self.I
