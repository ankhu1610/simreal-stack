"""Collect demonstrations in a simulator and export them the way three different labs would.

The exports deliberately differ in units, rates, joint order, sign and zero conventions, and frames,
and a few episodes are corrupted on purpose. The harmonizer must recover the canonical data
and quarantine every corrupted episode.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from ..arm import ArmParams, ArmSim, CTRL_DT
from ..task import Expert, rollout, sample_goals, sample_starts


def collect_demos(sim_params: ArmParams, expert_belief: ArmParams, n: int, seed: int,
                  action_noise: float = 0.03) -> dict:
    """DART-style collection: execute expert + noise, label with the clean expert action."""
    rng = np.random.default_rng(seed)
    goals, q0 = sample_goals(rng, n), sample_starts(rng, n)
    move_T = rng.uniform(1.0, 1.4, n)
    expert = Expert(expert_belief)
    out = rollout(ArmSim(sim_params, n, seed=seed), expert, goals, q0, move_T,
                  action_noise=action_noise, rng=rng, expert=expert, record=True)
    tr = out["traj"]
    return {"t": tr["t"], "q": tr["q"], "qd": tr["qd"], "action": tr["label"],
            "goal": np.repeat(goals[:, None], tr["t"].shape[1], 1)[:, 0], "success": out["success"]}


# --------------------------------------------------------------------------- exporters
def export_lab_a(demos, idx, root: Path):
    root.mkdir(parents=True, exist_ok=True)
    for e in idx:
        np.savez(root / f"ep_{e:04d}.npz", timestamp_s=demos["t"][e], joint_pos_rad=demos["q"][e],
                 joint_vel_rad_s=demos["qd"][e], action_joint_target_rad=demos["action"][e],
                 goal_xyphi=demos["goal"][e])


def export_lab_b(demos, idx, root: Path, corrupt: dict):
    """25 Hz CSV, degrees / mm / ms."""
    root.mkdir(parents=True, exist_ok=True)
    for e in idx:
        sl = slice(None, None, 2)
        t = demos["t"][e][sl] * 1000.0
        q, qd, a = (np.degrees(demos[k][e][sl]) for k in ("q", "qd", "action"))
        g = demos["goal"][e]
        kind = corrupt.get(int(e))
        if kind == "unit_mix":          # this episode's positions were logged in rad despite the deg header
            q = np.radians(q); a = np.radians(a)
        if kind == "nan":
            q[20:25, 1] = np.nan
        with open(root / f"episode_{e:04d}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["time_ms"] + [f"pos_j{i}_deg" for i in (1, 2, 3)] + [f"vel_j{i}_dps" for i in (1, 2, 3)]
                       + [f"cmd_j{i}_deg" for i in (1, 2, 3)] + ["goal_x_mm", "goal_y_mm", "goal_phi_deg"])
            for k in range(len(t)):
                w.writerow([f"{t[k]:.1f}", *np.round(q[k], 4), *np.round(qd[k], 4), *np.round(a[k], 4),
                            g[0] * 1000, g[1] * 1000, np.degrees(g[2])])


def export_lab_c(demos, idx, root: Path, corrupt: dict, rng):
    """Reversed joint order, flipped elbow sign, shoulder zero at vertical, world-frame goals,
    timestamp jitter and duplicated samples."""
    root.mkdir(parents=True, exist_ok=True)
    sign = np.array([1, -1, 1.0]); off = np.array([np.pi / 2, 0, 0])
    for e in idx:
        t = demos["t"][e] + rng.normal(0, 0.002, demos["t"][e].shape)
        t[0] = demos["t"][e][0]
        t = np.maximum.accumulate(t + np.arange(len(t)) * 1e-9)
        to_raw = lambda x: ((x - off) * sign)[:, ::-1]
        q, qd, a = to_raw(demos["q"][e]), (demos["qd"][e] * sign)[:, ::-1], to_raw(demos["action"][e])
        dup = rng.choice(len(t) - 1, 3, replace=False) + 1           # logger re-sent 3 samples
        t, q, qd, a = (np.insert(x, dup, x[dup], axis=0) for x in (t, q, qd, a))
        g = demos["goal"][e] + np.array([0.0, 0.10, 0.0])
        kind = corrupt.get(int(e))
        if kind == "time_reversal":
            t[60:70] = t[60:70][::-1]
        if kind == "truncated":
            t, q, qd, a = t[:40], q[:40], qd[:40], a[:40]
        np.savez(root / f"run_{e:04d}.npz", ts=t, qpos=q, qvel=qd, ctrl=a, target_world=g)


def build_raw_sources(sim_params, expert_belief, n_per_lab: int, root: Path, seed: int = 0) -> dict:
    """Collect 3*n demos and export them. Returns the ground-truth list of corrupted episodes."""
    demos = collect_demos(sim_params, expert_belief, 3 * n_per_lab, seed)
    ids = np.arange(3 * n_per_lab)
    a, b, c = ids[:n_per_lab], ids[n_per_lab:2 * n_per_lab], ids[2 * n_per_lab:]
    corrupt_b = {int(b[3]): "nan", int(b[7]): "unit_mix"}
    corrupt_c = {int(c[2]): "time_reversal", int(c[5]): "truncated"}
    export_lab_a(demos, a, root / "lab_a")
    export_lab_b(demos, b, root / "lab_b", corrupt_b)
    export_lab_c(demos, c, root / "lab_c", corrupt_c, np.random.default_rng(seed + 1))
    truth = {"lab_b": corrupt_b, "lab_c": corrupt_c, "expert_success_rate": float(demos["success"].mean())}
    (root / "INJECTED_CORRUPTIONS.json").write_text(json.dumps(truth, indent=2))
    return truth
