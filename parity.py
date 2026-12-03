"""Asset-parity check: custom NumPy engine vs MuJoCo, same arm, same commands.

Run with the Python 3.12 venv (MuJoCo):  .venv/Scripts/python parity.py
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from simstack.arm import ArmSim, bias_forces, nominal_params, real_twin_params
from simstack.mj_backend import MjArmSim, build_mjcf, mj_mass_and_bias
from simstack.sysid import excitation_commands, run_commands
from simstack.task import Expert, rollout, sample_goals, sample_starts

RES = Path(__file__).parent / "results"
(RES / "figs").mkdir(parents=True, exist_ok=True)
(Path(__file__).parent / "assets").mkdir(exist_ok=True)


def deg_rmse(a, b):
    return float(np.degrees(np.sqrt(np.mean((a - b) ** 2))))


def deg_max(a, b):
    return float(np.degrees(np.abs(a - b).max()))


def main():
    rep = {}
    P = nominal_params()
    (Path(__file__).parent / "assets/arm3_nominal.xml").write_text(build_mjcf(P))
    (Path(__file__).parent / "assets/arm3_real_twin.xml").write_text(build_mjcf(real_twin_params()))

    # 1. dynamics terms at random states
    rng = np.random.default_rng(0)
    q = rng.uniform(-np.pi, np.pi, (300, 3))
    qd = rng.uniform(-4, 4, (300, 3))
    M_ours, h_ours, g_ours = bias_forces(q, qd, P)
    M_mj, bias_mj = mj_mass_and_bias(P, q, qd)
    rep["dynamics_terms"] = {
        "mass_matrix_max_abs_err": float(np.abs(M_ours - M_mj).max()),
        "mass_matrix_max_rel_err": float((np.abs(M_ours - M_mj) / (np.abs(M_mj).max(axis=(1, 2), keepdims=True))).max()),
        "bias_force_max_abs_err_Nm": float(np.abs(h_ours + g_ours - bias_mj).max()),
        "bias_force_scale_Nm": float(np.abs(bias_mj).max()),
    }

    # 2. trajectory parity under identical commands
    q0, cmds = excitation_commands(np.random.default_rng(99), 8, amp=0.45)
    no_fric = P.copy(coulomb=np.zeros(3))
    cases = {
        "nominal_no_coulomb": (ArmSim(no_fric, 8), MjArmSim(no_fric, 8, coulomb=False)),
        "nominal_with_coulomb": (ArmSim(P, 8), MjArmSim(P, 8)),
        "real_twin_params_noise_off": (ArmSim(real_twin_params().copy(obs_noise=0.0), 8),
                                       MjArmSim(real_twin_params().copy(obs_noise=0.0), 8)),
    }
    traces = {}
    rep["trajectory_parity_deg"] = {}
    for name, (ours, mj) in cases.items():
        t0 = time.time(); a = run_commands(ours, q0, cmds); t_ours = time.time() - t0
        t0 = time.time(); b = run_commands(mj, q0, cmds); t_mj = time.time() - t0
        traces[name] = (a, b)
        rep["trajectory_parity_deg"][name] = {"rmse": deg_rmse(a, b), "max": deg_max(a, b),
                                              "per_joint_rmse": [deg_rmse(a[..., j], b[..., j]) for j in range(3)],
                                              "seconds_ours_batched": t_ours, "seconds_mujoco": t_mj}

    # 3. task-level parity: same episodes, same expert, both engines
    N = 200
    r2 = np.random.default_rng(7)
    goals, s0, mT = sample_goals(r2, N), sample_starts(r2, N), r2.uniform(1.0, 1.4, N)
    rep["task_parity"] = {}
    for env_name, params in (("nominal", P), ("real_twin", real_twin_params().copy(obs_noise=0.0))):
        out = {}
        for eng, mk in (("ours", lambda: ArmSim(params, N)), ("mujoco", lambda: MjArmSim(params, N))):
            r = rollout(mk(), Expert(nominal_params()), goals, s0, mT)
            out[eng] = {"success": float(r["success"].mean()), "pos_err_mm_p50": float(np.median(r["pos_err"]) * 1000)}
            out[eng]["_succ"] = r["success"]
        out["episode_agreement"] = float(np.mean(out["ours"].pop("_succ") == out["mujoco"].pop("_succ")))
        rep["task_parity"][f"expert_nominal_belief_on_{env_name}"] = out

    (RES / "parity_report.json").write_text(json.dumps(rep, indent=2))

    # figure
    t = np.arange(cmds.shape[1] * 10) * 0.002
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.4))
    for ax, (name, (a, b)) in zip(axes, traces.items()):
        ax.plot(t, np.degrees(a[0, :, 0]), color="#222", lw=2, label="custom engine")
        ax.plot(t, np.degrees(b[0, :, 0]), "--", color="#2e86ab", lw=1.3, label="MuJoCo 3.17")
        ax.set_title(f"{name}\nshoulder RMSE {rep['trajectory_parity_deg'][name]['rmse']:.3f} deg (all joints)", fontsize=9)
        ax.set_xlabel("time [s]")
    axes[0].set_ylabel("shoulder angle [deg]"); axes[0].legend(frameon=False)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(RES / "figs/parity_mujoco.png", dpi=150); plt.close(fig)
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
