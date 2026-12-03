"""End-to-end pipeline. Usage: python run_all.py [stage ...]   stages: data sysid data_cal train eval analyze

Which robot plays "real" is set by the SIMSTACK_REAL environment variable:
  twin    (default) same-model-class twin in the custom engine            -> results/
  mujoco  MuJoCo arm with unmodelled dynamics, v2 hardware (3.12 venv)  -> results_mujoco_v2[_ext]/
and which model system ID fits by SIMSTACK_MODEL:
  rigid   (default) rigid links, friction, armature, latency (10 params)
  ext     + tip payload, shoulder cable spring, gearbox stiffness/damping (21 params)

Every stage writes to data/ or results/ and later stages read those files, so stages can be rerun alone.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from simstack.arm import ArmSim, RealArm, nominal_params
from simstack.data.harmonize import harmonize, validate_snapshot
from simstack.data.sources import build_raw_sources
from simstack import sysid as S

ROOT = Path(__file__).parent
REG = ROOT / "registry/embodiments.yaml"
DS = ROOT / "data/datasets"
REAL = os.environ.get("SIMSTACK_REAL", "twin")
assert REAL in ("twin", "mujoco"), REAL
MODEL = os.environ.get("SIMSTACK_MODEL", "rigid")
assert MODEL in ("rigid", "ext"), MODEL
SUFFIX = ("" if REAL == "twin" else "_mujoco_v2") + ("" if MODEL == "rigid" else "_ext")
RES = ROOT / ("results" + SUFFIX)
RES.mkdir(exist_ok=True)


def make_real(n, seed=0):
    """The black-box 'physical' robot for this run."""
    if REAL == "mujoco":
        from simstack.mj_real import MjRealArm
        return MjRealArm(n, seed=seed)
    return RealArm(n, seed=seed)
N_PER_LAB = 150


def save_json(obj, name):
    (RES / name).write_text(json.dumps(obj, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))


def params_to_json(p):
    return {k: (np.asarray(v).tolist()) for k, v in p.__dict__.items()}


def params_from_json(d):
    from simstack.arm import ArmParams
    return ArmParams(**{k: (np.array(v) if isinstance(v, list) else v) for k, v in d.items()})


def stage_data():
    truth = build_raw_sources(nominal_params(), nominal_params(), N_PER_LAB, ROOT / "data/raw_nominal", seed=0)
    man = harmonize(ROOT / "data/raw_nominal", REG, DS, "demos_nominal")
    snap = validate_snapshot(DS, "demos_nominal", REG)
    injected = {f"{s}/{'episode' if s == 'lab_b' else 'run'}_{int(e):04d}.{'csv' if s == 'lab_b' else 'npz'}": k
                for s in ("lab_b", "lab_c") for e, k in truth[s].items()}
    quarantined = {q["file"]: q["failed"] for q in man["quarantine"]}
    save_json({"injected": injected, "caught": {f: quarantined.get(f) for f in injected},
               "false_positives": {f: v for f, v in quarantined.items() if f not in injected},
               "manifest_counts": man["counts"], "version": man["version"], "snapshot": snap}, "data_report.json")
    print("data:", man["counts"], "release_ok:", snap["RELEASE_OK"])


def stage_sysid():
    rng = np.random.default_rng(1)
    q0, cmds = S.excitation_commands(rng, 6)
    y = S.run_commands(make_real(6, seed=3), q0, cmds)               # 24 s of 'robot time'
    sid = S.SysID(q0, cmds, y)
    t = time.time()
    theta, rep = sid.fit()
    if MODEL == "ext":
        # model expansion: start from the rigid fit (latency fixed at its profile-likelihood optimum)
        rep["rigid_stage"] = {"latency_steps": rep["latency_steps"], "fit_rmse_rad": rep["fit_rmse_rad"]}
        sid_r = sid
        sid = S.SysID(q0, cmds, y, ext=True)
        theta, rep2 = sid.fit(coarse=(sid_r.latency,), refine=False,
                              theta0=np.concatenate([theta, np.zeros(len(S.EXT_NAMES) - S.N_P)]), polish=80)
        rep.update(rep2)
    # Sensor noise: white noise dominates sample-to-sample differences of the residual, while model error is smooth,
    # so std(diff(residual))/sqrt(2) estimates noise even when the model is wrong.
    resid = S.run_commands(ArmSim(sid.params().copy(obs_noise=0.0), 6), q0, cmds) - y
    noise = float(np.std(np.diff(resid, axis=1)) / np.sqrt(2))
    rep["noise_estimate_rad"] = noise
    P = sid.params().copy(obs_noise=noise)
    q0h, cmdh = S.excitation_commands(np.random.default_rng(99), 8, amp=0.45)
    yh = S.run_commands(make_real(8, seed=7), q0h, cmdh)
    out = {"fit_seconds": time.time() - t, **rep, "model": MODEL, "identified": sid.physical_params(),
           "heldout_rmse_deg": {"nominal": S.tracking_rmse(nominal_params(), q0h, cmdh, yh),
                                "calibrated": S.tracking_rmse(P, q0h, cmdh, yh)},
           "calibrated_params": params_to_json(P)}
    # traces for the figure
    np.savez(RES / "sysid_traces.npz", real=yh, nominal=S.run_commands(ArmSim(nominal_params(), 8), q0h, cmdh),
             calibrated=S.run_commands(ArmSim(P.copy(obs_noise=0.0), 8), q0h, cmdh), cmd=cmdh)
    save_json(out, "sysid_report.json")
    print("sysid:", out["latency_steps"], out["heldout_rmse_deg"])


def calibrated_params():
    return params_from_json(json.loads((RES / "sysid_report.json").read_text())["calibrated_params"])


def stage_data_cal():
    P = calibrated_params()
    name = "demos_calibrated" + SUFFIX
    build_raw_sources(P.copy(obs_noise=0.0), P, N_PER_LAB, ROOT / ("data/raw_calibrated" + SUFFIX), seed=10)
    man = harmonize(ROOT / ("data/raw_calibrated" + SUFFIX), REG, DS, name)
    print("data_cal:", man["counts"], validate_snapshot(DS, name, REG)["RELEASE_OK"])


def stage_train():
    from simstack.policy import train_bc
    logs = {}
    for name in ("nominal", "calibrated" + SUFFIX):
        if name == "nominal" and SUFFIX and (ROOT / "checkpoints/nominal").exists():
            continue      # nominal-sim policies do not depend on which robot is 'real': reuse them
        t = time.time()
        logs[name] = train_bc(DS / f"demos_{name}.npz", ROOT / f"checkpoints/{name}")
        logs[name]["seconds"] = time.time() - t
        print("train", name, "%.0fs" % logs[name]["seconds"], logs[name]["log"][-1])
    save_json(logs, "train_log.json")


def stage_eval(n_sim=500, n_real=2000):
    """Paired evaluation: every policy sees the same goals/starts (fixed seeds) in every environment."""
    from simstack.policy import load_policy
    from simstack.task import Expert, IntegralAction, rollout, sample_goals, sample_starts
    P = calibrated_params()
    rng = np.random.default_rng(12345)
    N = max(n_sim, n_real)
    goals, q0, mT = sample_goals(rng, N), sample_starts(rng, N), rng.uniform(1.0, 1.4, N)
    envs = {"nominal_sim": lambda n: ArmSim(nominal_params(), n, seed=1),
            "calibrated_sim": lambda n: ArmSim(P, n, seed=2),
            "real": lambda n: make_real(n, seed=3)}
    sizes = {"nominal_sim": n_sim, "calibrated_sim": n_sim, "real": n_real}
    agents = {"expert_nominal": Expert(nominal_params()), "expert_calibrated": Expert(P)}
    for name, folder in (("nominal", "nominal"), ("calibrated", "calibrated" + SUFFIX)):
        for ck in sorted((ROOT / f"checkpoints/{folder}").glob("*.pt")):
            if REAL == "mujoco" and ck.stem.split("_")[1] not in ("ep003", "ep005", "ep008", "ep012", "ep020", "ep060"):
                continue      # MuJoCo-real rollouts are slower: evaluate a subset of checkpoints
            agents[f"bc_{name}_{ck.stem.split('_')[1]}"] = load_policy(ck)
    if REAL == "mujoco":      # every agent also with integral action (rejects unmodelled static loads)
        agents.update({f"{k}+I": IntegralAction(v) for k, v in list(agents.items())})
    outcomes = {}
    for a_name, pol in agents.items():
        t = time.time()
        for e_name, mk in envs.items():
            n = sizes[e_name]
            r = rollout(mk(n), pol, goals[:n], q0[:n], mT[:n])
            outcomes[f"{a_name}|{e_name}"] = r["success"]
            outcomes[f"{a_name}|{e_name}|pos_err"] = r["pos_err"]
        print(f"{a_name:28s}", {e: round(float(outcomes[f'{a_name}|{e}'].mean()), 3) for e in envs},
              "%.0fs" % (time.time() - t))
    np.savez(RES / "eval_outcomes.npz", **outcomes)


def stage_analyze():
    from analysis import analyze
    analyze(RES)


STAGES = {"data": stage_data, "sysid": stage_sysid, "data_cal": stage_data_cal, "train": stage_train,
          "eval": stage_eval, "analyze": stage_analyze}

if __name__ == "__main__":
    for s in (sys.argv[1:] or list(STAGES)):
        t = time.time()
        STAGES[s]()
        print(f"[{s}] done in {time.time() - t:.0f}s\n")
