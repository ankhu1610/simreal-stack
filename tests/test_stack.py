import copy
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from analysis import wilson  # noqa: E402
from simstack.arm import ArmSim, G, bias_forces, fk, ik, nominal_params  # noqa: E402
from simstack.data import harmonize as H  # noqa: E402
from simstack.data.sources import build_raw_sources  # noqa: E402
from simstack.task import sample_goals  # noqa: E402


def test_fk_ik_roundtrip():
    g = sample_goals(np.random.default_rng(0), 200)
    assert np.allclose(fk(ik(g)), g, atol=1e-9)


def test_energy_conserved_without_damping():
    P = nominal_params().copy(viscous=np.zeros(3), coulomb=np.zeros(3), kp=np.zeros(3), kd=np.zeros(3))
    s = ArmSim(P, 1)
    s.reset(np.array([[0.3, 0.4, -0.2]]))

    def energy():
        M = bias_forces(s.q, s.qd, P)[0][0] + np.diag(P.armature)
        th = np.cumsum(s.q[0])
        V = sum(P.m[i] * G * (sum(P.L[j] * np.sin(th[j]) for j in range(i)) + 0.5 * P.L[i] * np.sin(th[i]))
                for i in range(3))
        return 0.5 * s.qd[0] @ M @ s.qd[0] + V

    e0 = energy()
    for _ in range(25):
        s.step_control(np.zeros((1, 3)))
    assert abs(energy() - e0) / abs(e0) < 0.05


@pytest.fixture(scope="module")
def raw(tmp_path_factory):
    root = tmp_path_factory.mktemp("raw")
    truth = build_raw_sources(nominal_params(), nominal_params(), 12, root, seed=5)
    return root, truth


def test_all_injected_corruptions_quarantined(raw, tmp_path):
    root, truth = raw
    man = H.harmonize(root, ROOT / "registry/embodiments.yaml", tmp_path, "t")
    q = {x["file"] for x in man["quarantine"]}
    assert len(q) >= 4
    for s in ("lab_b", "lab_c"):
        for e in truth[s]:
            assert any(f"_{int(e):04d}." in f and f.startswith(s) for f in q)
    assert H.validate_snapshot(tmp_path, "t", ROOT / "registry/embodiments.yaml")["RELEASE_OK"]


def test_misconfigured_registry_is_caught(raw, tmp_path):
    """If someone forgets lab_c's elbow sign flip, the FK-vs-goal check must reject that source."""
    import yaml
    root, _ = raw
    reg = yaml.safe_load((ROOT / "registry/embodiments.yaml").read_text())
    bad = copy.deepcopy(reg)
    bad["sources"]["lab_c"]["joint_sign"] = [1, 1, 1]
    p = tmp_path / "bad.yaml"
    p.write_text(yaml.safe_dump(bad))
    man = H.harmonize(root, p, tmp_path, "bad")
    assert man["counts"]["per_source"]["lab_c"] == 0


def test_tampered_snapshot_fails_release(raw, tmp_path):
    root, _ = raw
    H.harmonize(root, ROOT / "registry/embodiments.yaml", tmp_path, "t")
    d = dict(np.load(tmp_path / "t.npz"))
    d["q"][0, 0, 0] += 0.01
    np.savez_compressed(tmp_path / "t.npz", **d)
    assert not H.validate_snapshot(tmp_path, "t", ROOT / "registry/embodiments.yaml")["RELEASE_OK"]


def test_wilson_coverage():
    rng = np.random.default_rng(0)
    p, n = 0.8, 20
    k = rng.binomial(n, p, 20000)
    lo, hi = wilson(k, n)
    assert 0.92 < np.mean((lo <= p) & (p <= hi)) < 0.98


def test_mujoco_dynamics_match():
    """Our mass matrix and bias forces must equal MuJoCo's (runs only where MuJoCo loads, e.g. the 3.12 venv)."""
    try:
        import simstack.mj_backend as mj
    except (ImportError, OSError) as e:      # OSError: DLL blocked by Windows Application Control
        pytest.skip(f"MuJoCo unavailable here: {e}")
    rng = np.random.default_rng(1)
    q, qd = rng.uniform(-3, 3, (50, 3)), rng.uniform(-4, 4, (50, 3))
    P = nominal_params()
    M, h, g = bias_forces(q, qd, P)
    M_mj, b_mj = mj.mj_mass_and_bias(P, q, qd)
    assert np.abs(M - M_mj).max() < 1e-10
    assert np.abs(h + g - b_mj).max() < 1e-6


def test_mujoco_real_arm_has_unmodelled_flex():
    """The MuJoCo 'real' arm must stay stable and its gearboxes must actually deflect under load."""
    try:
        from simstack.mj_real import MjRealArm
    except (ImportError, OSError) as e:
        pytest.skip(f"MuJoCo unavailable here: {e}")
    from simstack.task import sample_starts
    arm = MjRealArm(4, seed=0)
    arm.reset(sample_starts(np.random.default_rng(0), 4))
    for _ in range(25):
        arm.step_control(arm.hist[0])
    flex = np.stack([d.qpos[1::2] for d in arm.data])
    assert np.isfinite(arm.q).all()
    assert np.abs(flex).max() > 1e-3          # visible gear deflection (> 0.06 deg) under gravity + payload


def test_extended_terms_conserve_energy():
    """Payload and cable spring are conservative: total energy must be preserved without friction or control."""
    P = nominal_params().copy(viscous=np.zeros(3), coulomb=np.zeros(3), kp=np.zeros(3), kd=np.zeros(3),
                              payload_mass=0.15, payload_offset=np.array([0.02, -0.025]), cable_k=1.2, cable_ref=1.0)
    s = ArmSim(P, 1)
    s.reset(np.array([[0.9, 0.4, -0.2]]))

    def energy():
        M = bias_forces(s.q, s.qd, P)[0][0] + np.diag(P.armature)
        th = np.cumsum(s.q[0])
        V = sum(P.m[i] * G * (sum(P.L[j] * np.sin(th[j]) for j in range(i)) + 0.5 * P.L[i] * np.sin(th[i]))
                for i in range(3))
        tip_y = sum(P.L[j] * np.sin(th[j]) for j in range(3))
        V += P.payload_mass * G * (tip_y + np.sin(th[2]) * P.payload_offset[0] + np.cos(th[2]) * P.payload_offset[1])
        V += 0.5 * P.cable_k * (s.q[0, 0] - P.cable_ref) ** 2
        return 0.5 * s.qd[0] @ M @ s.qd[0] + V

    e0 = energy()
    for _ in range(25):
        s.step_control(np.zeros((1, 3)))
    assert abs(energy() - e0) / abs(e0) < 0.05


def test_flexible_gear_model_holds_still():
    P = nominal_params().copy(gear_k=np.array([450.0, 300.0, 80.0]), gear_c=np.array([4.0, 2.5, 0.5]))
    from simstack.task import sample_starts
    s = ArmSim(P, 4)
    q0 = sample_starts(np.random.default_rng(0), 4)
    s.reset(q0)
    for _ in range(25):
        s.step_control(s.hist[0])
    assert np.abs(s.q - q0).max() < 1e-3


def _public_registry():
    from pathlib import Path
    from simstack.data.public import load_registry
    return load_registry(Path(__file__).resolve().parents[1] / "registry/public_embodiments.yaml")


def test_public_canonical_units():
    """SO-100 degrees -> rad, gripper raw [0, 35] -> [0, 1]."""
    import pandas as pd
    from simstack.data.public import to_canonical
    reg = _public_registry()
    names = ["main_shoulder_pan", "main_shoulder_lift", "main_elbow_flex", "main_wrist_flex", "main_wrist_roll",
             "main_gripper"]
    info = {"features": {"observation.state": {"names": names}, "action": {"names": names}}}
    row = np.array([90.0, -45.0, 0.0, 180.0, 30.0, 17.5])
    df = pd.DataFrame({"observation.state": [row], "action": [row]})
    s, a, n_j, n_g = to_canonical(df, info, reg, "so100")
    assert (n_j, n_g) == (5, 1)
    assert np.allclose(s[0], [np.pi / 2, -np.pi / 4, 0, np.pi, np.pi / 6, 0.5])


def test_public_lag_detected_and_glitch_quarantined():
    from simstack.data.public import validate_episode
    reg = _public_registry()
    e, canon = reg["embodiments"]["so100"], reg["canonical"]
    T = 200
    t = np.arange(T) / e["fps"]
    action = np.c_[0.8 * np.sin(np.outer(t, [1.0, 1.3, 0.7, 1.1, 0.9])), 0.5 + 0.3 * np.sin(t)]
    state = np.vstack([np.repeat(action[:1], 3, 0), action[:-3]])          # follower lags 3 frames
    c, f = validate_episode(t, np.arange(T), state, action, 5, e, canon)
    assert all(c.values()) and f["action_to_state_lag_frames"] == 3 and f["timestamps_idealised"]
    bad = state.copy()
    bad[100, 0] += 1.0                                                    # 1 rad jump in one frame
    c, _ = validate_episode(t, np.arange(T), bad, action, 5, e, canon)
    assert not c["no_velocity_spikes"]
