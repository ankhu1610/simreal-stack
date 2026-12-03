"""Harmonize public LeRobot datasets (real hardware, different embodiments) into one canonical schema.

Canonical frame: t [s], state/action = arm joints [rad] + grippers [0..1], episode id, embodiment.
Real data has no ground-truth list of defects, so checks produce FINDINGS (counts and examples) and
quarantine only episodes that are unusable for training.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .harmonize import sha256


def load_registry(path) -> dict:
    return yaml.safe_load(Path(path).read_text())


def _names(info, key):
    n = info["features"][key]["names"]
    return n.get("motors", n) if isinstance(n, dict) else n


def to_canonical(df: pd.DataFrame, info: dict, reg: dict, emb: str):
    """Return per-frame canonical arrays plus the column mapping that was used."""
    e = reg["embodiments"][emb]
    src = _names(info, "observation.state")
    if _names(info, "action") != src:
        raise ValueError("state and action name lists differ")
    S, A = np.stack(df["observation.state"].values).astype(np.float64), np.stack(df["action"].values).astype(np.float64)
    ang = np.pi / 180 if e["angle_unit"] == "deg" else 1.0
    j_idx = [src.index(n) for n in e["source_names"]]
    g = e["gripper"]
    g_names = g.get("source_names", [g.get("source_name")])
    g_idx = [src.index(n) for n in g_names]
    norm = lambda x: (x - g["raw_closed"]) / (g["raw_open"] - g["raw_closed"])
    state = np.concatenate([S[:, j_idx] * ang, norm(S[:, g_idx])], 1)
    action = np.concatenate([A[:, j_idx] * ang, norm(A[:, g_idx])], 1)
    return state, action, len(j_idx), len(g_idx)


def validate_episode(t, frame, state, action, n_j, e, canon) -> tuple[dict, dict]:
    """Checks (True = pass) and findings (numbers) for one episode."""
    fps = e["fps"]
    lim = np.array([e["joint_limits_canonical_rad"][j] for j in e["joints"]])
    tol = canon["gripper_clip_tolerance"]
    c, f = {}, {}
    c["finite"] = bool(np.isfinite(state).all() and np.isfinite(action).all())
    c["frames_contiguous"] = bool(np.array_equal(frame, np.arange(len(frame))))
    dt = np.diff(t)
    c["timestamps_monotonic"] = bool(np.all(dt > 0))
    # exactly 1/fps (to float32 precision): synthesised from frame_index, not measured capture times
    f["timestamps_idealised"] = bool(np.allclose(dt, 1 / fps, rtol=0, atol=1e-5))
    f["frames"] = int(len(t))
    for name, x in (("state", state), ("action", action)):
        c[f"{name}_joint_limits"] = bool(np.all((x[:, :n_j] >= lim[:, 0]) & (x[:, :n_j] <= lim[:, 1])))
        gr = x[:, n_j:]
        c[f"{name}_gripper_range"] = bool(np.all((gr >= -tol) & (gr <= 1 + tol)))
        f[f"{name}_gripper_frames_clipped"] = int(np.sum(np.any((gr < 0) | (gr > 1), axis=1)))
    # glitches / dropped frames: joint speed above what the servos can do
    speed = np.abs(np.diff(state[:, :n_j], axis=0)) * fps
    f["velocity_spikes"] = int(np.sum(speed.max(1) > e["max_joint_speed_rad_s"]))
    c["no_velocity_spikes"] = f["velocity_spikes"] == 0
    # motion content: idle head/tail and fully static episodes
    moving = speed.max(1) > 0.15        # above encoder-tick noise (~0.0015 rad/frame at 30-50 Hz = 0.05-0.08 rad/s)
    f["idle_head_frames"] = int(np.argmax(moving)) if moving.any() else len(t)
    f["idle_tail_frames"] = int(np.argmax(moving[::-1])) if moving.any() else len(t)
    c["not_static"] = bool(np.ptp(state[:, :n_j], axis=0).max() > 0.05)
    # action -> state lag (teleop leader -> follower latency): best L minimising |action[t] - state[t+L]|
    errs = [np.mean(np.abs(action[: len(t) - L, :n_j] - state[L:, :n_j])) for L in range(0, 16)]
    L = int(np.argmin(errs))
    f["action_to_state_lag_frames"] = L
    f["tracking_err_at_lag_rad"] = float(errs[L])
    c["action_state_consistent"] = errs[L] < 0.1
    return c, f


def harmonize_public(raw_root: Path, registry_path: Path, out_dir: Path, name: str = "public_real") -> dict:
    reg = load_registry(registry_path)
    canon = reg["canonical"]
    out_dir.mkdir(parents=True, exist_ok=True)
    arrays, manifest_emb, file_hashes = {}, {}, {}
    for emb, e in reg["embodiments"].items():
        repo = e["dataset"].split("/")[1]
        pq = raw_root / repo / "data/chunk-000/file-000.parquet"
        info = json.loads((raw_root / repo / "meta/info.json").read_text())
        file_hashes[str(pq.relative_to(raw_root))] = sha256(pq)
        if info["fps"] != e["fps"]:
            raise ValueError(f"{emb}: registry fps {e['fps']} != dataset fps {info['fps']}")
        df = pd.read_parquet(pq).sort_values(["episode_index", "frame_index"])
        state, action, n_j, n_g = to_canonical(df, info, reg, emb)
        ep_all, t_all, fr_all = df["episode_index"].values, df["timestamp"].values, df["frame_index"].values
        keep_s, keep_a, keep_t, keep_ep = [], [], [], []
        per_check, findings, quarantine = {}, [], []
        for epi in np.unique(ep_all):
            m = ep_all == epi
            c, f = validate_episode(t_all[m], fr_all[m], state[m], action[m], n_j, e, canon)
            for k, v in c.items():
                per_check.setdefault(k, [0, 0])[0 if v else 1] += 1
            f["episode"] = int(epi)
            findings.append(f)
            if all(c.values()):
                keep_s.append(np.concatenate([state[m][:, :n_j], np.clip(state[m][:, n_j:], 0, 1)], 1))
                keep_a.append(np.concatenate([action[m][:, :n_j], np.clip(action[m][:, n_j:], 0, 1)], 1))
                keep_t.append(t_all[m] - t_all[m][0]); keep_ep.append(np.full(m.sum(), epi))
            else:
                quarantine.append({"episode": int(epi), "failed": [k for k, v in c.items() if not v]})
        arrays[f"{emb}_state"] = np.concatenate(keep_s).astype(np.float32)
        arrays[f"{emb}_action"] = np.concatenate(keep_a).astype(np.float32)
        arrays[f"{emb}_t"] = np.concatenate(keep_t).astype(np.float32)
        arrays[f"{emb}_episode"] = np.concatenate(keep_ep).astype(np.int32)
        F = pd.DataFrame(findings)
        manifest_emb[emb] = {
            "dataset": e["dataset"], "license": e["license"], "fps": e["fps"], "arms": e["arms"],
            "dims": {"joints": n_j, "grippers": n_g, "total": n_j + n_g},
            "unit_conversion": f"joints {e['angle_unit']} -> rad; gripper [{e['gripper']['raw_closed']}, "
                               f"{e['gripper']['raw_open']}] -> [0, 1]",
            "episodes": {"total": int(len(F)), "accepted": len(keep_s), "quarantined": len(quarantine)},
            "checks_pass_fail": per_check, "quarantine": quarantine,
            "findings": {
                "timestamps_idealised_all_episodes": bool(F["timestamps_idealised"].all()),
                "frames_per_episode": [int(F["frames"].min()), int(F["frames"].median()), int(F["frames"].max())],
                "episodes_with_gripper_clipping": int(((F["state_gripper_frames_clipped"] + F["action_gripper_frames_clipped"]) > 0).sum()),
                "gripper_frames_clipped_total": int(F["state_gripper_frames_clipped"].sum() + F["action_gripper_frames_clipped"].sum()),
                "velocity_spike_frames_total": int(F["velocity_spikes"].sum()),
                "idle_head_frames_median": float(F["idle_head_frames"].median()),
                "idle_tail_frames_median": float(F["idle_tail_frames"].median()),
                "idle_fraction_median": float(((F["idle_head_frames"] + F["idle_tail_frames"]) / F["frames"]).median()),
                "action_to_state_lag_frames_median": float(F["action_to_state_lag_frames"].median()),
                "action_to_state_lag_ms_median": float(F["action_to_state_lag_frames"].median() * 1000 / e["fps"]),
                "tracking_err_at_lag_deg_median": float(np.degrees(F["tracking_err_at_lag_rad"].median())),
            },
        }
    content = hashlib.sha256(b"".join(arrays[k].tobytes() for k in sorted(arrays))).hexdigest()
    data_path = out_dir / f"{name}.npz"
    np.savez_compressed(data_path, **arrays)
    manifest = {"dataset": name, "version": content[:12], "created_unix": int(time.time()),
                "schema": "t [s] | state, action = joints [rad] + grippers [0..1] | episode | per-embodiment arrays",
                "registry_sha256": sha256(registry_path), "content_sha256": content,
                "data_file_sha256": sha256(data_path), "source_files_sha256": file_hashes,
                "embodiments": manifest_emb}
    (out_dir / f"{name}.manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest
